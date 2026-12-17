"""Trinca Aberta: a câmera manda a foto, o modelo aberto acha a trinca, a série no tempo diz se ela cresceu.

Cada operação é declarada UMA vez em OPS; REST, MCP (tools/list) e /openapi.json saem dessa tabela. `analisar_foto`
é aberta (demonstração, com teto por IP); o resto pede chave (Authorization: Bearer tra_...).

    GET  /health                      sonda do Kubernetes (diz se o modelo carregou)
    GET  /                            página com a demonstração: envie uma foto, veja a trinca
    *    /api/...                     REST
    POST /mcp                         MCP (Streamable HTTP, JSON-RPC 2.0, sem sessão)
    GET  /openapi.json
    GET  /imagens/<arquivo>           miniatura ou máscara de uma leitura (só com a chave do dono)

Modelo: ONNX em TRINCA_MODELO (padrão DATA_DIR/modelo.onnx). Sem o arquivo e com TRINCA_MODELO_URL, baixa uma vez e
confere TRINCA_MODELO_SHA256 antes de usar.

Chaves (o banco guarda só o hash; a chave sai uma vez, para um arquivo 0600, nunca para a tela):
    python3 app.py chave criar <nome> --escopo leitura|escrita [--conta <conta>] --saida <arquivo>
    python3 app.py chave revogar <nome>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from banco import Banco, Erro
from trinca.medida import comparar, medir, Medida

MCP_VERSOES = ("2025-06-18", "2025-03-26", "2024-11-05")
MAX_CORPO = 12 * 1024 * 1024  # foto em base64 de até ~8 MB
LADO_MAX = 1600  # a máscara sai no tamanho da foto: acima disso só gasta CPU
LIMIAR = 0.5
DEMO_POR_HORA = 30
COR = (255, 59, 48)


# ------------------------------------------------------------------ modelo
class Analisador:
    """Envolve o modelo (qualquer objeto com .prever(img, limiar) -> (máscara bool, notas)) e as regras de medida."""

    def __init__(self, modelo=None):
        self.modelo = modelo
        self.erro: str | None = None

    def carregar(self, caminho: Path, url: str | None, sha: str | None) -> None:
        try:
            if not caminho.exists() and url:
                tmp = caminho.with_suffix(".baixando")
                urllib.request.urlretrieve(url, tmp)  # noqa: S310 (URL fixa do ambiente, não do usuário)
                digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
                if sha and digest != sha:
                    tmp.unlink()
                    raise RuntimeError(f"sha256 do modelo não confere ({digest[:12]}…)")
                tmp.rename(caminho)
            from trinca.onnx_modelo import ModeloOnnx

            self.modelo = ModeloOnnx(caminho, threads=int(os.environ.get("TRINCA_THREADS", "2")),
                                     dispositivo=os.environ.get("TRINCA_DISPOSITIVO", "cpu"))
        except Exception as e:  # noqa: BLE001 (o /health mostra; o serviço continua de pé para o resto)
            self.erro = str(e)[:300]

    @staticmethod
    def abrir(dados: bytes) -> Image.Image:
        try:
            img = Image.open(io.BytesIO(dados))
            img = ImageOps.exif_transpose(img).convert("RGB")  # foto de celular vem deitada pelo EXIF
        except Exception:  # noqa: BLE001
            raise Erro(422, "foto_invalida", "não consegui abrir a foto (envie JPEG ou PNG)") from None
        if max(img.size) > LADO_MAX:
            img.thumbnail((LADO_MAX, LADO_MAX), Image.LANCZOS)
        return img

    def analisar(self, img: Image.Image, mm_por_px: float | None = None) -> tuple[Medida, np.ndarray, list[float]]:
        if self.modelo is None:
            raise Erro(503, "modelo_ausente", self.erro or "o modelo ainda está carregando")
        mascara, notas = self.modelo.prever(img, LIMIAR)
        return medir(mascara, mm_por_px), mascara, notas


def png_da_mascara(mascara: np.ndarray) -> bytes:
    alfa = Image.fromarray((mascara * 220).astype(np.uint8))
    cor = Image.new("RGBA", alfa.size, COR + (0,))
    cor.putalpha(alfa)
    b = io.BytesIO()
    cor.save(b, "PNG", optimize=True)
    return b.getvalue()


def jpeg_miniatura(img: Image.Image) -> bytes:
    m = img.copy()
    m.thumbnail((640, 640))
    b = io.BytesIO()
    m.save(b, "JPEG", quality=82)
    return b.getvalue()


def foto_do_corpo(x: dict) -> bytes:
    f = x.get("foto")
    if not isinstance(f, str) or not f:
        raise Erro(422, "foto", "envie `foto` em base64 (JPEG ou PNG)")
    f = re.sub(r"^data:image/[a-z]+;base64,", "", f)
    try:
        return base64.b64decode(f, validate=False)
    except Exception:  # noqa: BLE001
        raise Erro(422, "foto", "base64 inválido") from None


# ------------------------------------------------------------------ webhook (sem SSRF)
def endereco_publico(url: str) -> bool:
    try:
        host = urllib.parse.urlparse(url).hostname or ""
        ips = {ai[4][0] for ai in socket.getaddrinfo(host, 443)}
    except Exception:  # noqa: BLE001
        return False
    return bool(ips) and all(ipaddress.ip_address(i).is_global for i in ips)


def avisar(webhook: str | None, carga: dict) -> None:
    if not webhook or not endereco_publico(webhook):
        return

    def mandar():
        try:
            req = urllib.request.Request(webhook, json.dumps(carga, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=8).read(1)  # noqa: S310 (https e IP público conferidos acima)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"evento": "webhook_falhou", "camera": carga.get("camera"), "erro": str(e)[:120]}), flush=True)

    threading.Thread(target=mandar, daemon=True).start()


# ------------------------------------------------------------------ operações
class Contexto:
    def __init__(self, banco: Banco, analisador: Analisador):
        self.banco, self.analisador = banco, analisador
        self._demo: dict[str, deque] = defaultdict(deque)
        self._trava = threading.Lock()

    def cota_demo(self, ip: str) -> None:
        agora = time.time()
        with self._trava:
            fila = self._demo[ip]
            while fila and agora - fila[0] > 3600:
                fila.popleft()
            if len(fila) >= DEMO_POR_HORA:
                raise Erro(429, "cota", f"a demonstração aceita {DEMO_POR_HORA} fotos por hora; com chave não há esse teto")
            fila.append(agora)


def op_analisar(ctx: Contexto, x: dict, quem, ip: str) -> dict:
    if quem is None:
        ctx.cota_demo(ip)
    img = Analisador.abrir(foto_do_corpo(x))
    mm = x.get("mm_por_px")
    med, mascara, notas = ctx.analisador.analisar(img, float(mm) if mm else None)
    return {"medida": med.como_dict(), "tem_trinca": med.area_px > 0, "deteccoes": len(notas),
            "largura": img.size[0], "altura": img.size[1],
            "mascara_png": base64.b64encode(png_da_mascara(mascara)).decode()}


def op_enviar(ctx: Contexto, x: dict, quem, ip: str) -> dict:
    cam = ctx.banco.camera(quem, x.get("camera"))
    img = Analisador.abrir(foto_do_corpo(x))
    med, mascara, _ = ctx.analisador.analisar(img, cam["mm_por_px"])
    anterior = ctx.banco.ultima(cam["id"])
    comp = None
    if anterior:
        ant = Medida(anterior["area_px"], anterior["comprimento_px"], anterior["largura_media_px"],
                     anterior["comprimento_mm"], anterior["largura_media_mm"], anterior["classe"])
        comp = comparar(ant, med)
    lido = ctx.banco.gravar(cam["id"], med.como_dict(), comp, jpeg_miniatura(img), png_da_mascara(mascara))
    if lido["alerta"]:
        avisar(cam["webhook"], {"evento": "trinca_cresceu", "camera": cam["id"], "nome": cam["nome"],
                                "motivos": lido["motivos"], "leitura": lido["id"], "quando": lido["quando"]})
    return lido


_CAM = {"type": "integer", "description": "id da câmera"}
_FOTO = {"type": "string", "description": "foto em base64 (JPEG ou PNG; data URL aceita)"}

# nome: (método, caminho REST, escopo, descrição, esquema de entrada, função(ctx, args, quem, ip))
OPS: dict[str, tuple] = {
    "analisar_foto": ("POST", "/api/analisar", "aberta",
                      "Acha a trinca numa foto e mede (comprimento e largura média em px; em mm se `mm_por_px` vier). "
                      "Sem chave é a demonstração, com teto por hora.",
                      {"type": "object", "properties": {"foto": _FOTO, "mm_por_px": {"type": "number"}}, "required": ["foto"]},
                      op_analisar),
    "camera_criar": ("POST", "/api/cameras", "escrita",
                     "Cadastra uma câmera. `mm_por_px` (escala da parede, com marcador) liga a medida em mm; `webhook` (https) "
                     "recebe o aviso quando a trinca cresce.",
                     {"type": "object", "properties": {"nome": {"type": "string"}, "mm_por_px": {"type": "number"},
                                                       "webhook": {"type": "string"}}, "required": ["nome"]},
                     lambda c, x, q, ip: c.banco.camera_criar(q, x.get("nome", ""), x.get("mm_por_px"), x.get("webhook"))),
    "camera_listar": ("GET", "/api/cameras", "leitura", "As câmeras desta conta com a última leitura de cada uma.",
                      {"type": "object", "properties": {}}, lambda c, x, q, ip: {"cameras": c.banco.cameras(q)}),
    "camera_enviar_foto": ("POST", "/api/cameras/{camera}/fotos", "escrita",
                           "Foto nova de uma câmera: mede, compara com a leitura anterior e avisa se a trinca cresceu.",
                           {"type": "object", "properties": {"camera": _CAM, "foto": _FOTO}, "required": ["camera", "foto"]},
                           op_enviar),
    "camera_serie": ("GET", "/api/cameras/{camera}/serie", "leitura", "A série de leituras de uma câmera, da mais antiga à mais nova.",
                     {"type": "object", "properties": {"camera": _CAM, "limite": {"type": "integer", "minimum": 1, "maximum": 2000}},
                      "required": ["camera"]},
                     lambda c, x, q, ip: {"camera": c.banco.camera(q, x.get("camera")),
                                          "leituras": c.banco.serie(c.banco.camera(q, x.get("camera"))["id"], x.get("limite", 200))}),
}


def executar(ctx: Contexto, nome: str, args, quem: dict | None, ip: str = "") -> dict:
    """Ponto único de autorização: REST e MCP passam por aqui."""
    if nome not in OPS:
        raise Erro(404, "operacao_desconhecida", f"operação {nome!r} não existe")
    if not isinstance(args, dict):
        raise Erro(422, "corpo_invalido", "argumentos devem ser um objeto")
    escopo = OPS[nome][2]
    if escopo != "aberta":
        if quem is None:
            raise Erro(401, "sem_chave", "envie Authorization: Bearer <chave>")
        if escopo == "escrita" and quem["escopo"] != "escrita":
            raise Erro(403, "escopo", "esta chave é só de leitura")
    return OPS[nome][5](ctx, args, quem["nome"] if quem else None, ip)


def openapi() -> dict:
    caminhos: dict = {}
    for nome, (metodo, rota, escopo, desc, esquema, _) in OPS.items():
        op = {"operationId": nome, "summary": desc, "x-escopo": escopo, "responses": {"200": {"description": "ok"}}}
        props = {k: v for k, v in esquema.get("properties", {}).items() if f"{{{k}}}" not in rota}
        if metodo == "POST":
            op["requestBody"] = {"content": {"application/json": {"schema": {"type": "object", "properties": props,
                                 "required": [r for r in esquema.get("required", []) if r in props]}}}}
        elif props:
            op["parameters"] = [{"name": k, "in": "query", "schema": v} for k, v in props.items()]
        for k in re.findall(r"{(\w+)}", rota):
            op.setdefault("parameters", []).insert(0, {"name": k, "in": "path", "required": True, "schema": esquema["properties"][k]})
        if escopo == "aberta":
            op["security"] = [{}, {"chave": []}]
        caminhos.setdefault(rota, {})[metodo.lower()] = op
    return {"openapi": "3.1.0", "info": {"title": "Trinca Aberta", "version": "1"},
            "components": {"securitySchemes": {"chave": {"type": "http", "scheme": "bearer"}}},
            "security": [{"chave": []}], "paths": caminhos}


def mcp(ctx: Contexto, corpo, quem: dict | None, ip: str) -> tuple[int, dict | None]:
    if not isinstance(corpo, dict) or corpo.get("jsonrpc") != "2.0":
        return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "requisição JSON-RPC 2.0 inválida"}}
    rid, m, p = corpo.get("id"), corpo.get("method"), corpo.get("params") or {}
    if rid is None:
        return 202, None

    def ok(r):
        return 200, {"jsonrpc": "2.0", "id": rid, "result": r}

    if m == "initialize":
        v = p.get("protocolVersion")
        return ok({"protocolVersion": v if v in MCP_VERSOES else MCP_VERSOES[0], "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": "trinca-aberta", "version": "1"}})
    if m == "ping":
        return ok({})
    if m == "tools/list":
        return ok({"tools": [{"name": n, "description": o[3], "inputSchema": o[4],
                              "annotations": {"readOnlyHint": o[2] in ("leitura", "aberta")}} for n, o in OPS.items()]})
    if m == "tools/call":
        try:
            r = executar(ctx, p.get("name"), p.get("arguments") or {}, quem, ip)
            return ok({"content": [{"type": "text", "text": json.dumps(r, ensure_ascii=False)}], "structuredContent": r})
        except Erro as e:
            return ok({"isError": True, "content": [{"type": "text", "text": f"{e.codigo}: {e.mensagem}"}]})
    return 200, {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"método {m!r} não suportado"}}


# ------------------------------------------------------------------ HTTP
PAGINA = (Path(__file__).resolve().parent / "pagina.html")


def _rota(metodo: str, caminho: str) -> tuple[str, dict] | None:
    for nome, o in OPS.items():
        if o[0] != metodo:
            continue
        padrao = "^" + re.sub(r"{(\w+)}", r"(?P<\1>[0-9]+)", o[1]) + "$"
        m = re.match(padrao, caminho)
        if m:
            return nome, m.groupdict()
    return None


def fabrica(ctx: Contexto):
    class H(BaseHTTPRequestHandler):
        server_version = "trinca-aberta"

        def log_message(self, *a):  # o log é o JSON que _json escreve
            pass

        def _ip(self) -> str:
            return self.headers.get("CF-Connecting-IP") or self.client_address[0]

        def _quem(self) -> dict | None:
            a = self.headers.get("Authorization", "")
            return ctx.banco.quem(a[7:].strip()) if a.startswith("Bearer ") else None

        def _env(self, status: int, corpo: bytes, tipo: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(corpo)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(corpo)

        def _json(self, status: int, obj) -> None:
            self._env(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", {"Cache-Control": "no-store"})

        def _corpo(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_CORPO:
                raise Erro(413, "grande_demais", "corpo acima de 12 MB")
            bruto = self.rfile.read(n) if n else b"{}"
            try:
                return json.loads(bruto or b"{}")
            except json.JSONDecodeError:
                raise Erro(400, "json_invalido", "corpo não é JSON") from None

        def _tratar(self, metodo: str):
            u = urllib.parse.urlparse(self.path)
            caminho = u.path
            try:
                if caminho == "/health" and metodo == "GET":
                    return self._json(200, {"ok": True, "modelo": ctx.analisador.modelo is not None, "erro": ctx.analisador.erro,
                                           "dispositivo": getattr(ctx.analisador.modelo, "provedor", None)})
                if caminho == "/" and metodo == "GET":
                    return self._env(200, PAGINA.read_bytes(), "text/html; charset=utf-8", {"Cache-Control": "public, max-age=300"})
                if caminho in ("/robots.txt", "/sitemap.xml") and metodo == "GET":
                    # o host entra no /sitemap-produtos.xml da genesisinnovation.io (PRODUTOS_SUBDOMINIO), que lê este sitemap
                    base = "https://" + (self.headers.get("Host") or "trinca.genesisinnovation.io").split(",")[0].strip()
                    if caminho == "/robots.txt":
                        return self._env(200, f"User-agent: *\nAllow: /\nDisallow: /api/\nDisallow: /imagens/\nSitemap: {base}/sitemap.xml\n".encode(),
                                         "text/plain; charset=utf-8")
                    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                           f"<url><loc>{base}/</loc></url></urlset>\n")
                    return self._env(200, xml.encode(), "application/xml; charset=utf-8")
                if caminho == "/openapi.json" and metodo == "GET":
                    return self._json(200, openapi())
                if caminho == "/mcp" and metodo == "POST":
                    st, r = mcp(ctx, self._corpo(), self._quem(), self._ip())
                    return self._json(st, r) if r is not None else self._env(st, b"", "text/plain")
                if caminho.startswith("/imagens/") and metodo == "GET":
                    nome = caminho.rsplit("/", 1)[-1]
                    quem = self._quem()
                    if quem is None or ctx.banco.dono_da_imagem(nome) != quem["nome"]:
                        raise Erro(404, "imagem", "não existe")
                    return self._env(200, ctx.banco.imagem(nome), "image/png" if nome.endswith(".png") else "image/jpeg",
                                     {"Cache-Control": "private, max-age=86400"})
                achado = _rota(metodo, caminho)
                if achado is None:
                    raise Erro(404, "rota_desconhecida", "rota não existe (veja /openapi.json)")
                nome, params = achado
                args = self._corpo() if metodo == "POST" else {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
                args.update({k: int(v) for k, v in params.items()})
                return self._json(200, executar(ctx, nome, args, self._quem(), self._ip()))
            except Erro as e:
                return self._json(e.status, {"erro": e.codigo, "mensagem": e.mensagem})
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"evento": "erro", "rota": caminho, "erro": repr(e)[:200]}), flush=True)
                return self._json(500, {"erro": "interno", "mensagem": "erro interno"})

        def do_GET(self):
            self._tratar("GET")

        def do_POST(self):
            self._tratar("POST")

    return H



def servidor(pasta: Path, porta: int, analisador: Analisador | None = None, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    ctx = Contexto(Banco(pasta), analisador or Analisador())
    s = ThreadingHTTPServer((host, porta), fabrica(ctx))
    s.ctx = ctx
    return s


VAST_REF = "v0.2.0"
MODELO_URL = "https://github.com/thiagopatzdorf/trinca-aberta/releases/download/v0.1.0/trinca-aberta-nano.onnx"
MODELO_SHA = "006f7c498aca49a5d64178dbbf132ebba38bf805e022389c8e76dba6768487a6"


def cmd_vast(a, vast_cls=None) -> int:
    from trinca import vast

    v = (vast_cls or vast.Vast)(os.environ.get("VAST_API_KEY", ""))
    if a.acao == "ofertas":
        print(json.dumps([vast.resumo(o, a.cameras) for o in v.ofertas(5, a.teto_hora)], ensure_ascii=False, indent=1))
        return 0
    if a.acao in ("estado", "apagar"):
        if not a.id:
            print("informe o id da instância", file=sys.stderr)
            return 2
        if a.acao == "apagar":
            v.apagar(a.id)
            print(json.dumps({"apagada": a.id}))
            return 0
        inst = v.instancia(a.id)
        print(json.dumps({"id": a.id, "estado": inst.get("actual_status"), "endereco": vast.endereco(inst)}))
        return 0
    if not a.chave_saida:
        print("use --chave-saida <arquivo>: a chave das câmeras não vai para a tela", file=sys.stderr)
        return 2
    if a.id:
        ofertas = [{"id": a.id}]
    else:
        ofertas = v.ofertas(5, a.teto_hora)
        if not ofertas:
            print("nenhuma GPU dentro do filtro e do teto agora", file=sys.stderr)
            return 1
    import secrets

    chave = "tra_" + secrets.token_urlsafe(32)
    fd = os.open(a.chave_saida, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(chave + "\n")
    roteiro = vast.script(a.ref, MODELO_URL, MODELO_SHA, hashlib.sha256(chave.encode()).hexdigest())
    for o in ofertas:  # oferta da Vast some entre a busca e o aluguel (medido em 17/12): tenta a próxima mais barata
        try:
            id_ = v.criar(o["id"], roteiro)
        except vast.ErroVast as e:
            if "no_such_ask" in str(e) and o is not ofertas[-1]:
                continue
            print(str(e), file=sys.stderr)
            return 1
        if "dph_total" in o:
            print(json.dumps({"escolhida": vast.resumo(o, a.cameras)}, ensure_ascii=False), flush=True)
        break
    print(json.dumps({"instancia": id_, "chave_em": str(a.chave_saida), "proximo": f"python3 app.py vast estado {id_}"}))
    return 0


def main(argv: list[str] | None = None) -> int:
    pasta = Path(os.environ.get("DATA_DIR", "./data"))
    ap = argparse.ArgumentParser(description="Trinca Aberta")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("chave")
    c.add_argument("acao", choices=["criar", "revogar"])
    c.add_argument("nome")
    c.add_argument("--escopo", default="escrita")
    c.add_argument("--saida", type=Path)
    c.add_argument("--conta", help="conta dona das câmeras (padrão: o próprio nome)")
    v = sub.add_parser("vast", help="rodar numa GPU da Vast com a SUA chave (VAST_API_KEY)")
    v.add_argument("acao", choices=["ofertas", "subir", "estado", "apagar"])
    v.add_argument("id", nargs="?", type=int, help="oferta (subir, opcional) ou instância (estado, apagar)")
    v.add_argument("--cameras", type=int, default=1)
    v.add_argument("--teto-hora", type=float, help="não alugar acima de US$/h")
    v.add_argument("--chave-saida", type=Path, help="subir: arquivo onde nasce a chave da Trinca (0600)")
    v.add_argument("--ref", default=VAST_REF, help="tag do repo público a rodar")
    a = ap.parse_args(argv)
    if a.cmd == "vast":
        return cmd_vast(a)
    if a.cmd == "chave":
        b = Banco(pasta)
        if a.acao == "revogar":
            b.chave_revogar(a.nome)
            print(json.dumps({"revogada": a.nome}))
            return 0
        if not a.saida:
            print("use --saida <arquivo>: a chave não vai para a tela", file=sys.stderr)
            return 2
        chave = b.chave_criar(a.nome, a.escopo, a.conta)
        fd = os.open(a.saida, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(chave + "\n")
        print(json.dumps({"criada": a.nome, "escopo": a.escopo, "arquivo": str(a.saida), "tamanho": len(chave)}))
        return 0

    s = servidor(pasta, int(os.environ.get("PORT", "8080")))
    if os.environ.get("TRINCA_CHAVE_HASH"):  # máquina subida por `app.py vast subir`: a chave das câmeras chega só como hash
        s.ctx.banco.chave_registrar_hash("vast", os.environ["TRINCA_CHAVE_HASH"], "escrita", "vast")
    caminho = Path(os.environ.get("TRINCA_MODELO", str(pasta / "modelo.onnx")))
    threading.Thread(target=s.ctx.analisador.carregar, daemon=True,
                     args=(caminho, os.environ.get("TRINCA_MODELO_URL"), os.environ.get("TRINCA_MODELO_SHA256"))).start()
    print(json.dumps({"evento": "no_ar", "porta": s.server_address[1]}), flush=True)
    s.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
