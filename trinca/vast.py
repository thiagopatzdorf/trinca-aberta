"""A Trinca Aberta numa GPU da Vast, com a chave da Vast do PRÓPRIO cliente: sem intermediário, ele paga a Vast direto.

    python3 app.py vast ofertas                      # as GPUs mais baratas que servem, com o custo por dia
    python3 app.py vast subir --chave-saida chave.txt # aluga a mais barata, sobe a Trinca do repo público, devolve o endereço
    python3 app.py vast estado <id>                  # endereço e /health da instância
    python3 app.py vast apagar <id>                  # devolve a máquina (a cobrança para)

A chave da Vast vem da variável VAST_API_KEY e nunca é impressa. A chave da Trinca para as câmeras nasce na máquina do
cliente: só o sha256 vai para a instância (TRINCA_CHAVE_HASH), então nem a Vast nem nós vemos a chave.
Por que não uma imagem nossa: a máquina roda uma imagem pública da NVIDIA e baixa o código do repo público numa tag e o
modelo da release conferido pelo sha256 — o cliente audita tudo o que roda, e não depende de registro nosso.
"""
from __future__ import annotations

import json
import shlex
import urllib.error
import urllib.request

API = "https://console.vast.ai/api"
# onnxruntime-gpu 1.32 carrega CUDA 13 + cuDNN 9 (medido em 17/12: na imagem 12.6 faltou libcublasLt.so.13 e o modelo caiu
# calado na CPU). Ubuntu 24.04 = Python 3.12, a versão em que o app roda.
IMAGEM = "nvidia/cuda:13.0.3-cudnn-runtime-ubuntu24.04"
REPO = "https://github.com/thiagopatzdorf/trinca-aberta"
PORTA = 8080
DISCO_GB = 20
# O que a máquina precisa: 1 GPU com 8 GB (o nano usa ~1 GB, a folga é para o maior modelo), driver com CUDA 13 e placa
# Turing ou mais nova (o CUDA 13 deixou de lado Pascal e Volta: a GTX 1080 do 1º teste nem teria como), porta direta
# para a câmera falar com ela e confiabilidade alta (câmera que perde a máquina perde a leitura do dia).
FILTRO = {
    "verified": {"eq": True}, "rentable": {"eq": True}, "rented": {"eq": False}, "num_gpus": {"eq": 1},
    "gpu_ram": {"gte": 8000}, "cuda_max_good": {"gte": 13.0}, "compute_cap": {"gte": 750}, "direct_port_count": {"gte": 1},
    "inet_down": {"gte": 100}, "reliability2": {"gte": 0.98}, "order": [["dph_total", "asc"]], "type": "on-demand",
}


class ErroVast(RuntimeError):
    pass


def filtro(limite: int = 5, teto_hora: float | None = None) -> dict:
    q = dict(FILTRO, limit=limite)
    if teto_hora is not None:
        q["dph_total"] = {"lte": teto_hora}
    return q


def resumo(oferta: dict, cameras: int = 1) -> dict:
    """Custo de deixar a máquina ligada o dia todo, por câmera. É o preço da Vast, sem nada nosso por cima."""
    dia = oferta["dph_total"] * 24
    return {"oferta": oferta["id"], "gpu": oferta.get("gpu_name"), "lugar": oferta.get("geolocation"),
            "usd_hora": round(oferta["dph_total"], 4), "usd_dia": round(dia, 2),
            "usd_dia_por_camera": round(dia / max(cameras, 1), 4), "confiabilidade": oferta.get("reliability2")}


def script(ref: str, modelo_url: str, modelo_sha: str, chave_hash: str) -> str:
    """O que a máquina roda ao subir: código do repo público na tag `ref`, modelo da release conferido, e o servidor."""
    q = shlex.quote
    return " && ".join([
        "set -e",
        "export DEBIAN_FRONTEND=noninteractive",
        "apt-get update -qq && apt-get install -y -qq python3-venv git ca-certificates >/dev/null",
        "python3 -m venv /opt/venv",
        "/opt/venv/bin/pip install -q numpy==2.5.3 pillow==13.0.0 scikit-image==0.26.0 onnxruntime-gpu==1.32.0",
        f"git clone -q --depth 1 --branch {q(ref)} {REPO} /opt/trinca",
        "mkdir -p /data && cd /opt/trinca",
        f"exec env DATA_DIR=/data PORT={PORTA} TRINCA_DISPOSITIVO=gpu TRINCA_MODELO_URL={q(modelo_url)} "
        f"TRINCA_MODELO_SHA256={q(modelo_sha)} TRINCA_CHAVE_HASH={q(chave_hash)} /opt/venv/bin/python app.py",
    ])


def pedido(script_txt: str) -> dict:
    """Corpo do PUT /asks/<oferta>/: imagem pública, porta da Trinca aberta e o script como comando do contêiner."""
    return {"client_id": "me", "image": IMAGEM, "disk": DISCO_GB, "label": "trinca-aberta",
            "env": {f"-p {PORTA}:{PORTA}": "1"}, "runtype": "args", "args": ["bash", "-c", script_txt]}


def endereco(inst: dict) -> str | None:
    """http://<ip>:<porta pública> da porta 8080 do contêiner; None enquanto a Vast não mapeou."""
    mapa = (inst.get("ports") or {}).get(f"{PORTA}/tcp") or []
    ip = inst.get("public_ipaddr")
    if not mapa or not ip:
        return None
    return f"http://{ip.strip()}:{mapa[0]['HostPort']}"


class Vast:
    def __init__(self, chave: str, abrir=urllib.request.urlopen):
        if not chave:
            raise ErroVast("falta VAST_API_KEY (a chave da SUA conta da Vast)")
        self._chave, self._abrir = chave, abrir

    def _ir(self, metodo: str, caminho: str, corpo: dict | None = None) -> dict:
        req = urllib.request.Request(API + caminho, method=metodo,
                                     data=json.dumps(corpo).encode() if corpo is not None else None,
                                     headers={"Authorization": f"Bearer {self._chave}", "Content-Type": "application/json"})
        try:
            with self._abrir(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:  # o corpo da Vast diz o porquê; a chave não está nele
            raise ErroVast(f"Vast {e.code} em {caminho}: {e.read()[:300].decode(errors='replace')}") from None

    def ofertas(self, limite: int = 5, teto_hora: float | None = None) -> list[dict]:
        return self._ir("POST", "/v0/bundles/", filtro(limite, teto_hora)).get("offers", [])

    def criar(self, oferta: int, script_txt: str) -> int:
        r = self._ir("PUT", f"/v0/asks/{int(oferta)}/", pedido(script_txt))
        if not r.get("success") or not r.get("new_contract"):
            raise ErroVast(f"a Vast não criou a instância: {json.dumps(r)[:300]}")
        return int(r["new_contract"])

    def instancia(self, id_: int) -> dict:
        r = self._ir("GET", f"/v0/instances/{int(id_)}/")
        return r.get("instances") or r

    def apagar(self, id_: int) -> None:
        self._ir("DELETE", f"/v0/instances/{int(id_)}/")
