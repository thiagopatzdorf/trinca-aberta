import base64
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app as A  # noqa: E402


class ModeloEscuro:
    """Modelo falso: trinca = pixel escuro. Deixa o teste provar o serviço sem o ONNX."""

    def prever(self, img, limiar):
        m = np.asarray(img.convert("L")) < 60
        return m, [0.9] if m.any() else []


def foto(comprimento: int) -> str:
    img = Image.new("RGB", (300, 120), (200, 200, 200))
    ImageDraw.Draw(img).line([(20, 60), (20 + comprimento, 60)], fill=(10, 10, 10), width=5)
    b = io.BytesIO()
    img.save(b, "JPEG", quality=95)
    return base64.b64encode(b.getvalue()).decode()


@pytest.fixture()
def srv(tmp_path):
    s = A.servidor(tmp_path, 0, A.Analisador(ModeloEscuro()), host="127.0.0.1")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.base = f"http://127.0.0.1:{s.server_address[1]}"
    s.chave = s.ctx.banco.chave_criar("obra-a", "escrita")
    s.outra = s.ctx.banco.chave_criar("obra-b", "escrita")
    s.leitura = s.ctx.banco.chave_criar("obra-a-painel", "leitura", conta="obra-a")
    yield s
    s.shutdown()


def chamar(s, metodo, caminho, corpo=None, chave=None):
    h = {"Content-Type": "application/json"}
    if chave:
        h["Authorization"] = f"Bearer {chave}"
    req = urllib.request.Request(s.base + caminho, json.dumps(corpo).encode() if corpo is not None else None, h, method=metodo)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def test_demonstracao_sem_chave_acha_e_mede_a_trinca(srv):
    st, r = chamar(srv, "POST", "/api/analisar", {"foto": foto(200)})
    assert st == 200 and r["tem_trinca"]
    assert 180 <= r["medida"]["comprimento_px"] <= 215
    assert base64.b64decode(r["mascara_png"]).startswith(b"\x89PNG")


def test_demonstracao_tem_teto_por_ip(srv, monkeypatch):
    monkeypatch.setattr(A, "DEMO_POR_HORA", 2)
    assert chamar(srv, "POST", "/api/analisar", {"foto": foto(50)})[0] == 200
    assert chamar(srv, "POST", "/api/analisar", {"foto": foto(50)})[0] == 200
    assert chamar(srv, "POST", "/api/analisar", {"foto": foto(50)})[0] == 429
    assert chamar(srv, "POST", "/api/analisar", {"foto": foto(50)}, srv.chave)[0] == 200  # com chave não há teto


def test_foto_que_nao_e_imagem_devolve_422_e_nao_500(srv):
    st, r = chamar(srv, "POST", "/api/analisar", {"foto": base64.b64encode(b"isto nao e foto").decode()})
    assert st == 422 and r["erro"] == "foto_invalida"


def test_sem_modelo_carregado_responde_503_explicando(tmp_path):
    ctx = A.Contexto(A.Banco(tmp_path), A.Analisador())
    with pytest.raises(A.Erro) as e:
        A.executar(ctx, "analisar_foto", {"foto": foto(50)}, None, "1.1.1.1")
    assert e.value.status == 503


def test_serie_da_camera_avisa_quando_a_trinca_cresce(srv):
    st, cam = chamar(srv, "POST", "/api/cameras", {"nome": "Garagem, pilar 3"}, srv.chave)
    assert st == 200
    st, l1 = chamar(srv, "POST", f"/api/cameras/{cam['id']}/fotos", {"foto": foto(120)}, srv.chave)
    assert st == 200 and l1["alerta"] is False  # primeira leitura não tem com quem comparar
    st, l2 = chamar(srv, "POST", f"/api/cameras/{cam['id']}/fotos", {"foto": foto(123)}, srv.chave)
    assert l2["alerta"] is False  # 3 px é ruído
    st, l3 = chamar(srv, "POST", f"/api/cameras/{cam['id']}/fotos", {"foto": foto(200)}, srv.chave)
    assert l3["alerta"] is True and any("comprimento" in m for m in l3["motivos"])
    st, s = chamar(srv, "GET", f"/api/cameras/{cam['id']}/serie", chave=srv.leitura)
    assert st == 200 and [x["alerta"] for x in s["leituras"]] == [False, False, True]


def test_camera_de_uma_conta_nao_aparece_para_outra(srv):
    _, cam = chamar(srv, "POST", "/api/cameras", {"nome": "Obra A"}, srv.chave)
    assert chamar(srv, "GET", f"/api/cameras/{cam['id']}/serie", chave=srv.outra)[0] == 404
    assert chamar(srv, "POST", f"/api/cameras/{cam['id']}/fotos", {"foto": foto(50)}, srv.outra)[0] == 404
    assert chamar(srv, "GET", "/api/cameras", chave=srv.outra)[1]["cameras"] == []


def test_chave_de_leitura_nao_envia_foto_nem_cria_camera(srv):
    assert chamar(srv, "POST", "/api/cameras", {"nome": "x"}, srv.leitura)[0] == 403


def test_imagem_da_leitura_so_abre_com_a_chave_do_dono(srv):
    _, cam = chamar(srv, "POST", "/api/cameras", {"nome": "Obra A"}, srv.chave)
    _, l1 = chamar(srv, "POST", f"/api/cameras/{cam['id']}/fotos", {"foto": foto(80)}, srv.chave)
    url = srv.base + "/imagens/" + l1["miniatura"]
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {srv.chave}"})) as r:
        assert r.status == 200 and r.read(3) == b"\xff\xd8\xff"
    for h in ({}, {"Authorization": f"Bearer {srv.outra}"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(url, headers=h))
        assert e.value.code == 404


def test_webhook_so_aceita_https_e_nunca_chama_ip_interno(srv):
    assert chamar(srv, "POST", "/api/cameras", {"nome": "x", "webhook": "http://exemplo.com"}, srv.chave)[0] == 422
    assert A.endereco_publico("https://127.0.0.1/x") is False
    assert A.endereco_publico("https://169.254.169.254/latest") is False


def test_mcp_lista_as_mesmas_operacoes_do_openapi_e_chama(srv):
    st, r = chamar(srv, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    nomes = {t["name"] for t in r["result"]["tools"]}
    ops = {op["operationId"] for p in A.openapi()["paths"].values() for op in p.values()}
    assert nomes == ops == set(A.OPS)
    st, r = chamar(srv, "POST", "/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                         "params": {"name": "analisar_foto", "arguments": {"foto": foto(100)}}})
    assert r["result"]["structuredContent"]["tem_trinca"] is True


def test_health_diz_se_o_modelo_carregou(srv):
    st, r = chamar(srv, "GET", "/health")
    assert st == 200 and r["modelo"] is True


def test_robots_e_sitemap_existem_para_o_indice_de_produtos_da_casa(srv):
    # o /sitemap-produtos.xml da genesisinnovation.io lê o /sitemap.xml de cada host em PRODUTOS_SUBDOMINIO;
    # sem esta rota o host novo entraria no índice apontando para um 404
    with urllib.request.urlopen(srv.base + "/robots.txt") as r:
        robots = r.read().decode()
    assert "Sitemap:" in robots and "Disallow: /imagens/" in robots
    with urllib.request.urlopen(srv.base + "/sitemap.xml") as r:
        assert r.headers["Content-Type"].startswith("application/xml") and b"<urlset" in r.read()
