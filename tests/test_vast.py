import hashlib
import io
import json
import os
import stat
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as A  # noqa: E402
from banco import Banco, Erro  # noqa: E402
from trinca import vast  # noqa: E402
from trinca.onnx_modelo import provedores  # noqa: E402

OFERTA = {"id": 7, "gpu_name": "RTX 3060", "dph_total": 0.056, "geolocation": "PL", "reliability2": 0.99}


class Resposta(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class AbridorFalso:
    """Faz o papel da API da Vast e guarda cada pedido, para o teste ver o que sairia da máquina do cliente."""

    def __init__(self, respostas):
        self.respostas, self.pedidos = respostas, []

    def __call__(self, req, timeout=None):
        corpo = json.loads(req.data) if req.data else None
        self.pedidos.append((req.get_method(), req.full_url, dict(req.header_items()), corpo))
        return Resposta(json.dumps(self.respostas[(req.get_method(), req.full_url.split("/api")[1])]).encode())


def test_sem_chave_da_vast_nao_chama_nada():
    with pytest.raises(vast.ErroVast, match="VAST_API_KEY"):
        vast.Vast("")


def test_custo_e_o_preco_da_vast_sem_nada_por_cima():
    r = vast.resumo(OFERTA, cameras=4)
    assert r["usd_dia"] == round(0.056 * 24, 2) and r["usd_dia_por_camera"] == round(0.056 * 24 / 4, 4)


def test_teto_por_hora_entra_no_filtro_e_ordena_pelo_mais_barato():
    q = vast.filtro(3, 0.1)
    assert q["dph_total"] == {"lte": 0.1} and q["order"] == [["dph_total", "asc"]] and q["limit"] == 3
    assert q["direct_port_count"] == {"gte": 1}  # sem porta direta a câmera não alcança a máquina
    # onnxruntime-gpu 1.32 é CUDA 13, que não roda em Pascal: a GTX 1080 do 1º teste subiu e caiu calada na CPU
    assert q["cuda_max_good"] == {"gte": 13.0} and q["compute_cap"] == {"gte": 750} and "13.0" in vast.IMAGEM


def test_script_roda_codigo_publico_numa_tag_e_confere_o_modelo():
    s = vast.script("v0.2.0", "https://x/m.onnx", "a" * 64, "b" * 64)
    assert "--branch v0.2.0 https://github.com/thiagopatzdorf/trinca-aberta" in s
    assert "TRINCA_MODELO_SHA256=" + "a" * 64 in s and "TRINCA_DISPOSITIVO=gpu" in s and "onnxruntime-gpu" in s


def test_endereco_so_existe_depois_que_a_vast_mapeia_a_porta():
    assert vast.endereco({"public_ipaddr": "1.2.3.4", "ports": {}}) is None
    inst = {"public_ipaddr": "1.2.3.4\n", "ports": {"8080/tcp": [{"HostIp": "0.0.0.0", "HostPort": "41234"}]}}
    assert vast.endereco(inst) == "http://1.2.3.4:41234"


def test_subir_grava_a_chave_0600_e_so_o_hash_vai_para_a_vast(tmp_path, monkeypatch):
    ab = AbridorFalso({("POST", "/v0/bundles/"): {"offers": [OFERTA]},
                       ("PUT", "/v0/asks/7/"): {"success": True, "new_contract": 99}})
    monkeypatch.setenv("VAST_API_KEY", "segredo-do-cliente")
    saida = tmp_path / "chave.txt"
    a = Namespace(acao="subir", id=None, cameras=1, teto_hora=None, chave_saida=saida, ref="v0.2.0")
    assert A.cmd_vast(a, vast_cls=lambda k: vast.Vast(k, abrir=ab)) == 0
    chave = saida.read_text().strip()
    assert stat.S_IMODE(os.stat(saida).st_mode) == 0o600
    enviado = json.dumps([p[3] for p in ab.pedidos])
    assert chave not in enviado and hashlib.sha256(chave.encode()).hexdigest() in enviado
    assert ab.pedidos[1][3]["image"] == vast.IMAGEM and ab.pedidos[1][3]["env"] == {"-p 8080:8080": "1"}
    assert ab.pedidos[0][2]["Authorization"] == "Bearer segredo-do-cliente"


def test_subir_sem_arquivo_de_chave_recusa_antes_de_alugar(capsys):
    ab = AbridorFalso({})
    a = Namespace(acao="subir", id=None, cameras=1, teto_hora=None, chave_saida=None, ref="v0.2.0")
    assert A.cmd_vast(a, vast_cls=lambda k: vast.Vast("k", abrir=ab)) == 2 and ab.pedidos == []


def test_vast_que_nao_cria_contrato_vira_erro_e_nao_sucesso():
    ab = AbridorFalso({("PUT", "/v0/asks/7/"): {"success": False, "msg": "sem saldo"}})
    with pytest.raises(vast.ErroVast, match="não criou"):
        vast.Vast("k", abrir=ab).criar(7, "true")


def test_gpu_pedida_sem_placa_falha_em_vez_de_cair_calada_na_cpu():
    assert provedores("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert provedores("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"])[0] == "CUDAExecutionProvider"
    assert provedores("auto", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="não vê a GPU"):
        provedores("gpu", ["CPUExecutionProvider"])


def test_chave_que_chega_so_como_hash_autentica_e_reinicio_nao_duplica(tmp_path):
    b = Banco(tmp_path)
    chave = "tra_x"
    h = hashlib.sha256(chave.encode()).hexdigest()
    b.chave_registrar_hash("vast", h, "escrita", "vast")
    b.chave_registrar_hash("vast", h, "escrita", "vast")
    assert b.quem(chave) == {"nome": "vast", "escopo": "escrita"}
    with pytest.raises(Erro):
        b.chave_registrar_hash("x", "nao-e-hash", "escrita", "x")


def test_oferta_que_some_antes_do_aluguel_passa_para_a_proxima_mais_barata(tmp_path, monkeypatch):
    erro = {"success": False, "error": "invalid_args", "msg": "error 404/3603: no_such_ask"}

    class Abridor(AbridorFalso):
        def __call__(self, req, timeout=None):
            if req.full_url.endswith("/asks/7/"):
                self.pedidos.append(("PUT", req.full_url, {}, None))
                import urllib.error
                raise urllib.error.HTTPError(req.full_url, 400, "x", {}, io.BytesIO(json.dumps(erro).encode()))
            return super().__call__(req, timeout)

    ab = Abridor({("POST", "/v0/bundles/"): {"offers": [OFERTA, dict(OFERTA, id=8)]},
                  ("PUT", "/v0/asks/8/"): {"success": True, "new_contract": 100}})
    a = Namespace(acao="subir", id=None, cameras=1, teto_hora=None, chave_saida=tmp_path / "c", ref="v0.2.0")
    assert A.cmd_vast(a, vast_cls=lambda k: vast.Vast("k", abrir=ab)) == 0
    assert [p[1].split("/api")[1] for p in ab.pedidos] == ["/v0/bundles/", "/v0/asks/7/", "/v0/asks/8/"]
