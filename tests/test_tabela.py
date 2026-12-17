import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "treino"))

import tabela  # noqa: E402

RESULTADOS = sorted((RAIZ / "treino" / "resultados").iterdir())


def test_readme_diverge_do_metricas_json_da_ultima_rodada():
    texto = (RAIZ / "README.md").read_text(encoding="utf-8")
    assert tabela.com_tabela(texto, tabela.gerar(RESULTADOS[-1])) == texto


def test_numero_digitado_a_mao_na_tabela_e_pego(tmp_path):
    for p in RESULTADOS[-1].glob("*.json"):
        (tmp_path / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    nano = json.loads((tmp_path / "nano.json").read_text(encoding="utf-8"))
    nano["teste_pixel"]["f1"] = 0.99
    (tmp_path / "nano.json").write_text(json.dumps(nano), encoding="utf-8")
    texto = (RAIZ / "README.md").read_text(encoding="utf-8")
    assert tabela.com_tabela(texto, tabela.gerar(tmp_path)) != texto


def test_pasta_sem_metricas_recusa_gerar(tmp_path):
    try:
        tabela.gerar(tmp_path)
    except SystemExit:
        return
    raise AssertionError("gerou tabela sem nenhuma medida")
