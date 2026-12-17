import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trinca.medida import (  # noqa: E402
    Medida,
    classificar_abertura,
    comparar,
    comprimento_esqueleto,
    contagem_pixel,
    mascara_de_poligonos,
    medir,
    resumo_pixel,
)


def test_trinca_diagonal_nao_e_subestimada_por_contar_pixel():
    e = np.eye(50, dtype=bool)
    assert math.isclose(comprimento_esqueleto(e), 49 * math.sqrt(2))


def test_esqueleto_em_L_nao_conta_a_diagonal_do_canto():
    e = np.zeros((5, 5), dtype=bool)
    e[0, 0:3] = True
    e[0:3, 2] = True  # L: 2 + 2 ligações retas
    assert comprimento_esqueleto(e) == 4.0


def test_faixa_horizontal_mede_comprimento_e_largura():
    m = np.zeros((40, 200), dtype=bool)
    m[18:22, 20:180] = True  # 160 x 4
    medida = medir(m)
    assert 150 <= medida.comprimento_px <= 160
    assert 3.8 <= medida.largura_media_px <= 4.4


def test_escala_em_mm_classifica_pela_abertura():
    m = np.zeros((40, 200), dtype=bool)
    m[18:22, 20:180] = True
    medida = medir(m, mm_por_px=0.25)  # ~1 mm de abertura
    assert medida.classe == "trinca"
    assert classificar_abertura(0.3) == "fissura"
    assert classificar_abertura(12) == "brecha"


def test_mascara_vazia_nao_quebra_nem_inventa_trinca():
    assert medir(np.zeros((10, 10), dtype=bool)) == Medida(0, 0.0, 0.0)


def test_poligono_yolo_vira_mascara_na_posicao_certa():
    m = mascara_de_poligonos(["0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5"], 100, 100)
    assert m[30, 30] and not m[80, 80]
    assert 1500 <= m.sum() <= 1800


def test_metricas_somam_pixels_do_conjunto():
    prev = np.array([[1, 1, 0, 0]], dtype=bool)
    verd = np.array([[0, 1, 1, 0]], dtype=bool)
    vp, fp, fn = contagem_pixel(prev, verd)
    assert (vp, fp, fn) == (1, 1, 1)
    r = resumo_pixel(vp, fp, fn)
    assert math.isclose(r["iou"], 1 / 3) and math.isclose(r["f1"], 0.5)


def test_ruido_de_poucos_pixels_entre_duas_fotos_nao_dispara_alerta():
    a = Medida(400, 100.0, 4.0)
    b = Medida(410, 104.0, 3.9)
    assert comparar(a, b)["alerta"] is False


def test_trinca_que_cresceu_dispara_alerta_com_motivo():
    a = Medida(400, 100.0, 4.0)
    b = Medida(520, 130.0, 4.0)
    r = comparar(a, b)
    assert r["alerta"] and "comprimento +30%" in r["motivos"]


def test_trinca_que_so_abriu_dispara_alerta_pela_area():
    a = Medida(400, 100.0, 4.0)
    b = Medida(600, 102.0, 5.9)
    r = comparar(a, b)
    assert r["alerta"] and any("abrindo" in m for m in r["motivos"])


def test_parede_limpa_que_ganhou_trinca_dispara_alerta():
    r = comparar(Medida(0, 0.0, 0.0), Medida(50, 20.0, 2.5))
    assert r["alerta"] and "trinca nova" in r["motivos"]


def test_mudanca_de_classe_vira_motivo():
    a = Medida(400, 100.0, 4.0, 25.0, 1.0, "trinca")
    b = Medida(410, 101.0, 4.06, 25.25, 1.6, "rachadura")
    assert "trinca → rachadura" in comparar(a, b)["motivos"]
