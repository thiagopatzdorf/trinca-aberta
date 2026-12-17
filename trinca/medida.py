"""Medida de trinca a partir da máscara do modelo, e a regra de alerta por crescimento.

Tudo aqui é função pura sobre arrays: o modelo propõe a máscara, estas regras decidem. Nada de modelo nesta camada,
para que o alerta seja o mesmo em qualquer máquina e possa ser provado por teste.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize

# Classificação usual da literatura brasileira de patologia das construções pela abertura (mm). Não é norma: serve
# para o painel falar a língua do engenheiro, que decide no laudo.
CLASSES_ABERTURA_MM = (
    (0.5, "fissura"),
    (1.5, "trinca"),
    (5.0, "rachadura"),
    (10.0, "fenda"),
    (math.inf, "brecha"),
)

# Crescimento que dispara alerta. Abaixo disso é ruído de luz, foco ou máscara (a mesma trinca muda alguns pixels
# entre duas fotos sem ter mudado de verdade).
CRESCIMENTO_MIN_PCT = 10.0
CRESCIMENTO_MIN_PX = 8.0


def mascara_de_poligonos(linhas: list[str], largura: int, altura: int) -> np.ndarray:
    """Rótulo YOLO-seg (classe x1 y1 x2 y2 ... normalizados) vira uma máscara booleana única."""
    img = Image.new("1", (largura, altura), 0)
    desenho = ImageDraw.Draw(img)
    for linha in linhas:
        valores = linha.split()
        if len(valores) < 7:  # classe + ao menos 3 pontos
            continue
        coords = [float(v) for v in valores[1:]]
        pontos = [(coords[i] * largura, coords[i + 1] * altura) for i in range(0, len(coords) - 1, 2)]
        desenho.polygon(pontos, fill=1)
    return np.array(img, dtype=bool)


def contagem_pixel(previsto: np.ndarray, verdade: np.ndarray) -> tuple[int, int, int]:
    """Verdadeiro positivo, falso positivo e falso negativo por pixel."""
    previsto = previsto.astype(bool)
    verdade = verdade.astype(bool)
    return (
        int(np.logical_and(previsto, verdade).sum()),
        int(np.logical_and(previsto, ~verdade).sum()),
        int(np.logical_and(~previsto, verdade).sum()),
    )


def resumo_pixel(vp: int, fp: int, fn: int) -> dict[str, float]:
    """IoU, F1 (Dice), precisão e revocação somados sobre o conjunto inteiro (não média por imagem)."""
    def razao(a: float, b: float) -> float:
        return a / b if b else 0.0

    return {
        "iou": razao(vp, vp + fp + fn),
        "f1": razao(2 * vp, 2 * vp + fp + fn),
        "precisao": razao(vp, vp + fp),
        "revocacao": razao(vp, vp + fn),
    }


def comprimento_esqueleto(esqueleto: np.ndarray) -> float:
    """Comprimento do esqueleto em px: vizinho reto vale 1, diagonal vale √2, cada ligação contada uma vez.

    Contar pixels do esqueleto subestima trinca diagonal em ~30%; pesar a ligação evita isso.
    """
    e = esqueleto.astype(bool)
    reto = np.logical_and(e[:, :-1], e[:, 1:]).sum() + np.logical_and(e[:-1, :], e[1:, :]).sum()
    diag_a = np.logical_and(e[:-1, :-1], e[1:, 1:])
    diag_b = np.logical_and(e[:-1, 1:], e[1:, :-1])
    # Diagonal que já tem um caminho reto pelo canto (formato em L) não é ligação nova: sem isso o L conta 2+√2.
    canto_a = np.logical_or(e[:-1, 1:], e[1:, :-1])
    canto_b = np.logical_or(e[:-1, :-1], e[1:, 1:])
    diag = np.logical_and(diag_a, ~canto_a).sum() + np.logical_and(diag_b, ~canto_b).sum()
    return float(reto + diag * math.sqrt(2))


@dataclass(frozen=True)
class Medida:
    area_px: int
    comprimento_px: float
    largura_media_px: float
    comprimento_mm: float | None = None
    largura_media_mm: float | None = None
    classe: str | None = None

    def como_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def classificar_abertura(largura_mm: float) -> str:
    for teto, nome in CLASSES_ABERTURA_MM:
        if largura_mm < teto:
            return nome
    return CLASSES_ABERTURA_MM[-1][1]


def medir(mascara: np.ndarray, mm_por_px: float | None = None) -> Medida:
    """Área, comprimento pelo esqueleto e largura média (área ÷ comprimento).

    Sem escala (`mm_por_px`) só há px: o alerta funciona por crescimento relativo, a classe em mm fica vazia.
    """
    m = mascara.astype(bool)
    area = int(m.sum())
    if area == 0:
        return Medida(0, 0.0, 0.0)
    comprimento = comprimento_esqueleto(skeletonize(m))
    comprimento = max(comprimento, 1.0)  # mancha sem esqueleto ainda tem tamanho
    largura = area / comprimento
    if mm_por_px is None:
        return Medida(area, comprimento, largura)
    largura_mm = largura * mm_por_px
    return Medida(area, comprimento, largura, comprimento * mm_por_px, largura_mm, classificar_abertura(largura_mm))


def comparar(anterior: Medida, atual: Medida) -> dict:
    """A trinca cresceu entre duas fotos da mesma câmera? Precisa passar dos dois limiares (percentual e absoluto)."""
    def variacao(a: float, b: float) -> tuple[float, float]:
        delta = b - a
        pct = (delta / a * 100.0) if a else (100.0 if b else 0.0)
        return delta, pct

    d_comp, pct_comp = variacao(anterior.comprimento_px, atual.comprimento_px)
    d_area, pct_area = variacao(anterior.area_px, atual.area_px)
    cresceu_comp = d_comp >= CRESCIMENTO_MIN_PX and pct_comp >= CRESCIMENTO_MIN_PCT
    cresceu_area = d_area >= CRESCIMENTO_MIN_PX * 2 and pct_area >= CRESCIMENTO_MIN_PCT
    nova = anterior.area_px == 0 and atual.area_px > 0
    motivos = []
    if nova:
        motivos.append("trinca nova")
    if cresceu_comp:
        motivos.append(f"comprimento +{pct_comp:.0f}%")
    if cresceu_area and not cresceu_comp:
        motivos.append(f"área +{pct_area:.0f}% (abrindo)")
    mudou_classe = anterior.classe is not None and atual.classe is not None and anterior.classe != atual.classe
    if mudou_classe:
        motivos.append(f"{anterior.classe} → {atual.classe}")
    return {
        "alerta": bool(motivos),
        "motivos": motivos,
        "comprimento_pct": round(pct_comp, 1),
        "area_pct": round(pct_area, 1),
    }
