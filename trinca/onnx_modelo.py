"""O modelo exportado em ONNX, rodado só com onnxruntime + numpy (sem PyTorch: o serviço cabe num contêiner pequeno).

Reproduz o caminho do `RFDETR.predict()` do rfdetr 1.13: redimensiona bilinear com centro de meio pixel e sem
antialias, normaliza pela média/desvio do ImageNet, sigmoide por classe, e a máscara de cada consulta acima do limiar
é redimensionada (logit, bilinear) ao tamanho da foto e cortada em 0. A paridade com o PyTorch é medida no teste da
base (`treino/exportar.py`), não suposta.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _eixo(saida: int, entrada: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Índices e pesos da interpolação bilinear com centro de meio pixel (align_corners=False do PyTorch)."""
    pos = (np.arange(saida, dtype=np.float64) + 0.5) * (entrada / saida) - 0.5
    pos = np.clip(pos, 0, entrada - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, entrada - 1)
    return i0, i1, (pos - i0).astype(np.float32)


def redimensionar(arr: np.ndarray, altura: int, largura: int) -> np.ndarray:
    """Bilinear sem antialias sobre os dois últimos eixos (…, H, W). O `resize` do PIL suaviza ao reduzir e muda a nota."""
    y0, y1, wy = _eixo(altura, arr.shape[-2])
    x0, x1, wx = _eixo(largura, arr.shape[-1])
    a = arr.astype(np.float32, copy=False)
    linhas = a[..., y0, :] * (1 - wy)[:, None] + a[..., y1, :] * wy[:, None]
    return linhas[..., x0] * (1 - wx) + linhas[..., x1] * wx


def preparar(img: Image.Image, altura: int, largura: int) -> np.ndarray:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0  # C, H, W
    rgb = redimensionar(rgb, altura, largura)
    rgb = (rgb - MEDIA[:, None, None]) / DESVIO[:, None, None]
    return rgb[None].astype(np.float32)


def sigmoide(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def uniao_das_mascaras(logits: np.ndarray, mascaras: np.ndarray, altura: int, largura: int, limiar: float) -> tuple[np.ndarray, list[float]]:
    """Máscara única (o produto mede trinca, não instância) das consultas com alguma classe acima do limiar."""
    notas = sigmoide(logits).max(axis=-1)  # (Q,)
    escolhidas = np.nonzero(notas > limiar)[0]
    uniao = np.zeros((altura, largura), dtype=bool)
    for q in escolhidas:
        uniao |= redimensionar(mascaras[q], altura, largura) > 0.0
    return uniao, [float(notas[q]) for q in escolhidas]


def provedores(dispositivo: str, disponiveis: list[str]) -> list[str]:
    """`cpu` (o padrão, o do cluster) ou `auto`: GPU da NVIDIA quando o onnxruntime-gpu a enxerga, senão CPU.
    `gpu` exige a placa: máquina alugada para GPU que caísse calada na CPU custaria o preço da GPU rodando 20x mais devagar."""
    if dispositivo == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in disponiveis:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if dispositivo == "gpu":
        raise RuntimeError("TRINCA_DISPOSITIVO=gpu, mas o onnxruntime não vê a GPU (falta onnxruntime-gpu ou o driver)")
    return ["CPUExecutionProvider"]


class ModeloOnnx:
    def __init__(self, caminho: str | Path, threads: int | None = None, dispositivo: str = "cpu"):
        import onnxruntime as ort

        opcoes = ort.SessionOptions()
        if threads:
            opcoes.intra_op_num_threads = threads
        self.sessao = ort.InferenceSession(str(caminho), opcoes,
                                           providers=provedores(dispositivo, ort.get_available_providers()))
        self.provedor = self.sessao.get_providers()[0]
        entrada = self.sessao.get_inputs()[0]
        self.nome_entrada = entrada.name
        self.altura, self.largura = int(entrada.shape[2]), int(entrada.shape[3])

    def _saidas(self, brutas: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Acha logits (1, Q, C) e máscaras (1, Q, h, w) pelo formato: o nome das saídas muda entre versões do exportador."""
        logits = mascaras = None
        for b in brutas:
            if b.ndim == 4:
                mascaras = b[0]
            elif b.ndim == 3 and b.shape[-1] != 4:
                logits = b[0]
        if logits is None or mascaras is None:
            raise ValueError(f"saídas inesperadas: {[b.shape for b in brutas]}")
        return logits, mascaras

    def prever(self, img: Image.Image, limiar: float = 0.5) -> tuple[np.ndarray, list[float]]:
        largura, altura = img.size
        brutas = self.sessao.run(None, {self.nome_entrada: preparar(img, self.altura, self.largura)})
        logits, mascaras = self._saidas(brutas)
        return uniao_das_mascaras(logits, mascaras, altura, largura, limiar)
