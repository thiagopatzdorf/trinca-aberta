"""Exporta um tamanho treinado para ONNX e PROVA a paridade com o PyTorch no conjunto de teste.

    python exportar.py --dados <base> --saida <saida do treino> --tamanho nano

Grava <saida>/<tamanho>/onnx/<arquivo>.onnx e <saida>/<tamanho>/paridade.json com a IoU média entre a máscara do
PyTorch (rfdetr.predict) e a do nosso caminho numpy + onnxruntime, e as fotos/s do ONNX em CPU.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI))
from trinca.onnx_modelo import ModeloOnnx  # noqa: E402
from treinar import LIMIAR, classe, mascara_prevista  # noqa: E402


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--tamanho", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    pasta = a.saida / a.tamanho
    modelo = classe(a.tamanho)(pretrain_weights=str(pasta / "checkpoint_best_total.pth"))
    arquivo = modelo.export(output_dir=str(pasta / "onnx"), verbose=False)
    caminho = Path(arquivo) if arquivo and Path(arquivo).suffix == ".onnx" else next((pasta / "onnx").glob("*.onnx"))
    onnx = ModeloOnnx(caminho, threads=a.threads)

    imagens = sorted(glob.glob(str(a.dados / "images" / "test" / "*.jpg")))
    ious, piores = [], []
    for p in imagens:
        img = Image.open(p).convert("RGB")
        w, h = img.size
        ref = mascara_prevista(modelo.predict(img, threshold=LIMIAR), h, w)
        nosso, _ = onnx.prever(img, LIMIAR)
        v = iou(ref, nosso)
        ious.append(v)
        piores.append((v, Path(p).stem))

    fotos = [Image.open(p).convert("RGB") for p in imagens[:30]]
    for f in fotos[:3]:
        onnx.prever(f, LIMIAR)
    t0 = time.perf_counter()
    for f in fotos:
        onnx.prever(f, LIMIAR)
    fps = round(len(fotos) / (time.perf_counter() - t0), 2)

    r = {
        "tamanho": a.tamanho,
        "onnx": caminho.name,
        "onnx_mb": round(caminho.stat().st_size / 1e6, 1),
        "entrada": [onnx.altura, onnx.largura],
        "iou_media_torch_vs_onnx": round(float(np.mean(ious)), 4),
        "iou_minima": round(float(np.min(ious)), 4),
        "imagens_ate_0_95": int(sum(v < 0.95 for v in ious)),
        "piores": [s for _, s in sorted(piores)[:5]],
        "imagens_por_s_onnx_cpu": fps,
        "cpu_threads": a.threads,
    }
    (pasta / "paridade.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
