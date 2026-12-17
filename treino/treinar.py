"""Treina um tamanho do RF-DETR-Seg na base de trincas e mede no conjunto de teste.

Roda na GPU alugada (Vast). Grava em <saida>/<tamanho>/:
  metricas.json  IoU/F1/precisão/revocação por pixel no teste, imagens/s na GPU e na CPU, tempo de treino
  amostras/      as previsões do teste (máscara em PNG) para o vídeo e para a conferência a olho
O peso fica em <saida>/<tamanho>/checkpoint_best_total.pth (vai para o bucket, não para o Git).

    python treinar.py --dados <pasta com data.yaml> --tamanho nano --epocas 40 --saida <pasta>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinca.medida import contagem_pixel, mascara_de_poligonos, resumo_pixel  # noqa: E402

TAMANHOS = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
    "xlarge": "RFDETRSegXLarge",
    "2xlarge": "RFDETRSeg2XLarge",
}
LIMIAR = 0.5


def classe(tamanho: str):
    import rfdetr

    return getattr(rfdetr, TAMANHOS[tamanho])


def mascara_prevista(det, altura: int, largura: int) -> np.ndarray:
    """União das máscaras com nota acima do limiar (o produto mede trinca, não instância)."""
    if det is None or getattr(det, "mask", None) is None or len(det) == 0:
        return np.zeros((altura, largura), dtype=bool)
    return np.asarray(det.mask, dtype=bool).any(axis=0)


def avaliar(modelo, dados: Path, amostras: Path | None) -> dict:
    vp = fp = fn = 0
    imagens = sorted(glob.glob(str(dados / "images" / "test" / "*.jpg")))
    for caminho in imagens:
        img = Image.open(caminho).convert("RGB")
        w, h = img.size
        rotulo = dados / "labels" / "test" / (Path(caminho).stem + ".txt")
        linhas = rotulo.read_text().splitlines() if rotulo.exists() else []
        verdade = mascara_de_poligonos(linhas, w, h)
        det = modelo.predict(img, threshold=LIMIAR)
        prev = mascara_prevista(det, h, w)
        a, b, c = contagem_pixel(prev, verdade)
        vp, fp, fn = vp + a, fp + b, fn + c
        if amostras is not None:
            Image.fromarray((prev * 255).astype(np.uint8)).save(amostras / (Path(caminho).stem + ".png"))
    return {"imagens": len(imagens), **{k: round(v, 4) for k, v in resumo_pixel(vp, fp, fn).items()}}


def velocidade(modelo, dados: Path, n: int = 100) -> float:
    """Imagens por segundo, uma por vez (o caso da câmera), depois de aquecer."""
    imagens = [Image.open(p).convert("RGB") for p in sorted(glob.glob(str(dados / "images" / "test" / "*.jpg")))[:n]]
    for img in imagens[:5]:
        modelo.predict(img, threshold=LIMIAR)
    t0 = time.perf_counter()
    for img in imagens:
        modelo.predict(img, threshold=LIMIAR)
    return round(len(imagens) / (time.perf_counter() - t0), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True, type=Path)
    ap.add_argument("--tamanho", required=True, choices=sorted(TAMANHOS))
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--acumular", type=int, default=2)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--so-avaliar", action="store_true")
    args = ap.parse_args()

    destino = args.saida / args.tamanho
    destino.mkdir(parents=True, exist_ok=True)
    Modelo = classe(args.tamanho)

    t0 = time.time()
    if not args.so_avaliar:
        Modelo().train(
            dataset_dir=str(args.dados),
            epochs=args.epocas,
            batch_size=args.lote,
            grad_accum_steps=args.acumular,
            output_dir=str(destino),
        )
    treino_s = round(time.time() - t0)

    peso = destino / "checkpoint_best_total.pth"
    modelo = Modelo(pretrain_weights=str(peso))
    amostras = destino / "amostras"
    amostras.mkdir(exist_ok=True)
    teste = avaliar(modelo, args.dados, amostras)
    gpu = velocidade(modelo, args.dados)

    import torch

    cpu = None
    if os.environ.get("MEDIR_CPU", "1") == "1":
        torch.set_num_threads(int(os.environ.get("CPU_THREADS", "4")))
        modelo_cpu = Modelo(pretrain_weights=str(peso), device="cpu")
        cpu = velocidade(modelo_cpu, args.dados, n=20)

    metricas = {
        "tamanho": args.tamanho,
        "epocas": args.epocas,
        "treino_s": treino_s,
        "teste_pixel": teste,
        "limiar": LIMIAR,
        "imagens_por_s_gpu": gpu,
        "imagens_por_s_cpu": cpu,
        "cpu_threads": int(os.environ.get("CPU_THREADS", "4")),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "peso_mb": round(peso.stat().st_size / 1e6, 1),
        "rfdetr": __import__("rfdetr").__version__ if hasattr(__import__("rfdetr"), "__version__") else None,
    }
    (destino / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=1))
    print(json.dumps(metricas, ensure_ascii=False))


if __name__ == "__main__":
    main()
