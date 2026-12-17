"""Gera a tabela de medidas do README a partir dos metricas.json de uma rodada de treino (nenhum número digitado).

    python treino/tabela.py treino/resultados/2026-12-11 --gravar   # reescreve o bloco <!-- medidas --> do README
    python treino/tabela.py treino/resultados/2026-12-11            # só imprime

O teste tests/test_tabela.py falha se o README divergir do que esta função gera.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent
README = AQUI.parent / "README.md"
ORDEM = ["nano", "small", "medium", "large", "xlarge", "2xlarge"]
ABRE, FECHA = "<!-- medidas -->", "<!-- /medidas -->"


def _br(x: float, casas: int) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def gerar(pasta: Path) -> str:
    tam = {}
    paridade = {}
    for p in sorted(pasta.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "teste_pixel" in d:
            tam[d["tamanho"]] = d
        elif "iou_media_torch_vs_onnx" in d:
            paridade[d["tamanho"]] = d
    if not tam:
        raise SystemExit(f"nenhum metricas.json em {pasta}")
    n = {d["teste_pixel"]["imagens"] for d in tam.values()}
    linhas = [
        f"Rodada de {pasta.name}, base crack-seg, {'/'.join(map(str, n))} imagens de teste, medida por pixel no limiar "
        f"{_br(next(iter(tam.values()))['limiar'], 1)}. Fonte: `treino/resultados/{pasta.name}/`.",
        "",
        "| tamanho | épocas | F1 | IoU | precisão | revocação | imagens/s GPU | imagens/s CPU (4 threads) | peso |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nome in sorted(tam, key=lambda k: ORDEM.index(k) if k in ORDEM else 99):
        d, t = tam[nome], tam[nome]["teste_pixel"]
        gpu = d["gpu"].replace("NVIDIA ", "").replace("-40GB", "")
        linhas.append(f"| {nome} | {d['epocas']} | {_br(t['f1'], 3)} | {_br(t['iou'], 3)} | {_br(t['precisao'], 3)} | "
                      f"{_br(t['revocacao'], 3)} | {_br(d['imagens_por_s_gpu'], 1)} ({gpu}) | {_br(d['imagens_por_s_cpu'], 2)} | "
                      f"{_br(d['peso_mb'], 0)} MB |")
    for nome, p in paridade.items():
        linhas += ["", f"ONNX do {nome} (o que o serviço roda, sem PyTorch): IoU médio contra o modelo original "
                   f"{_br(p['iou_media_torch_vs_onnx'], 3)} nas mesmas imagens, {p['imagens_ate_0_95']} abaixo de 0,95 "
                   f"(mínimo {_br(p['iou_minima'], 3)}), {_br(p['imagens_por_s_onnx_cpu'], 2)} imagens/s em CPU com "
                   f"{p['cpu_threads']} threads, {_br(p['onnx_mb'], 0)} MB."]
    return "\n".join(linhas)


def com_tabela(texto: str, tabela: str) -> str:
    a, b = texto.index(ABRE) + len(ABRE), texto.index(FECHA)
    return texto[:a] + "\n" + tabela + "\n" + texto[b:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pasta", type=Path)
    ap.add_argument("--gravar", action="store_true")
    a = ap.parse_args()
    tabela = gerar(a.pasta)
    if a.gravar:
        README.write_text(com_tabela(README.read_text(encoding="utf-8"), tabela), encoding="utf-8")
    print(tabela)


if __name__ == "__main__":
    main()
