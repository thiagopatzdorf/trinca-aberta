#!/usr/bin/env bash
# Prepara a máquina alugada e treina os tamanhos pedidos, um depois do outro.
#   bash rodar.sh <pasta de trabalho> "nano:40 small:40 medium:40 large:30:4"   (tamanho:épocas[:lote])
# Deixa <trabalho>/saida/<tamanho>/metricas.json e o log em <trabalho>/treino.log.
set -euo pipefail
TRAB=${1:?pasta de trabalho}
PLANO=${2:-"nano:40"}
AQUI=$(cd "$(dirname "$0")/.." && pwd)
ZIP_SHA=814b566d61e890024d15f22a3e6b14e252f781ab83f60a8d59e6684817efecdc
mkdir -p "$TRAB/dados" "$TRAB/saida"

if ! python -c "import rfdetr" 2>/dev/null; then
  pip install -q "rfdetr[train]==1.13.1" scikit-image
fi

if [ ! -f "$TRAB/dados/data.yaml" ]; then
  curl -sL -o "$TRAB/crack-seg.zip" https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip
  echo "$ZIP_SHA  $TRAB/crack-seg.zip" | sha256sum -c -
  python -m zipfile -e "$TRAB/crack-seg.zip" "$TRAB/dados"  # a imagem da pytorch não traz unzip
  cp "$AQUI/treino/data.yaml" "$TRAB/dados/data.yaml"
fi

for item in $PLANO; do
  IFS=: read -r tam ep lote <<<"$item"; lote=${lote:-8}; acum=$((16 / lote))  # lote efetivo sempre 16
  [ -f "$TRAB/saida/$tam/metricas.json" ] && { echo "$tam já medido"; continue; }
  echo "== $tam ($ep épocas) $(date -u +%FT%TZ)"
  python "$AQUI/treino/treinar.py" --dados "$TRAB/dados" --tamanho "$tam" --epocas "$ep" --lote "$lote" --acumular "$acum" --saida "$TRAB/saida"
done
echo "== fim $(date -u +%FT%TZ)"
