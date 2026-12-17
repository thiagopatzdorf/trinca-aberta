# Trinca Aberta (sistema web com volume de dados, publicado por apps/factory/bin/sistema_novo.py).
# Base por digest (a mesma dos outros sistemas), processo sem root (uid 10001) e raiz só leitura: escreve só em /data.
# O modelo ONNX não entra na imagem: é baixado uma vez para /data na partida e conferido pelo sha256 (TRINCA_MODELO_*).
FROM python:3.12-slim@sha256:05cda9777409a9c3ffddd94a4c476b79f0769a0b4857f0c7ed9226b6800b0d6f

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 DATA_DIR=/data
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py banco.py pagina.html sistema.json ./
COPY trinca ./trinca
RUN python -m compileall -q --invalidation-mode unchecked-hash /app
RUN mkdir /data && chown 10001 /data
USER 10001
VOLUME /data
EXPOSE 8080
CMD ["python3", "app.py"]
