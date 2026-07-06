FROM python:3.11-slim

WORKDIR /app

# build-essential is only needed for packages that compile C extensions;
# wipe the apt lists right after so the layer stays small
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# deliberately NOT requirements.txt — the API serves pre-trained artifacts,
# so TensorFlow stays out and the image lands around ~300MB instead of 2GB+
COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY configs/ ./configs/

# these have to exist at runtime even when empty (volume mounts land here)
RUN mkdir -p models reports/figures data/raw data/processed

ENV PYTHONPATH=/app/src
ENV CONFIG_PATH=/app/configs/config.yaml
ENV MODELS_DIR=/app/models

EXPOSE 8000

# hit the health endpoint with stdlib urllib — no curl in slim images
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
