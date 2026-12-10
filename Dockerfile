# The web service (app/server.py: Gradio app, REST API, Telegram webhook) for Google Cloud Run. CPU only.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf GRADIO_ANALYTICS_ENABLED=False MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements-app.txt

# The F-01 checkpoint and config, and the XLS-R layout they need, go into the image at build time, so a cold start
# reads them from disk instead of downloading 1.3 GB.
COPY configs/deploy.yaml configs/deploy.yaml
RUN python -c "import yaml; from huggingface_hub import hf_hub_download; from transformers import Wav2Vec2Config; \
m = yaml.safe_load(open('configs/deploy.yaml'))['model']; \
[hf_hub_download(m['hub_repo'], f) for f in (m['checkpoint'], m['config'])]; \
Wav2Vec2Config.from_pretrained('facebook/wav2vec2-xls-r-300m')"
ENV HF_HUB_OFFLINE=1

COPY src/ src/
COPY app/ app/
COPY configs/ configs/

ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-keep-alive 30"]
