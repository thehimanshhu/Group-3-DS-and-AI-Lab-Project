# The web service (app/server.py: Gradio app, REST API, Telegram webhook) for Google Cloud Run. CPU only.
# Layers go from least to most often changed, so a code-only change rebuilds only the last COPY layers:
# system packages -> Python packages -> model weights -> code.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf GRADIO_ANALYTICS_ENABLED=False MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements-app.txt .
# No BuildKit cache mount for pip: Cloud Build workers start empty, so it would not survive between builds; the
# whole layer is reused from the registry instead (cloudbuild.yaml).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements-app.txt

# The F-01 checkpoint and config at a fixed commit of the model repository, and the XLS-R layout they need, go into
# the image, so a cold start reads them from disk instead of downloading 1.3 GB (XLS-R: only its config.json). The app loads the same commit
# (MODEL_REVISION, read by src/inference.py) and never goes online for them (HF_HUB_OFFLINE).
ARG MODEL_REPO=TarikaHedaoo/indic-deepfake-voice-detection
ARG MODEL_REVISION=8c341c75fc1327dd9778a66515b859b37219783c
RUN python -c "from huggingface_hub import hf_hub_download; \
[hf_hub_download('$MODEL_REPO', f, revision='$MODEL_REVISION') for f in ('F-01/best.pt', 'F-01/config.yaml')]; \
hf_hub_download('facebook/wav2vec2-xls-r-300m', 'config.json')"
ENV MODEL_REVISION=$MODEL_REVISION HF_HUB_OFFLINE=1

COPY configs/ configs/
COPY src/ src/
COPY app/ app/

ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-keep-alive 30"]
