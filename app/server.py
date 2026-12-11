"""One web service for the detector: the Gradio app, a REST API and a Telegram webhook (Milestone 6).

Run from the repository root:

    pip install -r requirements-app.txt
    uvicorn app.server:app --host 0.0.0.0 --port 8080

Routes:
    /                    the Gradio app of app/app.py (its /gradio_api/... endpoints work as before)
    GET  /api/docs       OpenAPI page for the REST routes (/docs and /redoc redirect to it)
    GET  /health         {"status": "ok", "model": "F-01", "requests_today": ..., "daily_limit": ...}
                         (also /healthz, which works locally; Cloud Run reserves paths ending in z)
    POST /api/predict    multipart upload "file" (wav, mp3, m4a or ogg; 2 to 60 s by default) -> verdict and p_fake
    POST /api/explain    the same upload -> verdict plus a saliency summary (JSON), or the figure with ?format=png
    POST /telegram/webhook   Telegram Bot API updates (only when TELEGRAM_BOT_TOKEN is set)

The model is loaded once, when app/app.py is imported, and shared by all three. Environment variables, on top of
the ones app/app.py reads:
    DAILY_REQUEST_LIMIT      scored clips per container per UTC day, over all routes (default 300; 0 = no limit).
    MIN_CLIP_SECONDS,        shortest and longest accepted clip in seconds (default 2 and 60, from
    MAX_CLIP_SECONDS         configs/deploy.yaml); the minimum can't go below 1 s.
                             A clip rejected for its length or format is not counted.
    TELEGRAM_BOT_TOKEN       token from @BotFather; without it the webhook answers 503
    TELEGRAM_WEBHOOK_SECRET  must match the X-Telegram-Bot-Api-Secret-Token header (set with setWebhook)
"""
import datetime
import hmac
import io
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, File, Query, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import JSONResponse, RedirectResponse, Response  # noqa: E402

from app import app as ui  # noqa: E402  (loads the model; sets the Agg backend of matplotlib)
from app.api_models import (AudioErrorResponse, ClipLengthError, DailyLimitError, ExplainResponse,  # noqa: E402
                            HealthResponse, PredictResponse, RequestError)
from src.explain import saliency, summarise  # noqa: E402
from src.inference import AudioError, check_wave, prepare  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402  (after app.app)

log = logging.getLogger("server")
logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs request URLs, and Bot API URLs hold the token

SETTINGS, LIMITS = ui.SETTINGS, ui.LIMITS  # (min_seconds, max_seconds) from configs/deploy.yaml
MODEL_NAME = SETTINGS["model"]["run"]
FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus"}
MAX_BYTES = 20 * 1024 * 1024  # also the Bot API download limit
NOT_PROOF = "A score is not proof that a recording is fake."
LIMIT_MESSAGE = "Daily limit reached, please try again tomorrow."


class DailyLimit:
    """Counts scored clips per UTC day in this container. limit 0 = no limit."""

    def __init__(self, limit):
        self.limit, self.count, self.day = limit, 0, None
        self._lock = threading.Lock()

    def _roll(self):
        today = datetime.datetime.now(datetime.timezone.utc).date()
        if today != self.day:
            self.day, self.count = today, 0

    def take(self):
        """Count one request; False if today's limit is already used up."""
        with self._lock:
            self._roll()
            if self.limit and self.count >= self.limit:
                return False
            self.count += 1
            return True

    def today(self):
        with self._lock:
            self._roll()
            return self.count


LIMIT = DailyLimit(int(os.environ.get("DAILY_REQUEST_LIMIT", "300")))

# The Gradio functions (check, explain and the examples) all read the upload through ui._load: counting there
# covers the web UI and the /gradio_api endpoints.
_ui_load = ui._load


def _counted_load(audio_path):
    wave = _ui_load(audio_path)  # an empty or unreadable upload is not counted
    if not LIMIT.take():
        raise gr.Error(LIMIT_MESSAGE)
    return wave


ui._load = _counted_load


def score(wave):
    """Preprocessed audio (from prepare) -> the API result."""
    start = time.time()
    result = check_wave(ui.SCORER, wave, SETTINGS)
    return {"verdict": result["verdict"], "p_fake": round(result["p_fake"], 6), "threshold": result["threshold"],
            "uncertain_band": result["uncertain_band"], "duration_s": result["seconds"], "model": result["model"],
            "processing_seconds": round(time.time() - start, 2)}


def warm_up():
    """Score 4 s of quiet noise once at startup: the first forward pass of a new process is about 4 times slower than
    later ones (23 s against 6 to 8 s on Cloud Run), and this moves that cost out of the first user's request."""
    start = time.time()
    check_wave(ui.SCORER, np.random.default_rng(0).normal(0, 0.01, 4 * 16000).astype(np.float32), SETTINGS)
    print(f"Warm-up pass in {time.time() - start:.1f} s", flush=True)


warm_up()

app = FastAPI(title="Indic deepfake voice detector", docs_url="/api/docs", redoc_url=None,
              openapi_url="/api/openapi.json")


def error(status, code, message, **extra):
    return JSONResponse({"error": code, "message": message, **extra}, status_code=status)


def audio_error(exc):
    """422 for a clip that cannot be scored; length errors also carry the measured length and the limits."""
    extra = {}
    if exc.code in ("clip_too_short", "clip_too_long"):
        extra = {"duration_s": exc.duration_s, "min_seconds": LIMITS[0], "max_seconds": LIMITS[1]}
    return error(422, exc.code, str(exc), **extra)


@app.get("/docs", include_in_schema=False)
@app.get("/redoc", include_in_schema=False)
def docs_redirect():
    """The usual FastAPI documentation addresses; the page itself is at /api/docs, out of the Gradio app's way."""
    return RedirectResponse("/api/docs", status_code=307)


@app.get("/health", response_model=HealthResponse, summary="Service status and today's request count")
@app.get("/healthz", response_model=HealthResponse, include_in_schema=False)  # local only: Cloud Run answers /healthz
def healthz():
    """Not counted against the daily limit."""
    return {"status": "ok", "model": MODEL_NAME, "requests_today": LIMIT.today(), "daily_limit": LIMIT.limit}


UPLOAD_RULES = f"""- Formats: wav, mp3, m4a or ogg (also `.oga` and `.opus`), at most 20 MB, sent as the multipart
  form field `file`. Any sample rate or channel count.
- Length: {LIMITS[0]:g} to {LIMITS[1]:g} s of decoded audio, both ends included; otherwise HTTP 422 with the measured
  length.
- Daily limit: `DAILY_REQUEST_LIMIT` scored clips per container per UTC day (300 on the public service), shared with
  the web app and the Telegram bot; beyond it HTTP 429. Rejected clips are not counted.

Languages: trained and tested on English, Hindi, Tamil and Telugu. A score is not proof that a recording is fake."""

PREDICT_DESCRIPTION = f"""Upload one speech recording and get a verdict on whether the voice is real or AI-generated.

{UPLOAD_RULES}

    curl -F file=@clip.wav <base URL>/api/predict
"""

EXPLAIN_DESCRIPTION = f"""The verdict of `/api/predict` plus a saliency map: the gradient of `p_fake` with respect
to the input samples, smoothed over 20 ms, which shows where in the clip the score is most sensitive. It is not proof
of where a fake is. The same computation as the Show saliency button of the web app.

Slower than `/api/predict`, because the gradients are computed on the CPU: on the public service (2 vCPU) a 10 s
clip took 25 s and a 30 s clip 76 s, against 13 s and 34 s for `/api/predict`.

With `format=png` the response is the waveform and saliency figure as a PNG image instead of JSON.

{UPLOAD_RULES}

    curl -F file=@clip.wav <base URL>/api/explain
    curl -F file=@clip.wav "<base URL>/api/explain?format=png" -o saliency.png
"""


def _example(model):
    return {"model": model, "content": {"application/json": {"example": model.model_config["json_schema_extra"]
                                                                       ["examples"][0]}}}


ERROR_RESPONSES = {
    400: {**_example(RequestError), "description": "Empty file (`empty_file`)"},
    413: {**_example(RequestError), "description": "File larger than 20 MB (`file_too_large`)"},
    415: {**_example(RequestError), "description": "Not wav, mp3, m4a or ogg (`unsupported_type`)"},
    422: {"model": ClipLengthError | AudioErrorResponse,
          "description": f"Clip shorter than {LIMITS[0]:g} s or longer than {LIMITS[1]:g} s (`clip_too_short`, "
                         "`clip_too_long`), not decodable (`unreadable`) or silent (`no_speech`). A request without "
                         "the `file` field gets FastAPI's validation error with status 422",
          "content": {"application/json": {"examples": {
              "clip_too_short": {"value": ClipLengthError.model_config["json_schema_extra"]["examples"][0]},
              "unreadable": {"value": AudioErrorResponse.model_config["json_schema_extra"]["examples"][0]}}}}},
    429: {**_example(DailyLimitError), "description": "Daily limit used up (`daily_limit_reached`)"},
}
UPLOAD = File(..., description=f"The recording: wav, mp3, m4a or ogg, {LIMITS[0]:g} to {LIMITS[1]:g} s")


def accept(file):
    """Checks an upload and counts it. Returns (preprocessed audio, None) or (None, the error response)."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in FORMATS:
        return None, error(415, "unsupported_type", f"Unsupported file type '{suffix or 'none'}'. "
                                                    "Send wav, mp3, m4a or ogg.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return None, error(413, "file_too_large", f"The file is larger than {MAX_BYTES // 2**20} MB.")
    if not data:
        return None, error(400, "empty_file", "The file is empty.")
    try:
        wave = prepare(data, LIMITS)
    except AudioError as exc:
        return None, audio_error(exc)
    if not LIMIT.take():  # only clips that will be scored are counted
        return None, error(429, "daily_limit_reached", LIMIT_MESSAGE, limit=LIMIT.limit)
    return wave, None


@app.post("/api/predict", response_model=PredictResponse, summary="Is this voice real or AI-generated?",
          description=PREDICT_DESCRIPTION, responses={200: {"description": "The verdict"}, **ERROR_RESPONSES})
def predict(file: UploadFile = UPLOAD):
    wave, rejected = accept(file)
    return rejected or score(wave)


@app.post("/api/explain", response_model=ExplainResponse, summary="Verdict plus where the score is most sensitive",
          description=EXPLAIN_DESCRIPTION,
          responses={200: {"description": "The verdict and the saliency summary (JSON), or the figure (PNG) with "
                                          "`format=png`",
                           "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}},
                     **ERROR_RESPONSES})
def explain(file: UploadFile = UPLOAD,
            format: Literal["json", "png"] = Query("json", description="json (default) or png for the figure")):
    wave, rejected = accept(file)
    if rejected:
        return rejected
    start = time.time()
    weights = saliency(ui.MODEL, wave, "cpu")  # the fp32 model: int8 layers have no gradients
    if format == "png":
        figure = ui.saliency_figure(wave, weights)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=120)
        plt.close(figure)
        return Response(buffer.getvalue(), media_type="image/png")
    result = score(wave)
    result.pop("uncertain_band")
    result["saliency"] = summarise(weights)
    result["processing_seconds"] = round(time.time() - start, 2)
    return result


# Telegram ---------------------------------------------------------------------------------------------------------

SEEN = deque(maxlen=1000)  # update ids already handled (Telegram resends an update when the reply is slow)
_seen_lock = threading.Lock()
HELP = (f"Send me a voice note or an audio file (English, Hindi, Tamil or Telugu; {LIMITS[0]:g} to {LIMITS[1]:g} s) "
        "and I will say whether the voice is likely real or AI-generated. To see which parts of the clip drove the "
        "score, reply /explain to your voice note or audio file. " + NOT_PROOF)


def _first_time(update_id):
    with _seen_lock:
        if update_id in SEEN:
            return False
        SEEN.append(update_id)
        return True


# One client for all Bot API calls. Cloud Run has no outbound IPv6, and api.telegram.org also resolves to IPv6
# addresses, so connections are bound to IPv4 (local_address 0.0.0.0); failed connections are retried.
TELEGRAM_HTTP = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=3),
                             timeout=httpx.Timeout(15, read=60))


class TelegramError(RuntimeError):
    """A Bot API call failed; the message says which step, without the token."""


class Telegram:
    """The three Bot API calls the webhook needs."""

    def __init__(self, token, client=None):
        self.token = token
        self.api = f"https://api.telegram.org/bot{token}"
        self.files = f"https://api.telegram.org/file/bot{token}"
        self.client = client or TELEGRAM_HTTP

    def _call(self, step, method, url, **kwargs):
        try:
            response = self.client.request(method, url, **kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            detail = str(exc).replace(self.token, "<token>")
            raise TelegramError(f"{step}: {type(exc).__name__}: {detail}") from None

    def send(self, chat_id, text, reply_to=None):
        body = {"chat_id": chat_id, "text": text}
        if reply_to:
            body["reply_parameters"] = {"message_id": reply_to, "allow_sending_without_reply": True}
        self._call("sendMessage", "POST", f"{self.api}/sendMessage", json=body)

    def send_photo(self, chat_id, png, caption):
        self._call(
            "sendPhoto",
            "POST",
            f"{self.api}/sendPhoto",
            data={"chat_id": str(chat_id), "caption": caption},
            files={"photo": ("saliency.png", png, "image/png")},
        )

    def download(self, file_id):
        info = self._call("getFile", "GET", f"{self.api}/getFile", params={"file_id": file_id})
        path = info.json()["result"]["file_path"]
        return self._call("download", "GET", f"{self.files}/{path}").content


def _audio_of(message):
    """(file_id, file_size) of a voice note, an audio file or an audio document; None otherwise."""
    for key in ("voice", "audio"):
        if key in message:
            return message[key]["file_id"], message[key].get("file_size", 0)
    document = message.get("document") or {}
    if str(document.get("mime_type", "")).startswith("audio/"):
        return document["file_id"], document.get("file_size", 0)
    return None


def handle_update(bot, update):
    message = update.get("message") or {}
    chat = (message.get("chat") or {}).get("id")
    if chat is None:
        return
    words = (message.get("text") or "").split(maxsplit=1)
    wants_explanation = bool(words) and words[0].split("@", 1)[0] == "/explain"

    audio_message = (message.get("reply_to_message") or {}) if wants_explanation else message
    audio = _audio_of(audio_message)

    if audio is None:
        if wants_explanation:
            bot.send(chat, "Reply /explain to the original voice note or audio file.")
        else:
            bot.send(chat, HELP)
        return
    file_id, size = audio
    if size and size > MAX_BYTES:
        bot.send(chat, f"The file is larger than {MAX_BYTES // 2**20} MB, the Bot API download limit.")
        return
    reply_to = message.get("message_id")
    if LIMIT.limit and LIMIT.today() >= LIMIT.limit:
        bot.send(chat, LIMIT_MESSAGE, reply_to)
        return
    bot.send(chat, "Analysing your clip…", reply_to)
    try:
        wave = prepare(bot.download(file_id), LIMITS)  # src.preprocess.decode falls back to ffmpeg (ogg/opus, m4a)
    except AudioError as exc:
        bot.send(chat, str(exc), reply_to)
        return
    if not LIMIT.take():
        bot.send(chat, LIMIT_MESSAGE, reply_to)
        return
    result = score(wave)
    band = result["uncertain_band"]
    bot.send(chat, f"Verdict: {result['verdict']}\np_fake = {result['p_fake']:.5f} (uncertain between {band[0]} "
                   f"and {band[1]}; model {result['model']}, {result['duration_s']} s of speech)\n\n{NOT_PROOF}",
             reply_to)

    if wants_explanation:
        weights = saliency(ui.MODEL, wave, "cpu")
        figure = ui.saliency_figure(wave, weights)
        try:
            with io.BytesIO() as buffer:
                figure.savefig(buffer, format="png", dpi=120)
                bot.send_photo(
                    chat,
                    buffer.getvalue(),
                    "Orange highlights show where the model score was most sensitive.",
                )
        finally:
            plt.close(figure)


@app.post("/telegram/webhook",
          summary="Telegram Bot API updates (needs TELEGRAM_BOT_TOKEN and TELEGRAM_WEBHOOK_SECRET)")
async def telegram_webhook(request: Request):
    token, secret = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_WEBHOOK_SECRET")
    if not token or not secret:
        return error(503, "telegram_not_configured", "The Telegram bot is not configured on this server.")
    header = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if not hmac.compare_digest(header.encode(), secret.encode()):
        return error(403, "wrong_secret", "Wrong secret token.")
    try:
        update = await request.json()
    except ValueError:
        return error(400, "bad_request", "The body is not JSON.")
    if not isinstance(update, dict) or not _first_time(update.get("update_id")):
        return {"ok": True}
    try:
        await run_in_threadpool(handle_update, Telegram(token), update)
    except Exception as exc:  # noqa: BLE001  (answer 200 anyway, or Telegram retries the same update)
        detail = str(exc).replace(token, "<token>")
        log.warning("Telegram update %s failed: %s: %s", update.get("update_id"), type(exc).__name__, detail)
    return {"ok": True}


# The Gradio app goes last: routes added above take precedence over its catch-all mount at "/" (so /docs, /health
# and /api/... are never shadowed by it).
app = gr.mount_gradio_app(app, ui.build(), path="/")
