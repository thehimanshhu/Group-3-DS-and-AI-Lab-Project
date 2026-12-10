# API

The detector runs as one web service (`app/server.py`) on Google Cloud Run. The same service serves the Gradio app, a REST API and a Telegram webhook, and all three share one copy of the F-01 model.

Base URL: <https://deepfake-voice-detector-360982786159.asia-south1.run.app>

No API key is needed. The examples below were run against this URL. The same service runs locally with `uvicorn app.server:app --port 8080` (base URL `http://127.0.0.1:8080`), and `python app/app.py` still starts the Gradio app alone on port 7860 with the Gradio endpoints below.

## Endpoints

| Method and path | Input | Output |
| --- | --- | --- |
| `GET /health` | None | Service status, model, requests counted today and the daily limit |
| `POST /api/predict` | Multipart form field `file`: one audio file | JSON verdict (below) |
| `POST /api/explain` | Same upload; query `format=png` for an image | JSON verdict with a saliency summary, or the waveform and saliency figure as PNG |
| `POST /gradio_api/call/predict` | Gradio call (see `gradio_client` and curl below) | `[verdict_html, p_fake, details]` |
| `POST /gradio_api/call/explain` | Gradio call | A matplotlib plot (waveform with saliency), as a base64 WebP image |
| `POST /telegram/webhook` | Telegram Bot API updates | Replies are sent to the Telegram chat of [@DSAIGroup3VoiceBot](https://t.me/DSAIGroup3VoiceBot); 503 on a server without a bot token |
| `GET /api/docs` | None | Interactive OpenAPI page for the REST routes, with the response models and examples (`/docs` and `/redoc` redirect here) |
| `GET /` | None | The Gradio web app |

Use `/health` for health checks. Cloud Run's front end answers `/healthz` itself with a 404, so that path does not reach the service; `app/server.py` keeps `/healthz` only for local runs.

## Health

```bash
URL=https://deepfake-voice-detector-360982786159.asia-south1.run.app
curl -s $URL/health
```

```json
{"status": "ok", "model": "F-01", "requests_today": 4, "daily_limit": 300}
```

## REST: `POST /api/predict`

```bash
curl -s -F file=@app/examples/real_kathbath_te.wav $URL/api/predict
curl -s -F file=@app/examples/fake_mms_hi.wav $URL/api/predict
```

Responses (HTTP 200):

```json
{"verdict": "likely real", "p_fake": 0.000053, "threshold": 0.00106, "uncertain_band": [0.00094, 0.00346], "duration_s": 6.88, "model": "F-01", "processing_seconds": 6.98}
{"verdict": "likely AI-generated", "p_fake": 0.999967, "threshold": 0.00106, "uncertain_band": [0.00094, 0.00346], "duration_s": 5.72, "model": "F-01", "processing_seconds": 5.15}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `verdict` | string | `likely real` (`p_fake` below `uncertain_band[0]`), `uncertain`, or `likely AI-generated` (`p_fake` at or above `uncertain_band[1]`) |
| `p_fake` | float | Mean fake probability over 4 s windows every 2 s, rounded to 6 decimals |
| `threshold` | float | Decision threshold from `configs/deploy.yaml` (0.00106: 5% false alarms on development data) |
| `uncertain_band` | [float, float] | Thresholds at 10% and 1% false alarms (0.00094, 0.00346) |
| `duration_s` | float | Length of the audio that was scored, after edge silence is trimmed |
| `model` | string | Model release (`F-01`) |
| `processing_seconds` | float | Time spent scoring on the server |

The same call from Python with `httpx` (`requests` works the same way):

```python
import httpx

URL = "https://deepfake-voice-detector-360982786159.asia-south1.run.app"
with open("app/examples/fake_indicf5_ta.wav", "rb") as f:
    response = httpx.post(f"{URL}/api/predict", files={"file": ("fake_indicf5_ta.wav", f, "audio/wav")}, timeout=120)
print(response.status_code, response.json())
```

Output of this call:

```python
200 {'verdict': 'likely real', 'p_fake': 6.1e-05, 'threshold': 0.00106, 'uncertain_band': [0.00094, 0.00346],
     'duration_s': 5.3, 'model': 'F-01', 'processing_seconds': 5.21}
```

This clip is an IndicF5 fake that the model misses; the six example clips and their expected outputs are listed in [`app/examples/README.md`](../app/examples/README.md).

### Errors

Every error is JSON with an `error` code and a readable `message`.

| HTTP status | `error` | Cause |
| --- | --- | --- |
| 400 | `empty_file` | The uploaded file is empty |
| 413 | `file_too_large` | The file is larger than 20 MB |
| 415 | `unsupported_type` | The file name does not end in `.wav`, `.mp3`, `.m4a`, `.ogg`, `.oga` or `.opus` |
| 422 | `clip_too_short`, `clip_too_long` | The decoded clip is shorter or longer than the limits (2 and 60 s by default); the response adds `duration_s`, `min_seconds` and `max_seconds` |
| 422 | `unreadable` | Neither `soundfile` nor ffmpeg can decode the file |
| 422 | `no_speech` | Less than 1 s of speech is left after edge silence is trimmed |
| 422 | (FastAPI validation) | No `file` field in the form |
| 429 | `daily_limit_reached` | The container has scored `DAILY_REQUEST_LIMIT` clips today (UTC); the response adds `limit` |

A 2.3 s clip and a 35 s clip, as returned by the service:

```json
{"error": "clip_too_short", "message": "This clip is 1.4 s long. Please upload a clip between 2 and 60 seconds.", "duration_s": 1.4, "min_seconds": 2.0, "max_seconds": 60.0}
{"error": "clip_too_long", "message": "This clip is 65.0 s long. Please upload a clip between 2 and 60 seconds.", "duration_s": 65.0, "min_seconds": 2.0, "max_seconds": 60.0}
```

The daily limit, as returned once it is used up:

```json
{"error": "daily_limit_reached", "message": "Daily limit reached, please try again tomorrow.", "limit": 300}
```

## REST: `POST /api/explain`

The verdict plus a saliency map: the gradient of `p_fake` with respect to the input samples, smoothed over 20 ms, which shows where in the clip the score is most sensitive. It is not proof of where a fake is. It uses the same upload field, formats, length limits, errors and daily count as `/api/predict` (one call counts once), and the same computation as the web app's saliency button.

It is slower than `/api/predict` because the gradients are computed on the CPU: on the public service (2 vCPU) the 5.7 s example took 13.5 s, a 10 s clip 24.0 s and a 30 s clip 79.1 s, against 5.3 s, 11.0 s and 36.2 s for `/api/predict`.

```bash
curl -s -F file=@app/examples/fake_mms_hi.wav $URL/api/explain
```

Response (HTTP 200, `values` shortened here; the full list has one value per 50 ms):

```json
{"verdict": "likely AI-generated", "p_fake": 0.999967, "threshold": 0.00106, "duration_s": 5.72, "model": "F-01",
 "processing_seconds": 13.33,
 "saliency": {"frame_seconds": 0.05,
              "values": [0.0065, 0.0222, 0.0196, 0.0024, 0.0084, 0.0517, ..., 0.01, 0.0106, 0.0075],
              "top_peaks_s": [1.975,  2.075,  3.975],
              "share_per_second": [0.1164,  0.3042,  0.2781,  0.2186,  0.0575,  0.0253]}}
```

| Field | Meaning |
| --- | --- |
| `verdict`, `p_fake`, `threshold`, `duration_s`, `model` | As for `/api/predict` |
| `processing_seconds` | Time spent on the verdict and the saliency on the server |
| `saliency.frame_seconds` | 0.05: one value per 50 ms |
| `saliency.values` | The saliency averaged over each 50 ms frame and scaled so that the largest is 1 |
| `saliency.top_peaks_s` | Times (s, frame centres) of the 3 highest peaks, highest first |
| `saliency.share_per_second` | Share of the total saliency in each second of the clip (sums to 1) |

The figure of the web app instead of JSON:

```bash
curl -s -F file=@app/examples/fake_mms_hi.wav "$URL/api/explain?format=png" -o saliency.png
```

The response has `Content-Type: image/png` (100 kB, 1200 by 384 pixels, for this clip; 8.3 s).

## Gradio endpoints

### Python (`gradio_client`)

```python
from gradio_client import Client, handle_file

client = Client("https://deepfake-voice-detector-360982786159.asia-south1.run.app/")
html, p_fake, details = client.predict(handle_file("app/examples/fake_mms_hi.wav"), api_name="/predict")
print(details)
```

Output of this call:

```python
{'verdict': 'likely AI-generated', 'p_fake': 0.999967, 'is_fake': True, 'threshold': 0.00106,
 'uncertain_band': [0.00094, 0.00346], 'seconds': 5.72, 'model': 'F-01', 'processing_seconds': 5.33}
```

`details` has the fields of the REST response, with `seconds` for `duration_s` and an extra `is_fake` (`p_fake` at or above `threshold`). The saliency plot:

```python
plot = client.predict(handle_file("app/examples/fake_mms_hi.wav"), api_name="/explain")
# {'type': 'matplotlib', 'plot': 'data:image/webp;base64,...', ...}
```

A clip outside the limits raises `gradio_client.exceptions.AppError` with the message `This clip is 1.4 s long. Please upload a clip between 2 and 60 seconds.`; the web app shows the same message.

### curl

A file is uploaded first, then the endpoint is called with the returned server path, and the result is read from an event stream.

```bash
# 1. upload
curl -s -X POST $URL/gradio_api/upload -F "files=@app/examples/fake_mms_hi.wav"
# ["/tmp/gradio/d011d9ab.../fake_mms_hi.wav"]

# 2. call (use the path returned by step 1)
curl -s -X POST $URL/gradio_api/call/predict -H "Content-Type: application/json" \
  -d '{"data": [{"path": "/tmp/gradio/d011d9ab.../fake_mms_hi.wav", "meta": {"_type": "gradio.FileData"}}]}'
# {"event_id":"12e757582a2840b5850e075c4f0ad1d6"}

# 3. result
curl -s -N $URL/gradio_api/call/predict/12e757582a2840b5850e075c4f0ad1d6
```

Response of step 3:

```
event: complete
data: ["<h2 style='color:#b3261e;margin:0'>Likely AI-generated</h2><p><code>p_fake</code> = 0.99997 \u00b7 decision threshold 0.00106 \u00b7 uncertain between 0.00094 and 0.00346 \u00b7 5.72 s of audio scored in 4.73 s</p><p><em>A score is not proof that a recording is fake.</em></p>", 0.999967, {"verdict": "likely AI-generated", "p_fake": 0.999967, "is_fake": true, "threshold": 0.00106, "uncertain_band": [0.00094, 0.00346], "seconds": 5.72, "model": "F-01", "processing_seconds": 4.73}]
```

An input that cannot be scored ends with `event: error` and the message. The full endpoint schema is at `GET $URL/gradio_api/info`.

## Telegram webhook: `POST /telegram/webhook`

The public service runs the bot [@DSAIGroup3VoiceBot](https://t.me/DSAIGroup3VoiceBot). On a server without the two environment variables below, the route answers 503 `telegram_not_configured`; a request without the right `X-Telegram-Bot-Api-Secret-Token` header gets 403 `wrong_secret`.

A voice note, an audio file or an audio document gets a reply "Analysing your clip…", then the verdict, `p_fake`, the uncertain band and the note "A score is not proof that a recording is fake." A clip outside the length limits gets the same length message as the web app, and a text message gets a short help text. Updates are handled once each (by `update_id`), and the route always answers 200 to Telegram so that it does not resend an update.

To set it up on a new deployment, or after replacing the bot token:

1. Create a bot with @BotFather in Telegram (`/newbot`) and copy its token.
2. Choose a secret of 1 to 256 characters (letters, digits, `_` and `-`), for example with `openssl rand -hex 32`.
3. Set both on the service. Directly as environment variables:

   ```bash
   gcloud run services update deepfake-voice-detector --region asia-south1 \
     --update-env-vars TELEGRAM_BOT_TOKEN=<token>,TELEGRAM_WEBHOOK_SECRET=<secret>
   ```

   or, to keep the token out of the service configuration, from Secret Manager (the service account needs the Secret Manager Secret Accessor role):

   ```bash
   printf '%s' '<token>' | gcloud secrets create telegram-bot-token --data-file=-
   printf '%s' '<secret>' | gcloud secrets create telegram-webhook-secret --data-file=-
   gcloud run services update deepfake-voice-detector --region asia-south1 \
     --update-secrets TELEGRAM_BOT_TOKEN=telegram-bot-token:latest,TELEGRAM_WEBHOOK_SECRET=telegram-webhook-secret:latest
   ```

4. Point Telegram at the webhook, with the same secret:

   ```bash
   curl -s "https://api.telegram.org/bot<token>/setWebhook" \
     -d url=https://deepfake-voice-detector-360982786159.asia-south1.run.app/telegram/webhook \
     -d secret_token=<secret> -d 'allowed_updates=["message"]'
   curl -s "https://api.telegram.org/bot<token>/getWebhookInfo"
   ```

The server never logs the token.

## Limits

| Limit | Value |
| --- | --- |
| Formats | wav, mp3, m4a, ogg (also Telegram voice notes, ogg/opus); anything `soundfile` reads, and the rest through ffmpeg |
| Length | 2 to 60 s of decoded audio by default, both ends included, on every route. Set `MIN_CLIP_SECONDS` and `MAX_CLIP_SECONDS` on the service to change it without a rebuild (the defaults are `limits` in `configs/deploy.yaml`; the minimum can't go below 1 s); at least 1 s of speech after edge silence is trimmed |
| File size | 20 MB (also the Bot API download limit) |
| Channels and sample rate | Any; converted to mono 16 kHz |
| Daily limit | `DAILY_REQUEST_LIMIT` scored clips per container per UTC day (300 on the service), shared by `/api/predict`, the Gradio app and Telegram. Clips rejected for their type or length are not counted; `/health` is not counted |
| Concurrency | Up to 4 requests per container, at most 2 containers; Gradio calls are queued one at a time per container |
| Request timeout | 300 s |
| Language | Trained and tested on English, Hindi, Tamil and Telugu; other languages are untested |

## Command line without the server

The same helper runs without any server:

```bash
python -m src.inference app/examples/real_kathbath_te.wav app/examples/fake_mms_hi.wav
```
