# Bonus: Scam Call Review

A Streamlit app for reviewing two-person English phone calls. It shows a speaker-labelled transcript, a scam-risk rating with timestamped evidence, and on-demand AI voice detection.

**Live app:** <https://scam-call-review.onrender.com/> (password-gated; on the free Render plan the first load after idle can take about a minute to wake).

## Demo video

A 90-second screencast of a call review: transcript, scam-risk evidence, and per-turn AI voice checks.

[Watch the demo (MP4, 90 s)](../assets/screencasts/scam_detection.mp4)

## Setup

Install Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and [FFmpeg](https://ffmpeg.org/) with both `ffmpeg` and `ffprobe` on your `PATH`. From the group repository root:

```bash
cd bonus
uv sync --locked
cp .env.example .env
```

Set `ASSEMBLYAI_API_KEY` and `OPENCODE_API_KEY` in `.env`. The bonus app uses the prototype's [hosted voice detector](https://deepfake-voice-detector-4zox364fxa-el.a.run.app/api/docs) by default. Set `VOICE_DETECTOR_PREDICT_URL` to override it with the full `/api/predict` URL.

## Review a call

From `bonus/`, run:

```bash
uv run --locked --env-file .env streamlit run src/scam_call_analysis/app.py
```

1. Upload a WAV or MP3 recording of up to five minutes and select **Analyze Call**. Review the scam-risk rating, evidence, and transcript. Select an evidence timestamp to jump to that part of the recording.
2. Select **Check voices** in the **AI detection** column to send eligible clips to the hosted detector. The app skips turns under four seconds or flagged as overlapping, and splits turns longer than 30 seconds. Each verdict applies to its clip and does not change the scam-risk rating.

Use synthetic or consented recordings. Analysis sends audio to AssemblyAI and transcript text to OpenCode Go. **Check voices** sends selected audio clips to the voice detector. The app caches transcription and scam-analysis responses locally under `.cache/`.

## Use the CLI or run tests

```bash
uv run --locked --env-file .env python scripts/transcribe.py path/to/call.wav --output transcript.json
uv run --locked --env-file .env python scripts/analyze.py transcript.json --output analysis.json
uv run --locked pytest -q
```

`scripts/analyze.py` also accepts WAV or MP3 directly. To check the AssemblyAI and OpenCode Go credentials, run `uv run --locked --env-file .env python scripts/check_apis.py`. This sends live requests. The tests use mocked providers and do not need credentials.

## Deploy on Render

Live deployment: <https://scam-call-review.onrender.com/>.

The repository root `render.yaml` defines one free Python web service (`rootDir: bonus`). In the Render dashboard, create a **Blueprint** instance from this repository on the branch that contains `render.yaml`, and set the prompted environment variables: `ASSEMBLYAI_API_KEY`, `OPENCODE_API_KEY`, and `APP_PASSWORD`. Never commit these values.

Render builds with `uv sync --locked --no-dev` and runs Streamlit on `$PORT` at `0.0.0.0`. `ffmpeg` and `ffprobe` are included in Render's native Python runtime. When `APP_PASSWORD` is set, visitors must enter it before they can upload a call; when it is unset (local development), there is no gate.

On the free plan the service spins down after 15 minutes without traffic and takes about a minute to wake. The local `.cache/` directory is ephemeral, so cached results are lost on redeploy or spin-down.
