# Bonus: Scam Call Review

A Streamlit app for reviewing two-person phone calls in one language: English, Hindi, Tamil, or Telugu. The app detects the language automatically. Mixed-language calls are outside the supported scope. The app shows a speaker-labelled transcript, a scam-risk rating with timestamped evidence, and on-demand AI voice detection.

Live app: <https://scam-call-review.onrender.com/> (password-gated; on the free Render plan the first load after idle can take about a minute to wake). The live app gains multilingual support when this version is deployed.

## Demo video

A 90-second screencast of a call review, showing the transcript, scam-risk evidence, and the earlier per-turn voice checks.

[Watch the demo (MP4, 90 s)](../assets/screencasts/scam_detection.mp4)

## Setup

Install Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and [FFmpeg](https://ffmpeg.org/) with both `ffmpeg` and `ffprobe` on your `PATH`. From the group repository root:

```bash
cd bonus
uv sync --locked
cp .env.example .env
```

Set `SARVAM_API_KEY` in `.env`. The bonus app uses the prototype's [hosted voice detector](https://deepfake-voice-detector-4zox364fxa-el.a.run.app/api/docs) by default. Set `VOICE_DETECTOR_PREDICT_URL` to override it with the full `/api/predict` URL.

## Review a call

From `bonus/`, run:

```bash
uv run --locked --env-file .env streamlit run src/scam_call_analysis/app.py
```

1. Upload a WAV or MP3 recording of up to five minutes; the file box sits in the left half of the page with the player below it once a file is selected. Select **Analyze Call** — it is disabled while analysis runs, with an “Analyzing call…” spinner below it. Review the scam-risk rating, evidence, and transcript, and select an evidence timestamp to jump to that part of the recording. When analysis finishes, **Analyze Call** is replaced by **Start Over**, which clears the results while keeping the selected recording.
2. Select **Check voices** in the **AI Detection** column to send one combined clip per speaker to the hosted detector. The app joins each speaker's non-overlapping turns. If they total 30 seconds or more, the app sends the first 25 seconds; shorter clips go through unchanged. The default detector accepts clips from 2 to 60 seconds and up to 20 MB. Verdicts appear as **Likely Real**, **Uncertain**, or **Likely AI-Generated**; the last is highlighted with the red styling used for suspicious evidence. Voice verdicts do not change the scam-risk rating.

Use synthetic or consented recordings. The app sends audio to Sarvam AI's Saaras V4 Batch API and sends the speaker-labelled transcript to Sarvam-105B. It keeps evidence only when the quote, speaker, and timestamps match the transcript. **Check voices** sends one combined clip per speaker to the voice detector. The app caches transcription and scam-analysis responses locally under `.cache/`.

## Use the CLI or run tests

```bash
uv run --locked --env-file .env python scripts/transcribe.py path/to/call.wav --output transcript.json
uv run --locked --env-file .env python scripts/analyze.py transcript.json --output analysis.json
uv run --locked pytest -q
```

`scripts/analyze.py` also accepts WAV or MP3 directly. It can read existing English transcripts; new analysis JSON omits the old `rules` block. The transcript's `language` field describes the predominant language and can be `null` if Sarvam could not detect it.

To check Sarvam access, run `uv run --locked --env-file .env python scripts/check_apis.py`. This sends the bundled example transcript to Sarvam-105B. Pass a synthetic or consented two-person WAV or MP3 as an argument to check both transcription and scam analysis. These checks send live, billable requests. The tests use mocked providers and do not need credentials.

## Deploy on Render

Live deployment: <https://scam-call-review.onrender.com/>.

The repository root `render.yaml` defines one free Python web service (`rootDir: bonus`). In the Render dashboard, create a **Blueprint** instance from this repository on the branch that contains `render.yaml`, and set the prompted environment variables: `SARVAM_API_KEY` and `APP_PASSWORD`. Never commit these values.

Render builds with `uv sync --locked --no-dev` and runs Streamlit on `$PORT` at `0.0.0.0`. `ffmpeg` and `ffprobe` are included in Render's native Python runtime. When `APP_PASSWORD` is set, visitors must enter it before they can upload a call; when it is unset (local development), there is no gate.

On the free plan the service spins down after 15 minutes without traffic and takes about a minute to wake. The local `.cache/` directory is ephemeral, so cached results are lost on redeploy or spin-down.
