# API

The Gradio app (`app/app.py`) exposes its two buttons as HTTP endpoints. Start it with `python app/app.py` (or `make app`); it listens on `http://127.0.0.1:7860`. The examples below were run against this local app. A public Hugging Face Space could not be created on the free CPU tier (see [`overview.md`](overview.md), Section 3); once it exists, the same calls work with the Space id in place of the local address.

No API key is needed. `HF_TOKEN` is only read by the app itself, to download the weights from a private model repository; the public release needs none.

## Endpoints

| Endpoint | Input | Output | Typical time (2 CPU threads) |
| --- | --- | --- | --- |
| `/predict` | One audio file | `[verdict_html, p_fake, details]` | 7 to 10 s for a 5 to 10 s clip |
| `/explain` | One audio file | A matplotlib plot (waveform with saliency), as a base64 WebP image | About 2 to 3 times `/predict` (13 s for a 5.8 s clip, 22 s for a 10 s clip) |

`details` (a JSON object) is the part to use in code:

| Field | Type | Meaning |
| --- | --- | --- |
| `verdict` | string | `likely real` (`p_fake` below `uncertain_band[0]`), `uncertain`, or `likely AI-generated` (`p_fake` at or above `uncertain_band[1]`) |
| `p_fake` | float | Mean fake probability over 4 s windows every 2 s, rounded to 6 decimals |
| `is_fake` | bool | `p_fake` ≥ `threshold` |
| `threshold` | float | Decision threshold from `configs/deploy.yaml` (0.00106: 5% false alarms on development data) |
| `uncertain_band` | [float, float] | Thresholds at 10% and 1% false alarms (0.00094, 0.00346) |
| `seconds` | float | Length of the audio after preprocessing (silence trimmed) |
| `model` | string | Model release (`F-01`) |
| `processing_seconds` | float | Time spent scoring on the server |

## Python (`gradio_client`)

```python
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860/")
html, p_fake, details = client.predict(handle_file("app/examples/fake_indicf5_ta.wav"), api_name="/predict")
print(details)
```

Output of this call:

```python
{'verdict': 'likely real', 'p_fake': 6.1e-05, 'is_fake': False, 'threshold': 0.00106,
 'uncertain_band': [0.00094, 0.00346], 'seconds': 5.3, 'model': 'F-01', 'processing_seconds': 6.89}
```

This clip is an IndicF5 fake that the model misses; the six example clips and their expected outputs are listed in [`app/examples/README.md`](../app/examples/README.md).

The saliency plot:

```python
plot = client.predict(handle_file("app/examples/fake_mms_hi.wav"), api_name="/explain")
# {'type': 'matplotlib', 'plot': 'data:image/webp;base64,...', ...}
```

## curl

A file is uploaded first, then the endpoint is called with the returned server path, and the result is read from an event stream.

```bash
URL=http://127.0.0.1:7860
# 1. upload
curl -s -X POST $URL/gradio_api/upload -F "files=@app/examples/fake_mms_hi.wav"
# ["/tmp/gradio/4519e794.../fake_mms_hi.wav"]

# 2. call (use the path returned by step 1)
curl -s -X POST $URL/gradio_api/call/predict -H "Content-Type: application/json" \
  -d '{"data": [{"path": "/tmp/gradio/4519e794.../fake_mms_hi.wav", "meta": {"_type": "gradio.FileData"}}]}'
# {"event_id":"e0ca16f201c24ee099cca69c601e5571"}

# 3. result
curl -s -N $URL/gradio_api/call/predict/e0ca16f201c24ee099cca69c601e5571
```

Response of step 3:

```
event: complete
data: ["<h2 style='color:#b3261e;margin:0'>Likely AI-generated</h2><p><code>p_fake</code> = 0.99997 · decision threshold 0.00106 · uncertain between 0.00094 and 0.00346 · 5.72 s of audio scored in 7.52 s</p><p><em>A score is not proof that a recording is fake.</em></p>", 0.999967, {"verdict": "likely AI-generated", "p_fake": 0.999967, "is_fake": true, "threshold": 0.00106, "uncertain_band": [0.00094, 0.00346], "seconds": 5.72, "model": "F-01", "processing_seconds": 7.52}]
```

The full endpoint schema is at `GET $URL/gradio_api/info`.

## Limits

| Limit | Value |
| --- | --- |
| Formats | Anything `soundfile` reads (wav, flac, ogg, mp3) and m4a through ffmpeg |
| Length | At most 60 s before preprocessing; at least 1 s of speech after edge silence is trimmed |
| Channels and sample rate | Any; converted to mono 16 kHz |
| Concurrency | Requests are queued and processed one at a time (queue size 16) |
| Language | Trained and tested on English, Hindi, Tamil and Telugu; other languages are untested |

## Errors

An input that cannot be scored returns an `error` event (curl) or raises `gradio_client.exceptions.AppError` with a readable message. Example, a 0.5 s tone:

```
event: error
data: {"error": "Less than 1 s of speech is left after trimming silence.", "duration": 10, "visible": true, "title": "Error"}
```

| Message | Cause |
| --- | --- |
| `Upload or record a clip first.` | No file sent |
| `Less than 1 s of speech is left after trimming silence.` | Clip too short or silent |
| `The recording is N s long; the limit is 60 s. Please cut it.` | Clip longer than 60 s |
| `Could not read the audio file (<error type>).` | Not an audio file, or a format neither `soundfile` nor ffmpeg can decode |

## Command line without the server

The same helper runs without Gradio:

```bash
python -m src.inference app/examples/real_kathbath_te.wav app/examples/fake_mms_hi.wav
```
