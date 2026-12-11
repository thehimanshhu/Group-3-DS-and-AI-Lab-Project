"""Gradio app: is a voice recording real or AI-generated? (Milestone 6)

Run from the repository root:

    pip install -r requirements-app.txt
    python app/app.py                      # http://127.0.0.1:7860

The app reads configs/deploy.yaml (model, threshold, uncertain band), downloads the F-01 checkpoint from the
Hugging Face Hub once (about 1.3 GB, kept in the Hugging Face cache) and scores each upload with src.inference:
the same preprocessing and window averaging as every reported result. The same file runs the Hugging Face Space,
where app.py, src/, configs/ and examples/ sit at the top of the Space repository.

Environment variables (all optional):
    HF_TOKEN        only needed if the model repository is private; the public release needs none
    APP_QUANTIZE    1 = int8 dynamic quantisation of the linear layers (faster on CPU), 0 = fp32 (default)
    APP_THREADS     number of CPU threads for PyTorch (default: PyTorch's choice)
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent  # Space: next to app.py; repository: one level up
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.explain import saliency  # noqa: E402
from src.inference import AudioError, check_wave, length_limits, load_detector, load_settings, prepare  # noqa: E402

SETTINGS = load_settings(ROOT / "configs" / "deploy.yaml")
THRESHOLD = SETTINGS["threshold"]
MIN_SECONDS, MAX_SECONDS = LIMITS = length_limits(SETTINGS)  # length of the decoded clip, both ends included
EXAMPLES = HERE / "examples"
QUANTIZE = os.environ.get("APP_QUANTIZE", "0") == "1"
if os.environ.get("APP_THREADS"):
    torch.set_num_threads(int(os.environ["APP_THREADS"]))

start = time.time()
MODEL = load_detector(SETTINGS)  # fp32: also used for saliency, which needs gradients
SCORER = torch.ao.quantization.quantize_dynamic(MODEL, {torch.nn.Linear}, dtype=torch.qint8) if QUANTIZE else MODEL
print(f"Model {SETTINGS['model']['run']} ready in {time.time() - start:.0f} s (int8: {QUANTIZE})", flush=True)

COLOURS = {"likely real": "#1b7f3b", "uncertain": "#a66a00", "likely AI-generated": "#b3261e"}


def _load(audio_path):
    if not audio_path:
        raise gr.Error("Upload or record a clip first.")
    try:
        return prepare(Path(audio_path).read_bytes(), LIMITS)
    except AudioError as error:
        raise gr.Error(str(error)) from error


def check(audio_path):
    """Score one clip. Returns (verdict text, p_fake, details)."""
    wave = _load(audio_path)
    start = time.time()
    result = check_wave(SCORER, wave, SETTINGS)
    result["processing_seconds"] = round(time.time() - start, 2)
    result["p_fake"] = round(result["p_fake"], 6)
    colour = COLOURS[result["verdict"]]
    text = (f"<h2 style='color:{colour};margin:0'>{result['verdict'][0].upper() + result['verdict'][1:]}</h2>"
            f"<p><code>p_fake</code> = {result['p_fake']:.5f} · decision threshold {THRESHOLD['decision']} · "
            f"uncertain between {THRESHOLD['uncertain_low']} and {THRESHOLD['uncertain_high']} · "
            f"{result['seconds']} s of audio scored in {result['processing_seconds']} s</p>"
            "<p><em>A score is not proof that a recording is fake.</em></p>")
    return text, result["p_fake"], result


def explain(audio_path):
    """Waveform with the saliency (gradient of p_fake with respect to the input, smoothed over 20 ms)."""
    wave = _load(audio_path)
    return saliency_figure(wave, saliency(MODEL, wave, "cpu"))


def saliency_figure(wave, weights):
    """The plot of the Show saliency button (also returned by the REST route /api/explain?format=png)."""
    t = np.arange(len(wave)) / 16000
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    ax.plot(t, wave, color="#9aa4b1", lw=0.5, label="waveform (after preprocessing)")
    ax.set(xlabel="time (s)", ylabel="amplitude", xlim=(0, t[-1]))
    twin = ax.twinx()
    twin.fill_between(t, weights / (weights.max() + 1e-12), color="#d0582a", alpha=0.45, label="saliency")
    twin.set(ylim=(0, 1.05), ylabel="saliency (scaled)")
    fig.legend(loc="upper right", fontsize=8)
    ax.set_title("Where the score is most sensitive (not proof of where a fake is)")
    return fig


def about_text():
    held = SETTINGS["heldout"]
    names = {"test_itw": "In-the-Wild (English)", "test_asvspoof": "ASVspoof 2019 LA eval (English)",
             "test_unseen_gen": "Unseen generators (Hindi, Tamil, Telugu)", "test_indomain": "In-domain (IndicSynth, Kathbath)",
             "test_phone": "Phone channel"}
    rows = "\n".join(f"| {names[k]} | {v['miss_pct']:.1f}% | {v['false_alarm_pct']:.2f}% | {v['real_clips']:,} / {v['fake_clips']:,} |"
                     for k, v in held.items())
    return f"""
## What this is

A detector that says whether a speech recording is real or AI-generated, for English, Hindi, Tamil and Telugu.
The model is **XLS-R 300M** (a self-supervised speech encoder) fine-tuned with a linear classification head (release
`{SETTINGS['model']['run']}` of [`{SETTINGS['model']['hub_repo']}`](https://huggingface.co/{SETTINGS['model']['hub_repo']})).
It was trained on Kathbath real speech, IndicSynth fakes and ASVspoof 2019 LA.

Every upload is converted to mono 16 kHz, silence at the edges is trimmed, the first 30 ms are cut and the loudness is
set to -20 dBFS, exactly as for the training and test data. The clip is cut into 4 s windows every 2 s and
`p_fake` is the mean fake probability over the windows.

## Threshold

| | `p_fake` |
| --- | --- |
| Likely real | below {THRESHOLD['uncertain_low']} |
| Uncertain | {THRESHOLD['uncertain_low']} to {THRESHOLD['uncertain_high']} |
| Likely AI-generated | {THRESHOLD['uncertain_high']} or above |
| Decision threshold (API field `is_fake`) | {THRESHOLD['decision']} |

The decision threshold was chosen to flag {THRESHOLD['false_alarm_target_pct']:g}% of real clips on development
speakers of In-the-Wild, ASVspoof and our unseen-generator set; the band edges flag 10% and 1%. The scores of real
speech are very close to 0, so the thresholds are small numbers. Rates on held-out speakers at the decision threshold:

| Held-out test set | Fakes missed | Real clips flagged | Real / fake clips |
| --- | ---: | ---: | ---: |
{rows}

## Limitations

- A score is not proof that a recording is fake, and a low score is not proof that it is real.
- New voice-cloning systems are the weak point: on held-out speakers, about a third of the fakes from our unseen
  generators are missed, most of them from IndicF5.
- False alarms vary by source (from under 1% on Indian-language speech to about 12% on ASVspoof English).
- Only real vs synthetic is judged: no speaker identity, no scam detection.
- Clips must be {MIN_SECONDS:g} to {MAX_SECONDS:g} s long (measured after decoding, before silence is trimmed);
  shorter or longer clips are rejected with a message, as are clips with less than 1 s of speech after trimming.

## Licences

Model weights: CC-BY-NC-4.0 (academic, non-commercial use). Code: MIT. The example clips are listed with their
sources and licences in `examples/README.md`. Uploaded audio is processed in memory and not stored by the app.
"""


EXAMPLE_ROWS = [
    ("real_kathbath_hi.wav", "Real, Kathbath, Hindi"),
    ("real_kathbath_te.wav", "Real, Kathbath, Telugu"),
    ("fake_mms_hi.wav", "Fake, MMS-TTS, Hindi"),
    ("fake_parler_te.wav", "Fake, Indic Parler-TTS, Telugu"),
    ("fake_indicf5_hi.wav", "Fake, IndicF5 voice clone, Hindi"),
    ("fake_indicf5_ta.wav", "Fake, IndicF5 voice clone, Tamil"),
]


def build():
    with gr.Blocks(title="Indic deepfake voice detector") as demo:
        gr.Markdown("# Deepfake voice detection for Indian languages\n"
                    "Upload or record speech (English, Hindi, Tamil or Telugu; wav, mp3, m4a or ogg; "
                    f"{MIN_SECONDS:g} to {MAX_SECONDS:g} s). The model returns a verdict, `p_fake` and, on request, "
                    "a saliency plot.")
        with gr.Tab("Check a clip"):
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Recording")
            with gr.Row():
                run = gr.Button("Check", variant="primary")
                why = gr.Button("Show saliency (about 3 times slower)")
            verdict = gr.HTML()
            p_fake = gr.Number(label="p_fake", precision=6)
            details = gr.JSON(label="Details")
            plot = gr.Plot(label="Saliency")
            run.click(check, audio, [verdict, p_fake, details], api_name="predict")
            why.click(explain, audio, plot, api_name="explain")
        with gr.Tab("Examples"):
            gr.Markdown("Short clips from our own generated test set and real Kathbath recordings (sources and "
                        "licences in `examples/README.md`). Click one to score it. The IndicF5 clips show the "
                        "model's main weakness: one of them is missed.")
            ex_audio = gr.Audio(type="filepath", label="Example")
            ex_verdict = gr.HTML()
            ex_p = gr.Number(label="p_fake", precision=6)
            ex_details = gr.JSON(label="Details")
            gr.Examples([[str(EXAMPLES / f), label] for f, label in EXAMPLE_ROWS],
                        inputs=[ex_audio, gr.Textbox(visible=False, label="True label")],
                        outputs=[ex_verdict, ex_p, ex_details], fn=lambda a, _: check(a), run_on_click=True,
                        cache_examples=False, example_labels=[label for _, label in EXAMPLE_ROWS])
        with gr.Tab("About"):
            gr.Markdown(about_text())
    return demo


if __name__ == "__main__":
    build().queue(max_size=16).launch(server_port=int(os.environ.get("PORT", 7860)))
