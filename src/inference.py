"""Score one recording with a released model, as the app does (Milestone 6).

    settings = load_settings("configs/deploy.yaml")
    model = load_detector(settings)                      # downloads the checkpoint once (Hugging Face cache)
    result = check_bytes(model, open("clip.wav", "rb").read(), settings)
    # {"verdict": "likely AI-generated", "p_fake": 0.98, "is_fake": True, "threshold": ..., "seconds": 4.2, ...}

The recording goes through the same preprocessing as the training and test data (src.preprocess: mono, 16 kHz,
edge-silence trim, 30 ms start cut, -20 dBFS) and is scored like the test sets (src.evaluate: mean fake
probability over 4 s windows every 2 s). From the shell:

    python -m src.inference <audio file> [<more files>]
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

from src.evaluate import _score_clip
from src.preprocess import MIN_SECONDS, TARGET_SR, decode, preprocess

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS = REPO / "configs" / "deploy.yaml"
VERDICTS = ("likely real", "uncertain", "likely AI-generated")


class AudioError(ValueError):
    """The recording cannot be scored; the message is shown to the user.

    code: clip_too_short, clip_too_long (the decoded clip is outside the length limits), unreadable or no_speech.
    duration_s: length of the decoded clip, when it could be decoded.
    """

    def __init__(self, message, code="unreadable", duration_s=None):
        super().__init__(message)
        self.code, self.duration_s = code, duration_s


def length_limits(settings=None):
    """(min_seconds, max_seconds) of a clip.

    The environment variables MIN_CLIP_SECONDS and MAX_CLIP_SECONDS override the defaults in configs/deploy.yaml,
    so a deployment can change them without a rebuild. The minimum can't go below the 1 s that preprocessing keeps.
    """
    limits = (settings or load_settings()).get("limits", {})
    low = float(os.environ.get("MIN_CLIP_SECONDS") or limits.get("min_seconds", 2.0))
    high = float(os.environ.get("MAX_CLIP_SECONDS") or limits.get("max_seconds", 60.0))
    if low < MIN_SECONDS or high <= low:
        raise ValueError(f"Invalid clip length limits {low:g} to {high:g} s: the minimum must be at least "
                         f"{MIN_SECONDS:g} s and below the maximum.")
    return low, high


def load_settings(path=DEFAULT_SETTINGS):
    return yaml.safe_load(Path(path).read_text())


def load_detector(settings, device="cpu", quantize=False, token=None):
    """The released model named in the settings, in eval mode. quantize: int8 dynamic quantisation of nn.Linear."""
    from huggingface_hub import hf_hub_download

    from src.model import load_model

    repo, token = settings["model"]["hub_repo"], token or os.environ.get("HF_TOKEN") or None
    revision = os.environ.get("MODEL_REVISION") or None  # a commit of the model repository; default: main
    checkpoint = hf_hub_download(repo, settings["model"]["checkpoint"], revision=revision, token=token)
    cfg = yaml.safe_load(Path(hf_hub_download(repo, settings["model"]["config"], revision=revision,
                                              token=token)).read_text())
    model = load_model(checkpoint, cfg, device)
    if quantize:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return model


def prepare(data, limits=None):
    """Raw file bytes -> preprocessed float32 audio at 16 kHz. Raises AudioError with a readable message.

    limits: (min_seconds, max_seconds) of the decoded clip, both included; default from configs/deploy.yaml.
    """
    min_seconds, max_seconds = limits or length_limits()
    try:
        audio, sr = decode(data)
    except Exception as error:  # noqa: BLE001  (any decoder failure is a bad upload)
        raise AudioError(f"Could not read the audio file ({type(error).__name__}).") from error
    seconds = len(audio) / sr if sr else 0.0
    if not min_seconds <= seconds <= max_seconds:
        code = "clip_too_short" if seconds < min_seconds else "clip_too_long"
        raise AudioError(f"This clip is {seconds:.1f} s long. Please upload a clip between {min_seconds:g} and "
                         f"{max_seconds:g} seconds.", code, round(seconds, 2))
    wave = preprocess(data)
    if wave is None:
        raise AudioError(f"Less than {MIN_SECONDS:.0f} s of speech is left after trimming silence.", "no_speech",
                         round(seconds, 2))
    return wave


def verdict(p_fake, threshold):
    """Three bands: below uncertain_low -> likely real, at or above uncertain_high -> likely AI-generated."""
    if p_fake < threshold["uncertain_low"]:
        return VERDICTS[0]
    if p_fake >= threshold["uncertain_high"]:
        return VERDICTS[2]
    return VERDICTS[1]


def score(model, wave, settings=None, device="cpu"):
    """Mean fake probability over 4 s windows every 2 s (the scoring used for every reported result)."""
    crop = (settings or {}).get("scoring", {}).get("window_seconds", 4.0)
    return _score_clip(model, wave, TARGET_SR, device, crop_seconds=crop)[0]


def check_wave(model, wave, settings, device="cpu"):
    p_fake = score(model, wave, settings, device)
    threshold = settings["threshold"]
    return {"verdict": verdict(p_fake, threshold), "p_fake": p_fake, "is_fake": p_fake >= threshold["decision"],
            "threshold": threshold["decision"], "uncertain_band": [threshold["uncertain_low"], threshold["uncertain_high"]],
            "seconds": round(len(wave) / TARGET_SR, 2), "model": settings["model"]["run"]}


def check_bytes(model, data, settings, device="cpu"):
    """Raw file bytes -> result dict (verdict, p_fake, threshold, ...)."""
    return check_wave(model, prepare(data, length_limits(settings)), settings, device)


def wav_bytes(wave, sample_rate=TARGET_SR):
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(wave, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


if __name__ == "__main__":
    settings = load_settings()
    detector = load_detector(settings)
    for path in sys.argv[1:]:
        result = check_bytes(detector, Path(path).read_bytes(), settings)
        print(f"{path}: {result['verdict']}, p_fake {result['p_fake']:.5f} (threshold {result['threshold']})")
