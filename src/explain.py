import numpy as np
import torch
from torch.nn.functional import pad

from src.evaluate import _window_starts


def saliency(
    model,
    audio: np.ndarray,
    device,
    sample_rate: int = 16_000,
    crop_seconds: float = 4.0,
) -> np.ndarray:
    """Return the smoothed gradient magnitude of the mean fake probability."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Expected a nonempty mono waveform.")

    window_size = round(crop_seconds * sample_rate)
    starts = _window_starts(audio.size, window_size, 2 * sample_rate)
    gradient = np.zeros_like(audio)
    model.eval()

    # Process one window at a time to limit memory use during backpropagation.
    with torch.enable_grad():
        for start in starts:
            stop = min(start + window_size, audio.size)
            samples = torch.from_numpy(audio[start:stop]).to(device).requires_grad_()
            normalized = (samples - samples.mean()) / (
                samples.std(unbiased=False) + 1e-7
            )

            wave = pad(normalized, (0, window_size - samples.numel()))
            mask = torch.arange(window_size, device=device) < samples.numel()
            logits = model(wave.unsqueeze(0), mask.long().unsqueeze(0))
            fake_probability = logits.softmax(dim=1)[0, 1]

            (window_gradient,) = torch.autograd.grad(fake_probability, samples)
            gradient[start:stop] += window_gradient.detach().cpu().numpy()

    magnitude = np.abs(gradient / len(starts))
    smooth_samples = max(1, min(audio.size, round(0.02 * sample_rate)))
    kernel = np.ones(smooth_samples, dtype=np.float32) / smooth_samples
    return np.convolve(magnitude, kernel, mode="same")


def summarise(weights: np.ndarray, sample_rate: int = 16_000, frame_seconds: float = 0.05, peaks: int = 3) -> dict:
    """A compact view of a saliency curve (from saliency()) for an API response.

    values: the curve averaged over frames of frame_seconds and scaled to 0..1; top_peaks_s: centres (s) of the
    `peaks` highest local maxima of those frames, highest first; share_per_second: share of the total saliency in each second.
    """
    from scipy.signal import find_peaks

    weights = np.asarray(weights, dtype=np.float64)
    frame = max(1, round(frame_seconds * sample_rate))
    n = -(-weights.size // frame)
    padded = np.pad(weights, (0, n * frame - weights.size))
    frames = padded.reshape(n, frame).sum(axis=1) / np.minimum(frame, weights.size - np.arange(n) * frame)
    values = frames / (frames.max() + 1e-12)
    found, _ = find_peaks(np.pad(values, 1))  # padding lets a maximum at either end count as a peak
    top = sorted(found - 1, key=lambda i: -values[i])[:peaks]
    second = sample_rate
    per_second = np.add.reduceat(weights, np.arange(0, weights.size, second))
    return {"frame_seconds": frame_seconds,
            "values": [round(float(v), 4) for v in values],
            "top_peaks_s": [round((i + 0.5) * frame_seconds, 3) for i in top],
            "share_per_second": [round(float(v), 4) for v in per_second / (per_second.sum() + 1e-12)]}
