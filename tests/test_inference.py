"""Checks of the app's preprocessing and scoring helper (src/inference.py) with the tiny model; no download.

    python -m unittest tests.test_inference -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import _score_clip  # noqa: E402
from src.inference import AudioError, check_bytes, load_settings, prepare, verdict, wav_bytes  # noqa: E402
from src.model import build_model  # noqa: E402
from src.preprocess import preprocess  # noqa: E402

TINY = {"name": "tiny", "freeze_feature_encoder": True, "freeze_transformer_layers": 0, "pooling": "mean",
        "dropout": 0.1}
SETTINGS = {"model": {"run": "tiny"}, "scoring": {"window_seconds": 4.0},
            "threshold": {"decision": 0.5, "uncertain_low": 0.3, "uncertain_high": 0.7},
            "limits": {"min_seconds": 4.0, "max_seconds": 30.0}}


def tone(seconds, sample_rate=22050, silence=0.5):
    """A 440 Hz tone with silence at both ends, at a rate the preprocessing has to convert."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    pad = np.zeros(int(silence * sample_rate), dtype=np.float32)
    return np.concatenate([pad, 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32), pad]), sample_rate


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = build_model(TINY).eval()

    def test_prepare_matches_the_data_preprocessing(self):
        data = wav_bytes(*tone(5.0))
        wave = prepare(data)
        np.testing.assert_array_equal(wave, preprocess(data))
        self.assertAlmostEqual(len(wave) / 16000, 5.0, delta=0.1)  # edge silence trimmed, 30 ms cut
        self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(wave ** 2))), -20, delta=0.1)

    def test_scores_like_the_evaluation_code(self):
        data = wav_bytes(*tone(9.0))
        result = check_bytes(self.model, data, SETTINGS)
        expected = _score_clip(self.model, prepare(data), 16000, "cpu")[0]
        self.assertAlmostEqual(result["p_fake"], expected, places=6)
        self.assertEqual(result["is_fake"], expected >= 0.5)
        self.assertEqual(result["verdict"], verdict(expected, SETTINGS["threshold"]))

    def test_verdict_bands(self):
        threshold = SETTINGS["threshold"]
        self.assertEqual(verdict(0.1, threshold), "likely real")
        self.assertEqual(verdict(0.3, threshold), "uncertain")
        self.assertEqual(verdict(0.69, threshold), "uncertain")
        self.assertEqual(verdict(0.7, threshold), "likely AI-generated")

    def test_rejects_short_long_and_unreadable_files(self):
        cases = [(tone(2.0, silence=0.15), "clip_too_short",
                  "This clip is 2.3 s long. Please upload a clip between 4 and 30 seconds."),
                 (tone(3.99, silence=0), "clip_too_short", "between 4 and 30 seconds"),
                 (tone(30.05, sample_rate=8000, silence=0), "clip_too_long", "This clip is 30.1 s long"),
                 (tone(61.0, sample_rate=8000, silence=0), "clip_too_long", "between 4 and 30 seconds"),
                 (tone(0.5, silence=2.0), "no_speech", "Less than 1 s")]
        for audio, code, message in cases:
            with self.assertRaisesRegex(AudioError, message) as raised:
                prepare(wav_bytes(*audio))
            self.assertEqual(raised.exception.code, code)
        self.assertAlmostEqual(raised.exception.duration_s, 4.5)
        with self.assertRaisesRegex(AudioError, "Could not read") as raised:
            prepare(b"not audio at all")
        self.assertEqual(raised.exception.code, "unreadable")

    def test_accepts_the_length_limits(self):
        self.assertIsNotNone(prepare(wav_bytes(*tone(4.0, silence=0))))
        self.assertIsNotNone(prepare(wav_bytes(*tone(30.0, sample_rate=8000, silence=0))))

    def test_deploy_settings_are_consistent(self):
        settings = load_settings()
        t = settings["threshold"]
        self.assertLessEqual(t["uncertain_low"], t["decision"])
        self.assertLessEqual(t["decision"], t["uncertain_high"])
        self.assertEqual(settings["model"]["run"], "F-01")
        self.assertEqual((settings["limits"]["min_seconds"], settings["limits"]["max_seconds"]), (4.0, 30.0))


if __name__ == "__main__":
    unittest.main()
