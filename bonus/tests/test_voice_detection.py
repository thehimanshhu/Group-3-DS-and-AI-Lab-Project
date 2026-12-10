from io import BytesIO
from pathlib import Path
import subprocess
import wave

import pytest

from scam_call_analysis.schemas import Transcript
from scam_call_analysis.voice_detection import (
    VoiceClip,
    extract_voice_clip,
    plan_voice_clips,
)


def test_clip_plan_respects_length_and_overlap() -> None:
    transcript = Transcript(
        call_id="voice-test",
        provider="assemblyai",
        model="test",
        duration_ms=80_000,
        turns=[
            {"speaker": "A", "start_ms": 0, "end_ms": 3_999, "text": "Short"},
            {"speaker": "B", "start_ms": 4_000, "end_ms": 8_000, "text": "Minimum"},
            {
                "speaker": "A",
                "start_ms": 7_500,
                "end_ms": 12_000,
                "text": "Overlapping",
                "overlap": True,
            },
            {"speaker": "B", "start_ms": 12_500, "end_ms": 42_500, "text": "Maximum"},
            {"speaker": "A", "start_ms": 43_000, "end_ms": 73_001, "text": "Split"},
        ],
    )

    assert plan_voice_clips(transcript) == [
        VoiceClip("A", 0, 3_999, "under 4 seconds"),
        VoiceClip("B", 4_000, 8_000),
        VoiceClip("A", 7_500, 12_000, "overlapping speech"),
        VoiceClip("B", 12_500, 42_500),
        VoiceClip("A", 43_000, 58_000),
        VoiceClip("A", 58_000, 73_001),
    ]


@pytest.mark.parametrize("extension", ["wav", "mp3"])
def test_extract_clip_uses_exact_time_range(tmp_path: Path, extension: str) -> None:
    source = tmp_path / "source.wav"
    sample_rate = 44_100
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        # Put a tone only in seconds 2–4 so a seek to 1.233 s starts in silence.
        tone = (b"\xe0\x2e" * 50 + b"\x20\xd1" * 50) * 882
        wav.writeframes(
            b"\0\0" * (2 * sample_rate) + tone + b"\0\0" * (2 * sample_rate)
        )
    if extension == "mp3":
        encoded = source.with_suffix(".mp3")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(source), str(encoded)], check=True
        )
        source = encoded

    clip = VoiceClip("A", 1_233, 5_456)
    with wave.open(BytesIO(extract_voice_clip(source, clip)), "rb") as wav:
        rate = wav.getframerate()
        assert wav.getnframes() * 1_000 == (clip.end_ms - clip.start_ms) * rate
        wav.setpos(rate * 750 // 1_000)
        assert not any(wav.readframes(100))
        wav.setpos(rate * 800 // 1_000)
        assert any(wav.readframes(100))
        wav.setpos(3 * rate)
        assert not any(wav.readframes(100))
