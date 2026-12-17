from io import BytesIO
from pathlib import Path
import subprocess
import wave

import pytest
import requests

from scam_call_analysis.schemas import Transcript
from scam_call_analysis.voice_detection import (
    VoiceClip,
    VoiceDetectionDailyLimit,
    VoiceDetectionError,
    extract_speaker_clip,
    extract_voice_clip,
    plan_speaker_clips,
    predict_voice,
)


def _write_wav(path: Path, seconds: int = 6) -> Path:
    sample_rate = 44_100
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * (sample_rate * seconds))
    return path


def _maybe_encode_mp3(source: Path, extension: str) -> Path:
    if extension != "mp3":
        return source
    encoded = source.with_suffix(".mp3")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), str(encoded)], check=True
    )
    return encoded


def test_speaker_clip_plan_groups_all_non_overlapping_turns() -> None:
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
            {"speaker": "B", "start_ms": 12_500, "end_ms": 42_500, "text": "Long"},
            {"speaker": "A", "start_ms": 43_000, "end_ms": 73_001, "text": "Longer"},
            {
                "speaker": "C",
                "start_ms": 13_000,
                "end_ms": 14_000,
                "text": "Only overlapping",
                "overlap": True,
            },
        ],
    )

    planned = plan_speaker_clips(transcript)

    assert list(planned) == ["A", "B", "C"]
    assert planned == {
        "A": [VoiceClip("A", 0, 3_999), VoiceClip("A", 43_000, 73_001)],
        "B": [VoiceClip("B", 4_000, 8_000), VoiceClip("B", 12_500, 42_500)],
        "C": [],
    }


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
        wav.setpos(rate * 3)
        assert not any(wav.readframes(100))


@pytest.mark.parametrize("extension", ["wav", "mp3"])
def test_extract_speaker_clip_combines_segments(tmp_path: Path, extension: str) -> None:
    source = _maybe_encode_mp3(_write_wav(tmp_path / "source.wav"), extension)
    clips = [VoiceClip("A", 0, 2_000), VoiceClip("A", 4_000, 5_500)]

    with wave.open(BytesIO(extract_speaker_clip(source, clips)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 48_000
        assert wav.getnframes() * 1_000 == 3_500 * wav.getframerate()


class _FakeResponse:
    def __init__(
        self, status_code: int = 200, payload: dict[str, str] | None = None
    ) -> None:
        self.status_code = status_code
        self._payload = payload or {"verdict": "likely AI-generated"}

    def json(self) -> dict[str, str]:
        return self._payload


class _FakeSession:
    def __init__(
        self, response: _FakeResponse | None = None, error: Exception | None = None
    ) -> None:
        self._response = response or _FakeResponse()
        self._error = error
        self.posts: list[tuple] = []

    def post(self, url, *, files, timeout, allow_redirects):
        self.posts.append((url, files, timeout, allow_redirects))
        if self._error is not None:
            raise self._error
        return self._response


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (
            422,
            "clip_too_long",
            "This clip is 67 s long. Please upload a clip between 2 and 60 seconds.",
        ),
        (
            422,
            "clip_too_short",
            "This clip is 1 s long. Please upload a clip between 2 and 60 seconds.",
        ),
        (413, "file_too_large", "The file is larger than 20 MB."),
    ],
)
def test_predict_voice_explains_detector_limits(
    tmp_path: Path, status: int, error: str, message: str
) -> None:
    source = _write_wav(tmp_path / "source.wav")
    response = _FakeResponse(status, {"error": error, "message": message})

    with pytest.raises(VoiceDetectionError) as exc:
        predict_voice(
            _FakeSession(response=response),
            "https://detector.test/api/predict",
            source,
            [VoiceClip("A", 0, 1_000)],
        )

    assert str(exc.value) == message


@pytest.mark.parametrize(
    ("api_verdict", "display_verdict"),
    [
        ("likely AI-generated", "Likely AI-Generated"),
        ("likely real", "Likely Real"),
        ("uncertain", "Uncertain"),
    ],
)
def test_predict_voice_sends_one_combined_file_per_speaker(
    tmp_path: Path, api_verdict: str, display_verdict: str
) -> None:
    source = _write_wav(tmp_path / "source.wav")
    session = _FakeSession(_FakeResponse(payload={"verdict": api_verdict}))
    clips = [VoiceClip("A", 0, 2_000), VoiceClip("A", 3_000, 4_000)]

    verdict = predict_voice(session, "https://detector.test/api/predict", source, clips)

    assert verdict == display_verdict
    assert len(session.posts) == 1
    url, files, timeout, allow_redirects = session.posts[0]
    assert url == "https://detector.test/api/predict"
    assert timeout == (5, 90)
    assert allow_redirects is False
    name, audio, mime = files["file"]
    assert (name, mime) == ("speaker_A.wav", "audio/wav")
    with wave.open(BytesIO(audio), "rb") as wav:
        assert wav.getnframes() * 1_000 == 3_000 * wav.getframerate()


@pytest.mark.parametrize(
    ("duration_ms", "sent_ms", "includes_tail"),
    [
        (29_999, 29_999, True),
        (30_000, 25_000, False),
        (30_001, 25_000, False),
    ],
)
def test_predict_voice_trims_combined_speech_at_30_seconds(
    tmp_path: Path, duration_ms: int, sent_ms: int, includes_tail: bool
) -> None:
    source = tmp_path / "source.wav"
    sample_rate = 8_000
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        # Only the end of the second turn contains a signal.
        wav.writeframes(
            b"\x00\x00" * (34 * sample_rate) + b"\xe0\x2e" * (6 * sample_rate)
        )
    clips = [
        VoiceClip("A", 2_000, 17_000),
        VoiceClip("A", 23_000, 23_000 + duration_ms - 15_000),
    ]
    session = _FakeSession()

    predict_voice(session, "https://detector.test/api/predict", source, clips)

    [(_, files, _, _)] = session.posts
    _, audio, _ = files["file"]
    with wave.open(BytesIO(audio), "rb") as wav:
        assert wav.getnframes() * 1_000 == sent_ms * wav.getframerate()
        wav.setpos(wav.getnframes() - 100)
        assert any(wav.readframes(100)) is includes_tail


def test_predict_voice_maps_timeout_and_daily_limit(tmp_path: Path) -> None:
    source = _write_wav(tmp_path / "source.wav")
    clips = [VoiceClip("A", 0, 1_000)]

    with pytest.raises(VoiceDetectionError, match="detector request failed"):
        predict_voice(
            _FakeSession(error=requests.Timeout()),
            "https://detector.test/api/predict",
            source,
            clips,
        )

    with pytest.raises(VoiceDetectionDailyLimit):
        predict_voice(
            _FakeSession(response=_FakeResponse(status_code=429)),
            "https://detector.test/api/predict",
            source,
            clips,
        )
