from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import stat
import subprocess
from threading import Barrier
import time
import wave

import pytest
import requests
from streamlit.testing.v1 import AppTest

import scam_call_analysis.analysis as analysis_module
import scam_call_analysis.app as app
import scam_call_analysis.transcription as transcription_module
from scam_call_analysis.schemas import AnalysisResult, Evidence, Transcript

APP_PATH = Path(app.__file__)
MIXED_QUOTE = "OTP இப்போ சொல்லுங்க."


@pytest.fixture(autouse=True)
def no_app_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_PASSWORD", raising=False)


def wav_bytes(duration_seconds: float = 0.25) -> bytes:
    frame_rate = 8000
    frame_count = round(frame_rate * duration_seconds)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(frame_rate)
        audio_file.writeframes(b"\x00\x00" * frame_count)
    return buffer.getvalue()


def transcript() -> Transcript:
    return Transcript(
        call_id="app-test",
        language="ta-IN",
        provider="sarvam",
        model="saaras:v4",
        duration_ms=3000,
        turns=[
            {
                "speaker": "A",
                "start_ms": 1000,
                "end_ms": 1900,
                "text": f"This is your bank. {MIXED_QUOTE}",
            },
            {
                "speaker": "B",
                "start_ms": 2000,
                "end_ms": 2800,
                "text": "Why do you need it?",
            },
        ],
    )


def analysis_result() -> AnalysisResult:
    return AnalysisResult(
        call_id="app-test",
        provider="sarvam",
        model="sarvam-105b",
        caller_speaker="A",
        recipient_speaker="B",
        llm_risk_level="High",
        risk_level="High",
        reason="The caller requests credentials under pressure.",
        evidence=[
            {
                "indicator": "credential_request",
                "speaker": "A",
                "start_ms": 1000,
                "end_ms": 1900,
                "quote": MIXED_QUOTE,
            }
        ],
    )


def find_button(at: AppTest, label: str):
    return next(button for button in at.button if button.label == label)


def mock_successful_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")
    monkeypatch.setattr(
        transcription_module,
        "transcribe",
        lambda audio_path, *, call_id, duration_ms, settings: transcript(),
    )
    monkeypatch.setattr(
        analysis_module,
        "analyze",
        lambda source_transcript, *, settings: analysis_result(),
    )


def test_upload_file_is_private_and_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "UPLOAD_DIRECTORY", tmp_path / "uploads")
    audio = wav_bytes()
    path = app.write_private_audio(audio, "call.wav")

    try:
        assert path.read_bytes() == audio
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert 0 < app.probe_duration_seconds(path) < 1
    finally:
        path.unlink()


def test_private_upload_rejects_unsupported_and_empty_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "UPLOAD_DIRECTORY", tmp_path / "uploads")
    with pytest.raises(ValueError, match="WAV or MP3"):
        app.write_private_audio(b"audio", "call.txt")
    with pytest.raises(ValueError, match="must not be empty"):
        app.write_private_audio(b"", "call.wav")


def test_short_call_limit_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "call.wav"
    path.write_bytes(wav_bytes())
    monkeypatch.setattr(app, "probe_duration_seconds", lambda _: 301)

    with pytest.raises(ValueError, match="up to 5 minutes"):
        app.ensure_short_call(path)


def test_timestamp_and_evidence_helpers() -> None:
    assert app.format_timestamp(0) == "00:00"
    assert app.format_timestamp(65_250) == "01:05"
    evidence = Evidence(
        indicator="credential_request",
        speaker="A",
        start_ms=0,
        end_ms=900,
        quote="Read me the OTP immediately.",
    )
    assert app.evidence_turn_keys([evidence]) == {("A", 0, 900)}


def test_app_warns_when_sarvam_key_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH).run()

    assert not at.exception
    assert "SARVAM_API_KEY" in at.warning[0].value


def test_password_matches_requires_exact_nonempty_expected() -> None:
    assert app.password_matches("secret", "secret")
    assert not app.password_matches("wrong", "secret")
    assert not app.password_matches("", "secret")
    assert not app.password_matches("secret", "")


def test_app_without_password_env_has_no_gate() -> None:
    at = AppTest.from_file(APP_PATH).run()

    assert not at.exception
    assert not at.text_input
    assert at.file_uploader


def test_app_password_gate_blocks_upload_until_correct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_PASSWORD", "gate-secret")
    at = AppTest.from_file(APP_PATH).run()

    assert not at.exception
    assert at.text_input(key="app_password")
    assert not at.file_uploader

    at.text_input(key="app_password").set_value("wrong").run()
    assert not at.exception
    assert not at.file_uploader
    assert "Incorrect password" in at.error[0].value

    at.text_input(key="app_password").set_value("gate-secret").run()
    assert not at.exception
    assert at.session_state["password_authenticated"] is True
    assert at.file_uploader


def test_app_renders_result_and_evidence_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_successful_pipeline(monkeypatch)

    at = AppTest.from_file(APP_PATH).run()
    assert not at.get("audio")
    assert "Audio and transcript text are sent to Sarvam AI" in at.markdown[-1].value
    at.file_uploader[0].set_value(("app-test.wav", wav_bytes(), "audio/wav"))
    at.run()
    assert len(at.get("audio")) == 1
    find_button(at, "Analyze Call").click().run()

    assert not at.exception
    assert at.session_state["playback_start_ms"] == 0
    assert all(button.label != "Analyze Call" for button in at.button)
    assert not find_button(at, "Start Over").disabled
    assert len(at.get("audio")) == 1
    assert "Audio and transcript text are sent to Sarvam AI" in at.markdown[-1].value
    markdown = "\n".join(element.value for element in at.markdown)
    assert "Scam risk" in markdown
    assert "The caller requests credentials under pressure." in markdown
    assert f"This is your bank. {MIXED_QUOTE}" in markdown
    assert f"“{MIXED_QUOTE}”" in markdown
    assert "transcript-line suspicious" in markdown
    assert ".risk-panel" not in markdown
    delivered_html = "\n".join(element.value for element in at.html)
    assert ".risk-panel" in delivered_html
    assert "main h1.app-title" in delivered_html
    assert "main h2.section-title" in delivered_html

    play_button = find_button(at, "00:01 · Speaker A")
    assert play_button.proto.icon == ":material/play_arrow:"
    play_button.click().run()

    assert not at.exception
    assert at.session_state["playback_start_ms"] == 1000
    assert "autoplay_requested" not in at.session_state
    assert all(button.label != "Analyze Call" for button in at.button)
    upload_directory = Path(".cache/uploads")
    assert not upload_directory.exists() or not any(upload_directory.iterdir())


@pytest.mark.parametrize("replace_upload", [False, True])
def test_voice_detection_is_opt_in_and_preserves_results_on_daily_limit(
    monkeypatch: pytest.MonkeyPatch, replace_upload: bool
) -> None:
    mock_successful_pipeline(monkeypatch)
    monkeypatch.setenv(
        "VOICE_DETECTOR_PREDICT_URL", "https://detector.test/api/predict"
    )
    voice_transcript = Transcript(
        call_id="app-test",
        language="hi-IN",
        provider="sarvam",
        model="saaras:v4",
        duration_ms=32_000,
        turns=[
            {
                "speaker": "A",
                "start_ms": 1_000,
                "end_ms": 5_000,
                "text": "नमस्ते, this is your bank.",
            },
            {"speaker": "B", "start_ms": 5_000, "end_ms": 6_000, "text": "Short"},
            {
                "speaker": "B",
                "start_ms": 7_000,
                "end_ms": 12_000,
                "text": "Overlapping",
                "overlap": True,
            },
            {
                "speaker": "A",
                "start_ms": 12_000,
                "end_ms": 17_000,
                "text": "OTP बताइए।",
            },
            {"speaker": "B", "start_ms": 17_000, "end_ms": 22_000, "text": "Uncertain"},
            {"speaker": "A", "start_ms": 22_000, "end_ms": 27_000, "text": "Limited"},
            {"speaker": "B", "start_ms": 27_000, "end_ms": 32_000, "text": "Not sent"},
        ],
    )
    monkeypatch.setattr(
        transcription_module, "transcribe", lambda *args, **kwargs: voice_transcript
    )

    durations = []
    names = []

    def post(session, url, *, files, timeout, allow_redirects):
        assert url == "https://detector.test/api/predict"
        assert set(files) == {"file"}
        name, audio, mime = files["file"]
        names.append(name)
        assert mime == "audio/wav"
        with wave.open(io.BytesIO(audio), "rb") as wav:
            durations.append(wav.getnframes() / wav.getframerate())
        response = requests.Response()
        response.status_code = 429 if len(durations) == 2 else 200
        response._content = json.dumps({"verdict": "likely AI-generated"}).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    at = AppTest.from_file(APP_PATH).run()
    at.file_uploader[0].set_value(("app-test.wav", wav_bytes(32), "audio/wav"))
    at.run()
    find_button(at, "Analyze Call").click().run()
    assert not durations

    at.button(key="check_voices").click().run(timeout=10)
    assert not at.exception
    # Speaker A: 4s + 5s + 5s. Speaker B: 1s + 5s + 5s (short turn included,
    # overlapping turn excluded). One combined POST per speaker, in order.
    assert durations == [14, 11]
    assert names == ["speaker_A.wav", "speaker_B.wav"]
    assert at.button(key="check_voices").disabled
    assert any("daily limit" in warning.value for warning in at.warning)
    cards = [element.value for element in at.markdown]
    assert any("AI Detection" in card for card in cards)
    speaker_a = next(
        card for card in cards if "Speaker A · 3 segments · 00:14 total" in card
    )
    assert "Likely AI-Generated" in speaker_a
    assert 'class="transcript-line suspicious"' in speaker_a
    speaker_b = next(
        card for card in cards if "Speaker B · 3 segments · 00:11 total" in card
    )
    assert "Not analyzed" in speaker_b
    assert 'class="transcript-line"' in speaker_b
    assert any("Scam risk" in card for card in cards)

    find_button(at, "00:01 · Speaker A").click().run()
    assert durations == [14, 11]
    assert any("Likely AI-Generated" in element.value for element in at.markdown)

    if replace_upload:
        at.file_uploader[0].set_value(("new.wav", wav_bytes(32), "audio/wav"))
        at.run()
    else:
        find_button(at, "Start Over").click().run()
    assert "voice_detection_results" not in at.session_state
    assert "voice_detection_daily_limit" not in at.session_state
    find_button(at, "Analyze Call").click().run()
    assert not at.button(key="check_voices").disabled
    assert durations == [14, 11]


def test_analyze_button_reenabled_after_start_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_successful_pipeline(monkeypatch)

    at = AppTest.from_file(APP_PATH).run()
    at.file_uploader[0].set_value(("app-test.wav", wav_bytes(), "audio/wav"))
    at.run()
    assert find_button(at, "Analyze Call").proto.disabled is False

    find_button(at, "Analyze Call").click().run()
    assert not at.exception
    assert all(button.label != "Analyze Call" for button in at.button)

    find_button(at, "Start Over").click().run()

    assert not at.exception
    assert find_button(at, "Analyze Call").proto.disabled is False
    assert at.session_state.get("analysis_result") is None


def test_overlapping_reruns_share_one_analysis_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_successful_pipeline(monkeypatch)
    calls = []
    expected = transcript(), analysis_result()

    def slow_pipeline(audio, file_name, settings):
        calls.append(file_name)
        time.sleep(0.05)
        return expected

    monkeypatch.setattr(app, "analyze_upload", slow_pipeline)
    request = app.AnalysisRequest(("app-test.wav", "file-id"))
    start = Barrier(2, timeout=2)

    def run_request(_: int):
        start.wait()
        return request.run(b"audio", "app-test.wav")

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(run_request, range(2))) == [expected, expected]
    assert calls == ["app-test.wav"]


def test_analyze_button_reenabled_after_new_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_successful_pipeline(monkeypatch)

    at = AppTest.from_file(APP_PATH).run()
    at.file_uploader[0].set_value(("app-test.wav", wav_bytes(), "audio/wav"))
    at.run()
    find_button(at, "Analyze Call").click().run()
    assert find_button(at, "Start Over")

    at.file_uploader[0].set_value(("app-test-2.wav", wav_bytes(), "audio/wav"))
    at.run()

    assert not at.exception
    assert find_button(at, "Analyze Call").proto.disabled is False
    assert at.session_state.get("analysis_result") is None


def test_analyze_button_reenabled_after_analysis_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")
    monkeypatch.setattr(
        transcription_module,
        "transcribe",
        lambda audio_path, *, call_id, duration_ms, settings: transcript(),
    )

    def fail_analysis(source_transcript, *, settings):
        raise RuntimeError("analysis unavailable")

    monkeypatch.setattr(analysis_module, "analyze", fail_analysis)

    at = AppTest.from_file(APP_PATH).run()
    at.file_uploader[0].set_value(("app-test.wav", wav_bytes(), "audio/wav"))
    at.run()
    find_button(at, "Analyze Call").click().run()

    assert not at.exception
    assert "analysis unavailable" in at.error[0].value
    assert find_button(at, "Analyze Call").proto.disabled is False
    assert at.session_state.get("analysis_result") is None


def test_app_rejects_upload_longer_than_five_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "Hosted transcription must not run for an over-length call"
        )

    monkeypatch.setattr(transcription_module, "transcribe", fail_if_called)
    at = AppTest.from_file(APP_PATH).run()
    at.file_uploader[0].set_value(("long-call.wav", wav_bytes(300.5), "audio/wav"))
    at.run()
    find_button(at, "Analyze Call").click().run()

    assert not at.exception
    assert "up to 5 minutes" in at.error[0].value
    assert "transcript" not in at.session_state


def test_probe_duration_reports_missing_ffmpeg_and_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_missing_ffprobe(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(subprocess, "run", raise_missing_ffprobe)
    with pytest.raises(RuntimeError, match="FFmpeg/ffprobe is required"):
        app.probe_duration_seconds(Path("call.wav"))

    def raise_timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("ffprobe", 10)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    with pytest.raises(RuntimeError, match="Could not read the uploaded audio"):
        app.probe_duration_seconds(Path("call.wav"))


def test_uploaded_files_are_not_world_readable() -> None:
    audio_directory = Path(".cache/uploads")
    if audio_directory.exists():
        for path in audio_directory.iterdir():
            assert not (path.stat().st_mode & stat.S_IRWXO)
