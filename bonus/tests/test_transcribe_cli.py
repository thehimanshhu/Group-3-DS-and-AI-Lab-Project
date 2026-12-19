import json
from pathlib import Path
import sys

import pytest

from scam_call_analysis.schemas import Transcript
import scripts.transcribe as cli


def make_transcript() -> Transcript:
    return Transcript(
        call_id="call",
        language="te-IN",
        provider="sarvam",
        model="saaras:v4",
        duration_ms=1000,
        turns=[
            {
                "speaker": "A",
                "start_ms": 0,
                "end_ms": 1000,
                "text": "హలో, this is my number.",
            }
        ],
    )


def test_cli_writes_mixed_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio")
    output_path = tmp_path / "result.json"
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transcribe.py",
            str(audio_path),
            "--no-cache",
            "--output",
            str(output_path),
        ],
    )
    captured = {}

    def fake_transcribe(audio_path: Path, **kwargs: object) -> Transcript:
        captured.update(kwargs)
        return make_transcript()

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)

    cli.main()

    assert captured["use_cache"] is False
    result = json.loads(output_path.read_text())
    assert result["call_id"] == "call"
    assert result["language"] == "te-IN"
    assert result["turns"][0]["text"] == "హలో, this is my number."
    assert str(output_path) in capsys.readouterr().out


def test_cli_reports_output_write_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio")
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        ["transcribe.py", str(audio_path), "--output", str(tmp_path)],
    )
    monkeypatch.setattr(cli, "transcribe", lambda *args, **kwargs: make_transcript())

    with pytest.raises(SystemExit, match="Transcription failed"):
        cli.main()
