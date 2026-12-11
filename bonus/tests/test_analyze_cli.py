import json
from pathlib import Path
import sys

import pytest

from scam_call_analysis.schemas import AnalysisResult, Transcript
import scripts.analyze as cli


def analysis_result() -> AnalysisResult:
    return AnalysisResult(
        call_id="cli-test",
        provider="opencode-go",
        model="glm-5.3-flash",
        caller_speaker="A",
        recipient_speaker="B",
        llm_risk_level="High",
        risk_level="High",
        reason="The caller requests credentials under pressure.",
        evidence=[],
        rules={"score": 0, "risk_level": "Low", "matches": []},
    )


def test_cli_analyzes_transcript_without_assemblyai_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "transcript.json"
    input_path.write_text(
        Transcript(
            call_id="cli-test",
            provider="assemblyai",
            model="assemblyai-stt-3-7",
            duration_ms=1000,
            turns=[
                {"speaker": "A", "start_ms": 0, "end_ms": 400, "text": "Hello."},
                {"speaker": "B", "start_ms": 500, "end_ms": 900, "text": "Hi."},
            ],
        ).model_dump_json()
    )
    output_path = tmp_path / "analysis.json"
    monkeypatch.setenv("OPENCODE_API_KEY", "go-secret")
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze.py", str(input_path), "--no-cache", "--output", str(output_path)],
    )
    captured = {}

    def fake_analyze(transcript: Transcript, **kwargs: object) -> AnalysisResult:
        captured.update(kwargs)
        return analysis_result()

    monkeypatch.setattr(cli, "analyze", fake_analyze)

    cli.main()

    assert captured["use_cache"] is False
    result = json.loads(output_path.read_text())
    assert result["risk_level"] == "High"
    assert result["rules"]["risk_level"] == "Low"
