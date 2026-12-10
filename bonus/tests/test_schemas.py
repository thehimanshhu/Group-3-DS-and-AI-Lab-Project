import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scam_call_analysis.rules import assess_rules
from scam_call_analysis.schemas import AnalysisResult, EvaluationLabel, Transcript

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_transcript_example_matches_schema() -> None:
    data = json.loads((EXAMPLES / "transcript.json").read_text())
    transcript = Transcript.model_validate(data)
    assert transcript.model_dump(mode="json") == data


def test_label_example_matches_schema() -> None:
    data = json.loads((EXAMPLES / "label.json").read_text())
    label = EvaluationLabel.model_validate(data)
    assert label.model_dump(mode="json") == data


def test_analysis_example_matches_schema() -> None:
    data = json.loads((EXAMPLES / "analysis.json").read_text())
    result = AnalysisResult.model_validate(data)
    transcript = Transcript.model_validate(
        json.loads((EXAMPLES / "transcript.json").read_text())
    )
    assert result.model_dump(mode="json") == data
    assert result.rules == assess_rules(transcript)


def test_turn_must_fit_audio_duration() -> None:
    data = json.loads((EXAMPLES / "transcript.json").read_text())
    data["duration_ms"] = 10_000
    with pytest.raises(ValidationError, match="within the audio duration"):
        Transcript.model_validate(data)


def test_segment_must_have_positive_duration() -> None:
    data = json.loads((EXAMPLES / "transcript.json").read_text())
    data["turns"][0]["end_ms"] = data["turns"][0]["start_ms"]
    with pytest.raises(ValidationError, match="end_ms must be greater"):
        Transcript.model_validate(data)


def test_genuine_hard_negative_is_valid() -> None:
    label = EvaluationLabel(
        call_id="genuine-001",
        label="genuine",
        hard_negative=True,
    )
    assert label.hard_negative is True


@pytest.mark.parametrize(
    ("label", "scam_type", "hard_negative", "error"),
    [
        ("scam", None, False, "require scam_type"),
        ("genuine", "bank_impersonation", False, "must not include scam_type"),
        ("scam", "bank_impersonation", True, "only valid for genuine"),
    ],
)
def test_inconsistent_labels_are_rejected(
    label: str, scam_type: str | None, hard_negative: bool, error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        EvaluationLabel(
            call_id="invalid-001",
            label=label,
            scam_type=scam_type,
            hard_negative=hard_negative,
        )


def test_reference_fields_must_be_provided_together() -> None:
    with pytest.raises(ValidationError, match="provided together"):
        EvaluationLabel(
            call_id="invalid-002",
            label="genuine",
            reference_transcript="A reference without speaker turns.",
        )


@pytest.mark.parametrize("reference_transcript", ["", "   "])
def test_reference_transcript_must_not_be_blank(reference_transcript: str) -> None:
    with pytest.raises(ValidationError, match="must not be blank"):
        EvaluationLabel(
            call_id="invalid-004",
            label="genuine",
            reference_transcript=reference_transcript,
            reference_speaker_turns=[{"speaker": "A", "start_ms": 0, "end_ms": 1000}],
        )


def test_reference_speaker_turns_must_not_be_empty() -> None:
    with pytest.raises(ValidationError, match="at least 1 item"):
        EvaluationLabel(
            call_id="invalid-005",
            label="genuine",
            reference_transcript="Reference text",
            reference_speaker_turns=[],
        )


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Transcript.model_validate(
            {
                "call_id": "invalid-003",
                "provider": "assemblyai",
                "model": "assemblyai-stt-3-7",
                "duration_ms": 1000,
                "unexpected": True,
            }
        )
