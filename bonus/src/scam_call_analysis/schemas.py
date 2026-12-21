"""Versioned JSON formats for transcripts and evaluation labels."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from scam_call_analysis.indicators import Indicator


class SchemaModel(BaseModel):
    """Reject accidental fields so format changes stay explicit."""

    model_config = ConfigDict(extra="forbid")


class TimestampedSegment(SchemaModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def end_follows_start(self) -> "TimestampedSegment":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class RiskLevel(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Evidence(TimestampedSegment):
    indicator: Indicator
    speaker: str = Field(min_length=1)
    quote: str = Field(min_length=1)

    @field_validator("quote")
    @classmethod
    def quote_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("quote must not be blank")
        return value


class RuleAssessment(SchemaModel):
    score: int = Field(ge=0)
    risk_level: RiskLevel
    matches: list[Evidence] = Field(default_factory=list)


class SpeakerTurn(TimestampedSegment):
    speaker: str = Field(min_length=1)
    text: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)
    speaker_confidence: float | None = Field(default=None, ge=0, le=1)
    uncertain: bool = False
    overlap: bool = False


class Transcript(SchemaModel):
    schema_version: Literal["1.0"] = "1.0"
    call_id: str = Field(min_length=1)
    # Predominant language for mixed transcripts; older exports default to English.
    language: str | None = Field(default="en", min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    duration_ms: int = Field(gt=0)
    turns: list[SpeakerTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def turns_fit_audio(self) -> "Transcript":
        for turn in self.turns:
            if turn.end_ms > self.duration_ms:
                raise ValueError("turns must end within the audio duration")
        return self


class LLMAnalysis(SchemaModel):
    caller_speaker: str = Field(min_length=1)
    recipient_speaker: str = Field(min_length=1)
    risk_level: RiskLevel
    reason: str = Field(min_length=1)
    evidence: list[Evidence]


class AnalysisResult(SchemaModel):
    schema_version: Literal["1.0"] = "1.0"
    call_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    caller_speaker: str = Field(min_length=1)
    recipient_speaker: str = Field(min_length=1)
    llm_risk_level: RiskLevel
    risk_level: RiskLevel
    reason: str = Field(min_length=1)
    evidence: list[Evidence] = Field(default_factory=list)
    # Accept rule data in version 1.0 exports without emitting it in new results.
    rules: RuleAssessment | None = Field(
        default=None, exclude_if=lambda assessment: assessment is None
    )
    warnings: list[str] = Field(default_factory=list)


class SuspiciousSegment(TimestampedSegment):
    indicator: Indicator


class ReferenceSpeakerTurn(TimestampedSegment):
    speaker: str = Field(min_length=1)


class EvaluationLabel(SchemaModel):
    schema_version: Literal["1.0"] = "1.0"
    call_id: str = Field(min_length=1)
    label: Literal["scam", "genuine"]
    scam_type: str | None = None
    hard_negative: bool = False
    suspicious_segments: list[SuspiciousSegment] = Field(default_factory=list)
    reference_transcript: str | None = None
    reference_speaker_turns: list[ReferenceSpeakerTurn] | None = Field(
        default=None, min_length=1
    )

    @field_validator("reference_transcript")
    @classmethod
    def reference_transcript_is_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("reference_transcript must not be blank")
        return value

    @model_validator(mode="after")
    def label_is_consistent(self) -> "EvaluationLabel":
        if self.label == "scam" and not self.scam_type:
            raise ValueError("scam labels require scam_type")
        if self.label == "genuine" and self.scam_type is not None:
            raise ValueError("genuine labels must not include scam_type")
        if self.label == "scam" and self.hard_negative:
            raise ValueError("hard_negative is only valid for genuine calls")
        if self.label == "genuine" and self.suspicious_segments:
            raise ValueError("genuine labels must not include suspicious_segments")
        if (self.reference_transcript is None) != (
            self.reference_speaker_turns is None
        ):
            raise ValueError(
                "reference_transcript and reference_speaker_turns must be provided together"
            )
        return self
