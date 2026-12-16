import json
from pathlib import Path
from typing import Any

import pytest
import requests

from scam_call_analysis.analysis import analyze
from scam_call_analysis.config import Settings
from scam_call_analysis.indicators import Indicator
from scam_call_analysis.schemas import RiskLevel, Transcript


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeSession:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def settings() -> Settings:
    return Settings(sarvam_api_key="sarvam-test-key")


def transcript() -> Transcript:
    return Transcript(
        call_id="analysis-test",
        provider="assemblyai",
        model="assemblyai-stt-3-7",
        duration_ms=6000,
        turns=[
            {
                "speaker": "A",
                "start_ms": 0,
                "end_ms": 3000,
                "text": "Read me the OTP immediately.",
            },
            {
                "speaker": "B",
                "start_ms": 3500,
                "end_ms": 5000,
                "text": "Why do you need it?",
            },
        ],
    )


def llm_content() -> dict[str, Any]:
    return {
        "caller_speaker": "A",
        "recipient_speaker": "B",
        "risk_level": "Low",
        "reason": "The model missed the suspicious context.",
        "evidence": [
            {
                "indicator": "credential_request",
                "speaker": "A",
                "start_ms": 0,
                "end_ms": 3000,
                "quote": "Read me the OTP immediately.",
            },
            {
                "indicator": "credential_request",
                "speaker": "A",
                "start_ms": 0,
                "end_ms": 3000,
                "quote": "Send me your password.",
            },
        ],
    }


def completion(content: dict[str, Any] | str, status_code: int = 200) -> FakeResponse:
    return FakeResponse(
        {
            "choices": [
                {
                    "message": {
                        "content": content
                        if isinstance(content, str)
                        else json.dumps(content)
                    }
                }
            ]
        },
        status_code,
    )


@pytest.mark.parametrize(
    ("language", "greeting", "quote", "reply"),
    [
        (
            "en-IN",
            "This is your bank.",
            "Read me the OTP immediately.",
            "Why do you need it?",
        ),
        (
            "hi-IN",
            "मैं आपके बैंक से बोल रहा हूँ।",
            "OTP अभी बताइए।",
            "आपको इसकी ज़रूरत क्यों है?",
        ),
        (
            "ta-IN",
            "உங்கள் வங்கியிலிருந்து பேசுகிறேன்.",
            "OTP இப்போ சொல்லுங்க.",
            "அது உங்களுக்கு எதற்கு?",
        ),
        (
            "te-IN",
            "మీ బ్యాంకు నుంచి మాట్లాడుతున్నాను.",
            "OTP ఇప్పుడు చెప్పండి.",
            "అది మీకు ఎందుకు కావాలి?",
        ),
    ],
    ids=["english", "hindi", "tamil", "telugu"],
)
def test_analysis_verifies_scam_evidence_in_each_supported_language(
    language: str, greeting: str, quote: str, reply: str
) -> None:
    source = transcript()
    source.language = language
    source.turns[0].text = f"{greeting} {quote}"
    source.turns[1].text = reply
    content = llm_content()
    content.update(risk_level="High", reason="The caller requests an OTP.")
    content["evidence"][0]["quote"] = quote
    session = FakeSession([completion(content)])

    result = analyze(source, settings=settings(), use_cache=False, session=session)

    assert result.provider == "sarvam"
    assert result.risk_level == RiskLevel.HIGH
    assert [(item.indicator, item.quote) for item in result.evidence] == [
        (Indicator.CREDENTIAL_REQUEST, quote)
    ]
    assert len(result.warnings) == 1
    assert len(session.calls) == 1
    assert session.calls[0]["url"] == "https://api.sarvam.ai/v2/chat/completions"
    payload = session.calls[0]["json"]
    assert payload["model"] == "sarvam-105b"
    assert quote in payload["messages"][1]["content"]
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert session.calls[0]["headers"]["api-subscription-key"] == "sarvam-test-key"


def test_english_keywords_do_not_raise_low_risk_or_add_evidence() -> None:
    content = llm_content()
    content["evidence"] = []
    session = FakeSession([completion(content)])

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert result.risk_level == RiskLevel.LOW
    assert result.evidence == []
    assert "rules" not in result.model_dump()


@pytest.mark.parametrize(
    ("language", "caller_text", "reply"),
    [
        (
            "en-IN",
            "Open the bank app right now and enter your PIN on your own screen.",
            "Okay, I'll do that.",
        ),
        ("en-IN", "I'll send the OTP to your phone right now.", "Okay, I see it."),
        ("hi-IN", "हम आपसे कभी OTP नहीं माँगते।", "ठीक है, समझ गई।"),
        (
            "ta-IN",
            "நாங்கள் உங்களிடம் ஒருபோதும் OTP கேட்க மாட்டோம்.",
            "சரி, புரிகிறது.",
        ),
        (
            "te-IN",
            "మేము మిమ్మల్ని ఎప్పుడూ OTP అడగము.",
            "సరే, అర్థమైంది.",
        ),
    ],
    ids=["english-pin", "english-otp", "hindi", "tamil", "telugu"],
)
def test_safe_credential_mentions_do_not_raise_low_risk(
    language: str, caller_text: str, reply: str
) -> None:
    source = transcript()
    source.language = language
    source.turns[0].text = caller_text
    source.turns[1].text = reply
    content = llm_content()
    content.update(evidence=[], reason="The caller did not request disclosure.")
    session = FakeSession([completion(content)])

    result = analyze(source, settings=settings(), use_cache=False, session=session)

    assert result.risk_level == RiskLevel.LOW
    assert result.evidence == []


def test_high_risk_without_verified_evidence_is_inconclusive() -> None:
    source = transcript()
    source.turns[0].text = "Your delivery is at the door."
    content = llm_content()
    content.update(risk_level="High", reason="The caller requested an OTP.")
    session = FakeSession([completion(content)])

    result = analyze(source, settings=settings(), use_cache=False, session=session)

    assert result.llm_risk_level == RiskLevel.HIGH
    assert result.risk_level == RiskLevel.MEDIUM
    assert "no evidence could be verified" in result.reason
    assert result.evidence == []
    assert result.warnings


def test_successful_analysis_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scam_call_analysis.analysis.DEFAULT_CACHE_DIR", tmp_path)
    first_session = FakeSession([completion(llm_content())])
    first = analyze(transcript(), settings=settings(), session=first_session)

    second_session = FakeSession([])
    second = analyze(transcript(), settings=settings(), session=second_session)

    assert second.model_dump() == first.model_dump()
    assert second_session.calls == []


def test_invalid_json_is_retried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession([completion("not json"), completion(llm_content())])
    monkeypatch.setattr("scam_call_analysis.analysis.time.sleep", lambda _: None)

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert result.caller_speaker == "A"
    assert len(session.calls) == 2


def test_malformed_completion_envelope_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeSession(
        [FakeResponse({"unexpected": True}), completion(llm_content())]
    )
    monkeypatch.setattr("scam_call_analysis.analysis.time.sleep", lambda _: None)

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert result.caller_speaker == "A"
    assert len(session.calls) == 2


def test_transient_api_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession(
        [completion({"error": "temporary"}, status_code=500), completion(llm_content())]
    )
    monkeypatch.setattr("scam_call_analysis.analysis.time.sleep", lambda _: None)

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert result.caller_speaker == "A"
    assert len(session.calls) == 2


def test_permanent_api_error_is_not_retried() -> None:
    session = FakeSession([completion({"error": "bad request"}, status_code=400)])

    with pytest.raises(RuntimeError, match="HTTP 400"):
        analyze(transcript(), settings=settings(), use_cache=False, session=session)

    assert len(session.calls) == 1


def test_invalid_roles_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    invalid = llm_content()
    invalid["caller_speaker"] = "C"
    session = FakeSession([completion(invalid), completion(llm_content())])
    monkeypatch.setattr("scam_call_analysis.analysis.time.sleep", lambda _: None)

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert result.caller_speaker == "A"
    assert len(session.calls) == 2


def test_transcript_must_have_two_speakers_before_api_call() -> None:
    source = transcript()
    source.turns = source.turns[:1]
    session = FakeSession([])

    with pytest.raises(ValueError, match="exactly two"):
        analyze(source, settings=settings(), use_cache=False, session=session)

    assert session.calls == []


def test_whitespace_only_quote_is_rejected_and_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid = llm_content()
    invalid["evidence"] = [invalid["evidence"][0]]
    invalid["evidence"][0]["quote"] = " "
    session = FakeSession([completion(invalid), completion(llm_content())])
    monkeypatch.setattr("scam_call_analysis.analysis.time.sleep", lambda _: None)

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert len(session.calls) == 2
    assert all(item.quote.strip() for item in result.evidence)


def test_partial_turn_timestamp_is_rejected() -> None:
    content = llm_content()
    content["risk_level"] = "Medium"
    content["evidence"] = [content["evidence"][0]]
    content["evidence"][0]["start_ms"] = 500
    content["evidence"][0]["end_ms"] = 2500
    session = FakeSession([completion(content)])

    result = analyze(
        transcript(), settings=settings(), use_cache=False, session=session
    )

    assert result.evidence == []
    assert len(result.warnings) == 1
