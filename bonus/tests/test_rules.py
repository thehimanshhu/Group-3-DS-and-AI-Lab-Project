import pytest

from scam_call_analysis.indicators import Indicator
from scam_call_analysis.rules import assess_rules
from scam_call_analysis.schemas import RiskLevel, Transcript


def transcript(text: str) -> Transcript:
    return Transcript(
        call_id="rule-test",
        provider="assemblyai",
        model="assemblyai-stt-3-7",
        duration_ms=5000,
        turns=[
            {"speaker": "A", "start_ms": 0, "end_ms": 4000, "text": text},
            {"speaker": "B", "start_ms": 4000, "end_ms": 4500, "text": "Okay."},
        ],
    )


def test_rules_find_multiple_scam_indicators_with_verbatim_evidence() -> None:
    source = transcript(
        "This is Riverside Bank. Your account will be blocked immediately. "
        "Read me the OTP and do not call the number on your card."
    )
    result = assess_rules(source)

    indicators = {match.indicator for match in result.matches}
    assert Indicator.IMPERSONATION in indicators
    assert Indicator.URGENCY_THREATS_OR_PRESSURE in indicators
    assert Indicator.CREDENTIAL_REQUEST in indicators
    assert Indicator.VERIFICATION_DISCOURAGED_OR_SECRECY in indicators
    assert result.risk_level == RiskLevel.HIGH
    assert all(match.quote in source.turns[0].text for match in result.matches)


def test_protective_genuine_language_is_suppressed() -> None:
    result = assess_rules(
        transcript(
            "We will never ask for your OTP or password. Do not share them. "
            "There is no payment or fee, and we won't ask you to install software "
            "or use remote-access tools."
        )
    )

    indicators = {match.indicator for match in result.matches}
    assert Indicator.CREDENTIAL_REQUEST not in indicators
    assert Indicator.PAYMENT_REQUEST not in indicators
    assert Indicator.REMOTE_ACCESS_REQUEST not in indicators


def test_mixed_protective_and_malicious_clauses_are_not_suppressed() -> None:
    result = assess_rules(
        transcript("We will never ask for your OTP. Read me the OTP immediately.")
    )

    indicators = {match.indicator for match in result.matches}
    assert Indicator.CREDENTIAL_REQUEST in indicators
    assert Indicator.URGENCY_THREATS_OR_PRESSURE in indicators


def test_rules_recognize_a_request_for_a_six_digit_code() -> None:
    result = assess_rules(
        transcript("Read me the six-digit code we just sent to your phone.")
    )

    assert Indicator.CREDENTIAL_REQUEST in {match.indicator for match in result.matches}


@pytest.mark.parametrize(
    "text",
    [
        "We will never ask for your password, but please read me the OTP immediately.",
        "We will never ask for your password; please read me the OTP immediately.",
    ],
)
def test_same_sentence_malicious_clause_is_not_suppressed(text: str) -> None:
    result = assess_rules(transcript(text))

    indicators = {match.indicator for match in result.matches}
    assert Indicator.CREDENTIAL_REQUEST in indicators
    assert Indicator.URGENCY_THREATS_OR_PRESSURE in indicators


def test_duplicate_patterns_in_one_turn_count_once() -> None:
    result = assess_rules(transcript("Send the OTP and your password now."))

    credential_matches = [
        match
        for match in result.matches
        if match.indicator == Indicator.CREDENTIAL_REQUEST
    ]
    assert len(credential_matches) == 1
