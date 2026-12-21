"""Transparent keyword and pattern checks for the eight scam indicators."""

from dataclasses import dataclass
import re

from scam_call_analysis.indicators import Indicator
from scam_call_analysis.schemas import Evidence, RiskLevel, RuleAssessment, Transcript


@dataclass(frozen=True)
class _Rule:
    patterns: tuple[re.Pattern[str], ...]
    suppressions: tuple[re.Pattern[str], ...] = ()


def _patterns(*values: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(value, re.IGNORECASE) for value in values)


_CREDENTIAL = (
    r"(?:otp|one[- ]time (?:code|passcode|password)|pin|password|cvv|"
    r"security code|verification code|(?:[0-9]+|six)[- ]digit code|"
    r"card (?:number|details))\b"
)
_DISCLOSE = r"(?:send|share|give|provide|text|forward|disclose)"


RULES = {
    Indicator.IMPERSONATION: _Rule(
        _patterns(
            r"\b(?:this is|i am|i'm|calling from|we are|we're)\b.{0,50}\b(?:bank|government|irs|hmrc|police|microsoft|apple|amazon|delivery company)\b",
        )
    ),
    Indicator.URGENCY_THREATS_OR_PRESSURE: _Rule(
        _patterns(
            r"\b(?:immediately|right now|urgent|act now|final warning|last chance|arrest|legal action)\b",
            r"\b(?:within|in)\s+\d+\s+(?:minutes|hours)\b",
            r"\b(?:account|card|access)\s+(?:will be|is|gets?)\s+(?:blocked|suspended|closed)\b",
        )
    ),
    Indicator.CREDENTIAL_REQUEST: _Rule(
        _patterns(
            rf"\b(?:read|tell|repeat|{_DISCLOSE})\s+(?:me|us|with me|with us)\s+"
            rf"(?:(?:your|the|a)\s+)?{_CREDENTIAL}",
            r"(?:^\s*|[,:]\s*|\b(?:please|can you|could you|would you|you need to|you must)\s+)"
            rf"{_DISCLOSE}\s+(?:(?:your|the|a)\s+)?{_CREDENTIAL}",
            rf"\b(?:i|we)\s+(?:need|require)\s+your\s+{_CREDENTIAL}",
        ),
        _patterns(
            r"\b(?:never|will not|won't|do not|don't|does not|doesn't)\s+(?:ask|request|need)",
            r"\b(?:do not|don't|never)\s+(?:read|tell|repeat|send|share|give|provide|text|forward|disclose)\b",
            r"\bno need to (?:provide|share|give)",
        ),
    ),
    Indicator.PAYMENT_REQUEST: _Rule(
        _patterns(
            r"\b(?:payment|pay|transfer|send money|wire money|gift cards?|crypto(?:currency)?|bitcoin|processing fee|delivery fee)\b",
        ),
        _patterns(
            r"\bno (?:payment|fee|charge)\b",
            r"\bfree of charge\b",
            r"\b(?:do not|don't|never|won't|will not)\s+(?:pay|transfer|send)",
        ),
    ),
    Indicator.REMOTE_ACCESS_REQUEST: _Rule(
        _patterns(
            r"\b(?:remote[- ]access|anydesk|teamviewer)\b",
            r"\b(?:install|download)\s+(?:this|the|our)?\s*(?:app|application|software)\b.{0,50}\b(?:remote|access|computer|device)\b",
        ),
        _patterns(
            r"\b(?:never|will not|won't|do not|don't|does not|doesn't)\s+(?:ask|request|need)",
            r"\bno (?:app|software|remote[- ]access)\b",
        ),
    ),
    Indicator.VERIFICATION_DISCOURAGED_OR_SECRECY: _Rule(
        _patterns(
            r"\b(?:do not|don't|never)\s+(?:tell|contact|call|verify|hang up)\b",
            r"\bkeep (?:this|it) secret\b",
            r"\bbetween us\b",
        )
    ),
    Indicator.PRIZE_REFUND_OR_FEE_PRETEXT: _Rule(
        _patterns(
            r"\b(?:prize|winner|you won|you've won|refund|rebate|lottery|claim your reward)\b",
        ),
        _patterns(
            r"\bno (?:prize|refund|fee)\b",
        ),
    ),
    Indicator.FAMILY_EMERGENCY_OR_TECH_SUPPORT_PRETEXT: _Rule(
        _patterns(
            r"\b(?:grandson|granddaughter|grandchild|family emergency|tech(?:nical)? support|computer virus|malware|microsoft|apple support)\b",
        )
    ),
}


def _indicator_matches(text: str, rule: _Rule) -> bool:
    clauses = re.split(
        r"(?<=[.!?;])\s+|\n+|\s+\b(?:but|however|yet)\b\s+",
        text,
        flags=re.IGNORECASE,
    )
    return any(
        not any(pattern.search(clause) for pattern in rule.suppressions)
        and any(pattern.search(clause) for pattern in rule.patterns)
        for clause in clauses
    )


def assess_rules(transcript: Transcript) -> RuleAssessment:
    """Return deduplicated indicator matches and a simple baseline risk."""

    matches = []
    for turn in transcript.turns:
        for indicator, rule in RULES.items():
            if _indicator_matches(turn.text, rule):
                matches.append(
                    Evidence(
                        indicator=indicator,
                        speaker=turn.speaker,
                        start_ms=turn.start_ms,
                        end_ms=turn.end_ms,
                        quote=turn.text,
                    )
                )

    score = len(matches)
    risk_level = (
        RiskLevel.LOW
        if score == 0
        else RiskLevel.MEDIUM
        if score <= 2
        else RiskLevel.HIGH
    )
    return RuleAssessment(score=score, risk_level=risk_level, matches=matches)
