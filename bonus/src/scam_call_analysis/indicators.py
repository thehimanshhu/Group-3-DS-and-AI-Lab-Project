"""The fixed scam indicators used by rules, prompts, and evaluation labels."""

from enum import StrEnum


class Indicator(StrEnum):
    IMPERSONATION = "impersonation"
    URGENCY_THREATS_OR_PRESSURE = "urgency_threats_or_pressure"
    CREDENTIAL_REQUEST = "credential_request"
    PAYMENT_REQUEST = "payment_request"
    REMOTE_ACCESS_REQUEST = "remote_access_request"
    VERIFICATION_DISCOURAGED_OR_SECRECY = "verification_discouraged_or_secrecy"
    PRIZE_REFUND_OR_FEE_PRETEXT = "prize_refund_or_fee_pretext"
    FAMILY_EMERGENCY_OR_TECH_SUPPORT_PRETEXT = (
        "family_emergency_or_tech_support_pretext"
    )


INDICATOR_DESCRIPTIONS = {
    Indicator.IMPERSONATION: "Impersonating a bank, government agency, or company.",
    Indicator.URGENCY_THREATS_OR_PRESSURE: (
        "Urgency, threats, or pressure to act now."
    ),
    Indicator.CREDENTIAL_REQUEST: (
        "Request for an OTP, PIN, password, or card details."
    ),
    Indicator.PAYMENT_REQUEST: (
        "Request for payment or transfer, including gift cards or cryptocurrency."
    ),
    Indicator.REMOTE_ACCESS_REQUEST: "Request to install remote-access software.",
    Indicator.VERIFICATION_DISCOURAGED_OR_SECRECY: (
        "Discouraging verification or telling the recipient to keep the call secret."
    ),
    Indicator.PRIZE_REFUND_OR_FEE_PRETEXT: "Prize, refund, or fee pretext.",
    Indicator.FAMILY_EMERGENCY_OR_TECH_SUPPORT_PRETEXT: (
        "Family-emergency or tech-support pretext."
    ),
}
