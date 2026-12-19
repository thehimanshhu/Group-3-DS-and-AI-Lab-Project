"""Environment-based configuration for hosted APIs."""

from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class Settings:
    """Settings for the hosted APIs."""

    sarvam_api_key: str = field(repr=False)
    sarvam_base_url: str = "https://api.sarvam.ai"
    stt_model: str = "saaras:v4"
    llm_model: str = "sarvam-105b"
    voice_predict_url: str = (
        "https://deepfake-voice-detector-4zox364fxa-el.a.run.app/api/predict"
    )

    @classmethod
    def from_env(cls, *, require_sarvam_key: bool = True) -> "Settings":
        """Build settings from environment variables."""

        sarvam_api_key = os.environ.get("SARVAM_API_KEY", "").strip()
        if require_sarvam_key and not sarvam_api_key:
            raise RuntimeError(
                "Set SARVAM_API_KEY in your shell or the Git-ignored .env file."
            )

        return cls(
            sarvam_api_key=sarvam_api_key,
            sarvam_base_url=os.environ.get(
                "SARVAM_BASE_URL", cls.sarvam_base_url
            ).rstrip("/"),
            voice_predict_url=os.environ.get(
                "VOICE_DETECTOR_PREDICT_URL", cls.voice_predict_url
            ).strip(),
        )
