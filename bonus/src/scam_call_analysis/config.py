"""Environment-based configuration for hosted APIs."""

from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class Settings:
    """Settings for the hosted APIs."""

    assemblyai_api_key: str = field(repr=False)
    opencode_api_key: str = field(repr=False)
    stt_base_url: str = "https://api.assemblyai.com"
    llm_base_url: str = "https://opencode.ai/inference/go/openai/v1"
    stt_model: str = "assemblyai-stt-3-7"
    llm_model: str = "glm-5.3-flash"
    voice_predict_url: str = (
        "https://deepfake-voice-detector-4zox364fxa-el.a.run.app/api/predict"
    )

    @classmethod
    def from_env(
        cls,
        require_opencode_key: bool = True,
        require_assemblyai_key: bool = True,
    ) -> "Settings":
        """Build settings from environment variables."""

        assemblyai_api_key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
        opencode_api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
        required_values = []
        if require_assemblyai_key:
            required_values.append(("ASSEMBLYAI_API_KEY", assemblyai_api_key))
        if require_opencode_key:
            required_values.append(("OPENCODE_API_KEY", opencode_api_key))
        missing = [name for name, value in required_values if not value]
        if missing:
            raise RuntimeError(
                f"Required environment variables are not set: {', '.join(missing)}. "
                "Set them in your shell or the Git-ignored .env file."
            )

        return cls(
            assemblyai_api_key=assemblyai_api_key,
            opencode_api_key=opencode_api_key,
            stt_base_url=os.environ.get(
                "ASSEMBLYAI_STT_BASE_URL", cls.stt_base_url
            ).rstrip("/"),
            llm_base_url=os.environ.get(
                "OPENCODE_LLM_BASE_URL", cls.llm_base_url
            ).rstrip("/"),
            stt_model=os.environ.get("ASSEMBLYAI_STT_MODEL", cls.stt_model),
            llm_model=os.environ.get("OPENCODE_LLM_MODEL", cls.llm_model),
            voice_predict_url=os.environ.get(
                "VOICE_DETECTOR_PREDICT_URL", cls.voice_predict_url
            ).strip(),
        )
