import pytest

from scam_call_analysis.config import Settings

ENVIRONMENT_VARIABLES = (
    "ASSEMBLYAI_API_KEY",
    "OPENCODE_API_KEY",
    "ASSEMBLYAI_STT_BASE_URL",
    "ASSEMBLYAI_STT_MODEL",
    "OPENCODE_LLM_BASE_URL",
    "OPENCODE_LLM_MODEL",
)


def clear_settings_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_settings_use_expected_provider_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_settings_environment(monkeypatch)
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "assembly-secret")
    monkeypatch.setenv("OPENCODE_API_KEY", "go-secret")

    settings = Settings.from_env()

    assert settings.stt_base_url == "https://api.assemblyai.com"
    assert settings.stt_model == "assemblyai-stt-3-7"
    assert settings.llm_base_url == "https://opencode.ai/inference/go/openai/v1"
    assert settings.llm_model == "glm-5.3-flash"


def test_settings_report_all_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_environment(monkeypatch)

    with pytest.raises(RuntimeError) as error:
        Settings.from_env()

    assert "ASSEMBLYAI_API_KEY" in str(error.value)
    assert "OPENCODE_API_KEY" in str(error.value)


def test_speech_only_settings_do_not_require_opencode_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_settings_environment(monkeypatch)
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "assembly-secret")

    settings = Settings.from_env(require_opencode_key=False)

    assert settings.assemblyai_api_key == "assembly-secret"
    assert settings.opencode_api_key == ""


def test_settings_hide_api_keys_from_repr() -> None:
    settings = Settings(
        assemblyai_api_key="assembly-secret",
        opencode_api_key="go-secret",
    )

    assert "assembly-secret" not in repr(settings)
    assert "go-secret" not in repr(settings)
