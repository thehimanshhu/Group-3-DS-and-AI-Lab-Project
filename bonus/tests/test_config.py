import pytest

from scam_call_analysis.config import Settings

ENVIRONMENT_VARIABLES = (
    "SARVAM_API_KEY",
    "SARVAM_BASE_URL",
)


def clear_settings_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_settings_use_expected_provider_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_settings_environment(monkeypatch)
    monkeypatch.setenv("SARVAM_API_KEY", " sarvam-test-key ")

    settings = Settings.from_env()

    assert settings.sarvam_api_key == "sarvam-test-key"
    assert settings.sarvam_base_url == "https://api.sarvam.ai"
    assert settings.stt_model == "saaras:v4"
    assert settings.llm_model == "sarvam-105b"


def test_settings_report_missing_sarvam_key(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_environment(monkeypatch)

    with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
        Settings.from_env()


def test_voice_detector_settings_do_not_require_sarvam_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_settings_environment(monkeypatch)
    assert Settings.from_env(require_sarvam_key=False).sarvam_api_key == ""


def test_settings_hide_api_key_from_repr() -> None:
    assert "sarvam-test-key" not in repr(Settings(sarvam_api_key="sarvam-test-key"))
