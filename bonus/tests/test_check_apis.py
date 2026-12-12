import json
import sys
from typing import Any

import pytest
import requests

from scripts.check_apis import main


class FakeResponse:
    status_code = 200

    def json(self) -> dict[str, Any]:
        result = {
            "caller_speaker": "A",
            "recipient_speaker": "B",
            "risk_level": "Low",
            "reason": "No verified risk indicators.",
            "evidence": [],
        }
        return {
            "choices": [{"message": {"content": json.dumps(result)}}],
        }


class FakeSession:
    def __init__(self) -> None:
        self.url = ""
        self.payload: dict[str, Any] = {}
        self.headers: dict[str, str] = {}

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: int,
        allow_redirects: bool,
    ) -> FakeResponse:
        self.url = url
        self.payload = json
        self.headers = headers
        assert timeout > 0
        assert not allow_redirects
        return FakeResponse()


def test_check_apis_checks_sarvam_using_the_example_transcript(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = FakeSession()
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")
    monkeypatch.setattr(sys, "argv", ["check_apis.py"])
    monkeypatch.setattr(requests, "Session", lambda: session)

    main()

    assert session.url == "https://api.sarvam.ai/v2/chat/completions"
    assert session.headers["api-subscription-key"] == "sarvam-test-key"
    assert session.payload["model"] == "sarvam-105b"
    assert session.payload["response_format"]["json_schema"]["strict"] is True
    assert capsys.readouterr().out.strip() == "Scam analysis: OK (model=sarvam-105b)"
