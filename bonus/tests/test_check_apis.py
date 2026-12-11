import json
from typing import Any, cast

import requests

from scam_call_analysis.config import Settings
from scripts.check_apis import USER_AGENT, check_llm


class FakeResponse:
    status_code = 200
    text = ""

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {
            "id": "chat-test-id",
            "choices": [{"message": {"content": json.dumps({"status": "ok"})}}],
        }


class FakeSession:
    def __init__(self) -> None:
        self.url = ""
        self.payload: dict[str, Any] = {}
        self.headers: dict[str, str] = {}

    def post(
        self, url: str, json: dict[str, Any], headers: dict[str, str], timeout: int
    ) -> FakeResponse:
        self.url = url
        self.payload = json
        self.headers = headers
        assert timeout > 0
        return FakeResponse()


def test_llm_check_uses_go_authentication_session_and_json_schema() -> None:
    settings = Settings(
        assemblyai_api_key="assembly-secret",
        opencode_api_key="go-secret",
    )
    session = FakeSession()

    check_llm(settings, cast(requests.Session, session))

    assert session.url == (
        "https://opencode.ai/inference/go/openai/v1/chat/completions"
    )
    assert session.headers["authorization"] == "Bearer go-secret"
    assert session.headers["user-agent"] == USER_AGENT
    assert session.headers["x-opencode-session"].startswith("ses_")
    assert session.payload["model"] == "glm-5.3-flash"
    assert session.payload["temperature"] == 0
    assert session.payload["response_format"]["json_schema"]["strict"] is True
