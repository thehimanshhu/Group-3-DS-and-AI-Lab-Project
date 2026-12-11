"""Run explicit, billable AssemblyAI STT and OpenCode Go LLM checks."""

import json
import time
from typing import Any
from uuid import uuid4

import requests

from scam_call_analysis.config import Settings

SAMPLE_AUDIO_URL = "https://assemblyaiassets.com/audios/Customer%20Support.wav"
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 180
REQUEST_TIMEOUT_SECONDS = 30
USER_AGENT = "scam-call-analysis/0.1"


def response_json(response: requests.Response, provider: str) -> dict[str, Any]:
    """Return a JSON response or raise an error without exposing credentials."""

    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        detail = response.text[:500]
        raise RuntimeError(
            f"{provider} returned HTTP {response.status_code}: {detail}"
        ) from error
    return response.json()


def check_speech(settings: Settings, session: requests.Session) -> None:
    """Transcribe a public two-channel call with speaker labels enabled."""

    payload = {
        "audio_url": SAMPLE_AUDIO_URL,
        "speech_models": [settings.stt_model],
        "language_detection": True,
        "multichannel": True,
        "speaker_labels": True,
        "speaker_options": {"include_speaker_confidence": True},
    }
    created = response_json(
        session.post(
            f"{settings.stt_base_url}/v2/transcript",
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ),
        "AssemblyAI",
    )
    transcript_id = created["id"]
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS

    while True:
        transcript = response_json(
            session.get(
                f"{settings.stt_base_url}/v2/transcript/{transcript_id}",
                timeout=REQUEST_TIMEOUT_SECONDS,
            ),
            "AssemblyAI",
        )
        status = transcript.get("status")
        if status == "completed":
            utterances = transcript.get("utterances") or []
            if not utterances:
                raise RuntimeError("Speech check completed without speaker utterances")
            print(
                "Speech-to-text: OK "
                f"(transcript_id={transcript_id}, utterances={len(utterances)}, "
                f"model={settings.stt_model})"
            )
            return
        if status == "error":
            raise RuntimeError(
                f"Speech transcription failed: {transcript.get('error', 'unknown error')}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Speech transcription did not complete within {POLL_TIMEOUT_SECONDS} seconds"
            )
        time.sleep(POLL_INTERVAL_SECONDS)


def check_llm(settings: Settings, session: requests.Session) -> None:
    """Request a tiny strict JSON response from OpenCode Go."""

    payload = {
        "model": settings.llm_model,
        "messages": [
            {
                "role": "user",
                "content": "Return a successful connectivity status.",
            }
        ],
        "temperature": 0,
        "max_tokens": 512,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "connectivity_check",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["ok"]}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
            },
        },
    }
    result = response_json(
        session.post(
            f"{settings.llm_base_url}/chat/completions",
            json=payload,
            headers={
                "authorization": f"Bearer {settings.opencode_api_key}",
                "user-agent": USER_AGENT,
                "x-opencode-session": f"ses_{uuid4().hex}",
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        ),
        "OpenCode Go",
    )
    content = result["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    if parsed != {"status": "ok"}:
        raise RuntimeError(f"LLM returned an unexpected connectivity payload: {parsed}")
    request_id = result.get("request_id") or result.get("id") or "not provided"
    print(f"OpenCode Go LLM: OK (request_id={request_id}, model={settings.llm_model})")


def main() -> None:
    """Check both hosted services using their respective API keys."""

    try:
        settings = Settings.from_env()
        with requests.Session() as session:
            session.headers.update(
                {
                    "authorization": settings.assemblyai_api_key,
                    "content-type": "application/json",
                }
            )
            check_speech(settings, session)
            check_llm(settings, session)
    except (RuntimeError, TimeoutError, ValueError, requests.RequestException) as error:
        raise SystemExit(f"Connectivity check failed: {error}") from error


if __name__ == "__main__":
    main()
