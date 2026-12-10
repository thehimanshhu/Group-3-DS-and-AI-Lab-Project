from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import stat
import threading
from typing import Any

import pytest
import requests

from scam_call_analysis.cache import load_json_object, save_json_object
from scam_call_analysis.config import Settings
from scam_call_analysis.transcription import build_turns, transcribe


class FakeResponse:
    def __init__(
        self,
        payload: dict[str, Any],
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.text = str(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.closed = False

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self) -> None:
        self.closed = True


def settings() -> Settings:
    return Settings(
        assemblyai_api_key="assembly-secret",
        opencode_api_key="",
    )


def completed_response() -> dict[str, Any]:
    return {
        "id": "transcript-id",
        "status": "completed",
        "speech_model_used": "assemblyai-stt-3-7",
        "audio_duration": 4,
        "words": [
            {
                "speaker": "A",
                "text": "Hello",
                "start": 0,
                "end": 500,
                "confidence": 0.95,
                "speaker_confidence": 0.9,
            },
            {
                "speaker": "A",
                "text": "there.",
                "start": 500,
                "end": 1000,
                "confidence": 0.9,
                "speaker_confidence": 0.95,
            },
            {
                "speaker": "B",
                "text": "Hi.",
                "start": 900,
                "end": 1400,
                "confidence": 0.92,
                "speaker_confidence": 0.7,
            },
            {
                "speaker": "A",
                "text": "How",
                "start": 1400,
                "end": 1900,
                "confidence": 0.95,
                "speaker_confidence": 0.94,
            },
            {
                "speaker": "A",
                "text": "are",
                "start": 1900,
                "end": 2400,
                "confidence": 0.96,
                "speaker_confidence": 0.93,
            },
            {
                "speaker": "A",
                "text": "you?",
                "start": 2400,
                "end": 3000,
                "confidence": 0.75,
                "speaker_confidence": 0.92,
            },
        ],
    }


def successful_responses() -> list[Any]:
    return [
        FakeResponse({"upload_url": "https://upload.example/audio"}),
        FakeResponse({"id": "transcript-id", "status": "queued"}),
        FakeResponse({"id": "transcript-id", "status": "processing"}),
        FakeResponse(completed_response()),
    ]


def test_transcribe_uploads_polls_and_builds_word_level_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio-bytes")
    session = FakeSession(successful_responses())
    monkeypatch.setattr("scam_call_analysis.transcription.time.sleep", lambda _: None)

    transcript = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=tmp_path / "cache",
        session=session,
    )

    assert len(session.calls) == 4
    upload_call, submit_call, _, _ = session.calls
    assert upload_call[2]["data"] == b"audio-bytes"
    assert upload_call[2]["headers"]["authorization"] == "assembly-secret"
    assert submit_call[2]["json"]["language_code"] == "en"
    assert "speakers_expected" not in submit_call[2]["json"]
    assert submit_call[2]["json"]["speaker_options"] == {
        "min_speakers_expected": 2,
        "max_speakers_expected": 2,
        "include_speaker_confidence": True,
    }

    assert transcript.call_id == "call"
    assert transcript.duration_ms == 4000
    assert transcript.model == "assemblyai-stt-3-7"
    assert len(transcript.turns) == 3
    first, second, third = transcript.turns
    assert (first.speaker, first.text, first.start_ms, first.end_ms) == (
        "A",
        "Hello there.",
        0,
        1000,
    )
    assert first.confidence == pytest.approx(0.925)
    assert first.overlap is True
    assert second.text == "Hi."
    assert second.uncertain is True
    assert second.overlap is True
    assert third.text == "How are you?"
    assert third.uncertain is True


def test_cached_transcript_makes_no_api_calls(tmp_path: Path) -> None:
    audio_path = tmp_path / "call.mp3"
    audio_path.write_bytes(b"audio-bytes")
    cache_dir = tmp_path / "cache"
    first_session = FakeSession(successful_responses())

    first = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=cache_dir,
        session=first_session,
    )
    second_session = FakeSession([])
    second = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=cache_dir,
        session=second_session,
    )

    assert second.model_dump() == first.model_dump()
    assert second_session.calls == []


def test_transient_connection_failure_is_retried_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio-bytes")
    session = FakeSession(
        [
            requests.ConnectionError("temporary"),
            *successful_responses()[:2],
            FakeResponse(completed_response()),
        ]
    )
    monkeypatch.setattr("scam_call_analysis.transcription.time.sleep", lambda _: None)

    transcript = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=tmp_path / "cache",
        session=session,
    )

    assert transcript.call_id == "call"
    assert len(session.calls) == 4


def test_permanent_api_error_is_not_retried(tmp_path: Path) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio-bytes")
    session = FakeSession([FakeResponse({"error": "bad request"}, status_code=400)])

    with pytest.raises(RuntimeError, match="HTTP 400"):
        transcribe(
            audio_path,
            settings=settings(),
            cache_dir=tmp_path / "cache",
            session=session,
        )

    assert len(session.calls) == 1


def test_transcription_error_status_is_reported(tmp_path: Path) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio-bytes")
    session = FakeSession(
        [
            FakeResponse({"upload_url": "https://upload.example/audio"}),
            FakeResponse({"id": "transcript-id"}),
            FakeResponse({"status": "error", "error": "cannot transcribe"}),
        ]
    )

    with pytest.raises(RuntimeError, match="cannot transcribe"):
        transcribe(
            audio_path,
            settings=settings(),
            cache_dir=tmp_path / "cache",
            session=session,
        )


def test_missing_response_field_is_reported(tmp_path: Path) -> None:
    audio_path = tmp_path / "call.wav"
    audio_path.write_bytes(b"audio-bytes")
    response = completed_response()
    del response["audio_duration"]
    session = FakeSession(
        [
            FakeResponse({"upload_url": "https://upload.example/audio"}),
            FakeResponse({"id": "transcript-id"}),
            FakeResponse(response),
        ]
    )

    with pytest.raises(RuntimeError, match="audio_duration"):
        transcribe(
            audio_path,
            settings=settings(),
            cache_dir=tmp_path / "cache",
            session=session,
        )


def test_utterance_words_are_used_when_top_level_words_are_missing() -> None:
    turns = build_turns(
        {
            "utterances": [
                {
                    "speaker": "A",
                    "text": "Hello. Hi.",
                    "start": 0,
                    "end": 1000,
                    "words": [
                        {"speaker": "A", "text": "Hello.", "start": 0, "end": 400},
                        {"speaker": "B", "text": "Hi.", "start": 500, "end": 1000},
                    ],
                }
            ]
        }
    )

    assert [(turn.speaker, turn.text) for turn in turns] == [
        ("A", "Hello."),
        ("B", "Hi."),
    ]


def test_utterance_fallback_marks_low_confidence() -> None:
    turns = build_turns(
        {
            "utterances": [
                {
                    "speaker": "A",
                    "text": "Uncertain text",
                    "start": 0,
                    "end": 1000,
                    "confidence": 0.5,
                }
            ]
        }
    )

    assert len(turns) == 1
    assert turns[0].uncertain is True


@pytest.mark.parametrize("contents", ["[]", "not json"])
def test_invalid_cache_content_is_a_cache_miss(tmp_path: Path, contents: str) -> None:
    cache_path = tmp_path / "response.json"
    cache_path.write_text(contents)

    assert load_json_object(cache_path) is None


def test_cache_writes_are_private_and_concurrent_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_path = tmp_path / "private" / "response.json"
    barrier = threading.Barrier(2)
    original_dump = json.dump

    def synchronized_dump(response: dict[str, Any], file: Any) -> None:
        barrier.wait(timeout=5)
        original_dump(response, file)

    monkeypatch.setattr("scam_call_analysis.cache.json.dump", synchronized_dump)
    payloads = [{"id": "first"}, {"id": "second"}]

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(
            executor.map(
                lambda payload: save_json_object(cache_path, payload), payloads
            )
        )

    assert json.loads(cache_path.read_text()) in payloads
    assert stat.S_IMODE(cache_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(cache_path.parent.stat().st_mode) == 0o700
    assert list(cache_path.parent.glob("*.tmp")) == []


def test_rejects_unsupported_and_empty_audio(tmp_path: Path) -> None:
    unsupported = tmp_path / "call.txt"
    unsupported.write_text("not audio")
    with pytest.raises(ValueError, match="WAV or MP3"):
        transcribe(unsupported, settings=settings(), session=FakeSession([]))

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="must not be empty"):
        transcribe(empty, settings=settings(), session=FakeSession([]))
