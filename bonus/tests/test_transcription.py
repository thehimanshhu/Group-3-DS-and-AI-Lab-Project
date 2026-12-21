from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
import json
from pathlib import Path
import stat
import subprocess
import threading
from typing import Any
import wave

import pytest
import requests

from scam_call_analysis.cache import load_json_object, save_json_object
from scam_call_analysis.config import Settings
from scam_call_analysis.transcription import transcribe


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

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@pytest.fixture
def mock_batch(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[Any]], FakeSession]:
    def create_sessions(responses: list[Any]) -> FakeSession:
        provider = FakeSession(responses)
        storage = FakeSession([])
        storage.responses = provider.responses
        storage.calls = provider.calls
        monkeypatch.setattr(requests, "Session", lambda: storage)
        return provider

    return create_sessions


def settings() -> Settings:
    return Settings(sarvam_api_key="sarvam-test-key")


@pytest.fixture
def audio_path(tmp_path: Path) -> Path:
    path = tmp_path / "call.wav"
    with wave.open(str(path), "wb") as recording:
        recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x00" * 8000 * 4)
    return path


def completed_response() -> dict[str, Any]:
    return {
        "language_code": "ta-IN",
        "diarized_transcript": {
            "entries": [
                {
                    "speaker_id": "0",
                    "transcript": "வணக்கம், this is your bank.",
                    "start_time_seconds": 0.0,
                    "end_time_seconds": 1.0,
                },
                {
                    "speaker_id": "1",
                    "transcript": "யார் பேசுறது?",
                    "start_time_seconds": 0.9,
                    "end_time_seconds": 1.4,
                },
                {
                    "speaker_id": "0",
                    "transcript": "OTP இப்போ சொல்லுங்க.",
                    "start_time_seconds": 1.4,
                    "end_time_seconds": 3.0,
                },
            ]
        },
    }


def successful_responses(
    *, running: bool = False, file_name: str = "call.wav"
) -> list[Any]:
    responses = [
        FakeResponse({"job_id": "job-1", "job_state": "Accepted"}, 202),
        FakeResponse(
            {
                "storage_container_type": "Azure_V1",
                "upload_urls": {
                    file_name: {"file_url": "https://storage.example/audio"}
                },
            }
        ),
        FakeResponse({}, 201),
        FakeResponse({"job_state": "Pending"}),
        FakeResponse(
            {
                "job_state": "Completed",
                "job_details": [
                    {"state": "Success", "outputs": [{"file_name": "0.json"}]}
                ],
            }
        ),
        FakeResponse(
            {
                "download_urls": {
                    "0.json": {"file_url": "https://storage.example/output"}
                }
            }
        ),
        FakeResponse(completed_response()),
    ]
    if running:
        responses.insert(4, FakeResponse({"job_state": "Running"}))
    return responses


def test_transcribe_preserves_switches_and_speaker_turns(
    audio_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_batch: Callable[[list[Any]], FakeSession],
) -> None:
    session = mock_batch(successful_responses(running=True))
    monkeypatch.setattr("scam_call_analysis.transcription.time.sleep", lambda _: None)

    transcript = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=tmp_path / "cache",
        session=session,
    )

    assert len(session.calls) == 8
    create, _, upload, _, _, _, download_urls, download = session.calls
    assert create[1] == "https://api.sarvam.ai/speech-to-text/job/v1"
    assert create[2]["headers"]["api-subscription-key"] == "sarvam-test-key"
    assert create[2]["json"]["job_parameters"] == {
        "model": "saaras:v4",
        "language_code": "unknown",
        "mode": "codemix",
        "with_diarization": True,
        "num_speakers": 2,
    }
    assert upload[:2] == ("PUT", "https://storage.example/audio")
    assert upload[2]["data"] == audio_path.read_bytes()
    assert upload[2]["headers"] == {
        "content-type": "audio/wav",
        "x-ms-blob-type": "BlockBlob",
    }
    assert download_urls[2]["json"]["files"] == ["0.json"]
    assert download[:2] == ("GET", "https://storage.example/output")
    assert "api-subscription-key" not in download[2]["headers"]

    assert transcript.call_id == "call"
    assert transcript.duration_ms == 4000
    assert transcript.provider == "sarvam"
    assert transcript.model == "saaras:v4"
    assert transcript.language == "ta-IN"
    assert len(transcript.turns) == 3
    first, second, third = transcript.turns
    assert (first.speaker, first.text, first.start_ms, first.end_ms) == (
        "0",
        "வணக்கம், this is your bank.",
        0,
        1000,
    )
    assert first.confidence is None
    assert first.overlap is True
    assert second.speaker == "1"
    assert second.overlap is True
    assert third.speaker == first.speaker
    assert third.text == "OTP இப்போ சொல்லுங்க."
    assert third.overlap is False


def test_mp3_duration_keeps_late_speech_and_trailing_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "call.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=r=16000:a=0.6:duration=3:seed=42",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=19",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=7",
            "-filter_complex",
            "[0:a][1:a][2:a][3:a]concat=n=4:v=0:a=1",
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            "-write_xing",
            "0",
            str(audio_path),
        ],
        check=True,
    )
    responses = successful_responses(file_name="call.mp3")
    result = completed_response()
    result["diarized_transcript"]["entries"][-1].update(
        start_time_seconds=22, end_time_seconds=23
    )
    responses[-1] = FakeResponse(result)
    monkeypatch.setattr(
        requests.Session, "send", lambda *_args, **_kwargs: responses.pop(0)
    )

    transcript = transcribe(audio_path, settings=settings(), use_cache=False)

    assert transcript.turns[-1].end_ms == 23_000
    assert 30_000 <= transcript.duration_ms < 30_200


def test_presigned_storage_requests_do_not_inherit_sarvam_credentials(
    audio_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = iter(successful_responses())
    sent = []

    def send(session, request, **kwargs):
        sent.append(request)
        return next(responses)

    monkeypatch.setattr(requests.Session, "send", send)
    with requests.Session() as session:
        session.headers["api-subscription-key"] = "session-test-key"
        session.headers["Authorization"] = "Bearer storage-should-not-get-this"
        transcribe(audio_path, settings=settings(), use_cache=False, session=session)

    storage = [
        request
        for request in sent
        if request.url.startswith("https://storage.example/")
    ]
    assert [request.method for request in storage] == ["PUT", "GET"]
    assert all("api-subscription-key" not in request.headers for request in storage)
    assert all("Authorization" not in request.headers for request in storage)


def test_overlap_survives_rounding_to_the_same_millisecond(
    audio_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = successful_responses()
    result = completed_response()
    entries = result["diarized_transcript"]["entries"]
    entries[0]["end_time_seconds"] = 1.0004
    entries[1]["start_time_seconds"] = 0.9996
    responses[-1] = FakeResponse(result)
    monkeypatch.setattr(
        requests.Session, "send", lambda *_args, **_kwargs: responses.pop(0)
    )

    transcript = transcribe(audio_path, settings=settings(), use_cache=False)

    first, second, third = transcript.turns
    assert first.end_ms == second.start_ms == 1000
    assert (first.overlap, second.overlap, third.overlap) == (True, True, False)


def test_transcribe_clamps_a_500_ms_overrun_and_keeps_the_turn(
    audio_path: Path, mock_batch: Callable[[list[Any]], FakeSession]
) -> None:
    response = completed_response()
    last_entry = response["diarized_transcript"]["entries"][-1]
    last_entry["end_time_seconds"] = 4.5
    session = mock_batch([*successful_responses()[:-1], FakeResponse(response)])

    transcript = transcribe(
        audio_path, settings=settings(), use_cache=False, session=session
    )

    assert transcript.duration_ms == 4000
    assert len(transcript.turns) == 3
    last_turn = transcript.turns[-1]
    assert last_turn.speaker == last_entry["speaker_id"]
    assert last_turn.text == last_entry["transcript"]
    assert (last_turn.start_ms, last_turn.end_ms) == (1400, 3999)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (1.4, 4.501),  # More than 500 ms past the end.
        (4.0, 4.126),  # The turn starts at the end of the recording.
        (3.999, 4.126),  # Clamping would leave no positive duration.
    ],
)
def test_transcribe_rejects_overruns_that_cannot_be_clamped(
    audio_path: Path,
    mock_batch: Callable[[list[Any]], FakeSession],
    start: float,
    end: float,
) -> None:
    response = completed_response()
    response["diarized_transcript"]["entries"][-1].update(
        start_time_seconds=start, end_time_seconds=end
    )
    session = mock_batch([*successful_responses()[:-1], FakeResponse(response)])

    with pytest.raises(RuntimeError, match="invalid transcript timing"):
        transcribe(audio_path, settings=settings(), use_cache=False, session=session)


def test_cached_transcript_makes_no_api_calls(
    audio_path: Path, tmp_path: Path, mock_batch: Callable[[list[Any]], FakeSession]
) -> None:
    cache_dir = tmp_path / "cache"
    first_session = mock_batch(successful_responses())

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
    audio_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_batch: Callable[[list[Any]], FakeSession],
) -> None:
    responses = successful_responses()
    responses.insert(4, requests.ConnectionError("temporary"))
    session = mock_batch(responses)
    monkeypatch.setattr("scam_call_analysis.transcription.time.sleep", lambda _: None)

    transcript = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=tmp_path / "cache",
        session=session,
    )

    assert transcript.call_id == "call"
    assert len(session.calls) == 8
    assert session.calls[4][:2] == session.calls[5][:2]


def test_retry_after_http_date_is_honored(
    audio_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_batch: Callable[[list[Any]], FakeSession],
) -> None:
    responses = successful_responses()
    responses.insert(
        4, FakeResponse({}, 503, {"Retry-After": formatdate(1_004, usegmt=True)})
    )
    session = mock_batch(responses)
    waits = []
    monkeypatch.setattr("scam_call_analysis.transcription.time.time", lambda: 1_000)
    monkeypatch.setattr("scam_call_analysis.transcription.time.sleep", waits.append)

    result = transcribe(
        audio_path,
        duration_ms=4000,
        settings=settings(),
        use_cache=False,
        session=session,
    )

    assert result.call_id == "call"
    assert waits == [4]
    assert len(session.calls) == 8


def test_retry_after_does_not_outlast_the_poll_deadline(
    audio_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_batch: Callable[[list[Any]], FakeSession],
) -> None:
    session = mock_batch(
        [
            *successful_responses()[:4],
            FakeResponse({}, 503, {"Retry-After": "3600"}),
        ]
    )
    waits = []
    monkeypatch.setattr("scam_call_analysis.transcription.time.sleep", waits.append)

    with pytest.raises(TimeoutError, match="transcription did not complete"):
        transcribe(
            audio_path,
            duration_ms=4000,
            settings=settings(),
            use_cache=False,
            session=session,
        )

    assert waits == []
    assert len(session.calls) == 5


@pytest.mark.parametrize("status", [400, 503])
def test_batch_creation_is_not_retried(audio_path: Path, status: int) -> None:
    session = FakeSession([FakeResponse({"error": "failed"}, status_code=status)])

    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        transcribe(audio_path, settings=settings(), use_cache=False, session=session)

    assert len(session.calls) == 1


def test_transcription_error_status_is_reported(
    audio_path: Path, mock_batch: Callable[[list[Any]], FakeSession]
) -> None:
    session = mock_batch(
        [
            *successful_responses()[:4],
            FakeResponse({"job_state": "Failed", "error_message": "cannot transcribe"}),
        ]
    )

    with pytest.raises(RuntimeError, match="transcription job failed"):
        transcribe(audio_path, settings=settings(), use_cache=False, session=session)


def test_missing_speaker_labels_are_reported(
    audio_path: Path, tmp_path: Path, mock_batch: Callable[[list[Any]], FakeSession]
) -> None:
    response = completed_response()
    del response["diarized_transcript"]
    session = mock_batch([*successful_responses()[:-1], FakeResponse(response)])

    with pytest.raises(RuntimeError, match="no diarized speaker segments"):
        transcribe(
            audio_path,
            settings=settings(),
            cache_dir=tmp_path / "cache",
            session=session,
        )

    assert not list((tmp_path / "cache").glob("*.json"))


def test_invalid_cached_transcript_is_refetched(
    audio_path: Path, tmp_path: Path, mock_batch: Callable[[list[Any]], FakeSession]
) -> None:
    cache_dir = tmp_path / "cache"
    responses = successful_responses()
    first = transcribe(
        audio_path,
        settings=settings(),
        cache_dir=cache_dir,
        session=mock_batch(responses),
    )
    (cache_path,) = cache_dir.glob("*.json")
    invalid = completed_response()
    invalid["diarized_transcript"]["entries"][-1]["end_time_seconds"] = 5.0
    save_json_object(cache_path, invalid)

    session = mock_batch(responses)
    result = transcribe(
        audio_path, settings=settings(), cache_dir=cache_dir, session=session
    )

    assert len(session.calls) == 7
    assert result == first
    assert load_json_object(cache_path) == completed_response()


def test_transcription_flags_overlap_across_nonadjacent_segments(
    audio_path: Path, mock_batch: Callable[[list[Any]], FakeSession]
) -> None:
    response = completed_response()
    entries = response["diarized_transcript"]["entries"]
    entries[0]["end_time_seconds"] = 2
    entries[2]["start_time_seconds"] = 1.5
    entries.append(
        {
            "speaker_id": "1",
            "transcript": "No.",
            "start_time_seconds": 1.9,
            "end_time_seconds": 2.5,
        }
    )
    entries.reverse()
    session = mock_batch([*successful_responses()[:-1], FakeResponse(response)])

    transcript = transcribe(
        audio_path, settings=settings(), use_cache=False, session=session
    )

    assert [turn.start_ms for turn in transcript.turns] == [0, 900, 1500, 1900]
    assert all(turn.overlap for turn in transcript.turns)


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
