"""AssemblyAI transcription and word-level speaker-turn construction."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import requests

from scam_call_analysis.cache import load_json_object, save_json_object
from scam_call_analysis.config import Settings
from scam_call_analysis.schemas import SpeakerTurn, Transcript

SUPPORTED_EXTENSIONS = {".wav", ".mp3"}
CONFIDENCE_THRESHOLD = 0.8
REQUEST_TIMEOUT_SECONDS = 30
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 180
DEFAULT_CACHE_DIR = Path(".cache/assemblyai")


@dataclass(frozen=True)
class _Word:
    speaker: str
    text: str
    start_ms: int
    end_ms: int
    confidence: float | None
    speaker_confidence: float | None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _is_uncertain(confidence: float | None, speaker_confidence: float | None) -> bool:
    return any(
        value < CONFIDENCE_THRESHOLD
        for value in (confidence, speaker_confidence)
        if value is not None
    )


def _mark_overlaps(turns: list[SpeakerTurn]) -> None:
    for current, following in zip(turns, turns[1:]):
        if current.speaker != following.speaker and following.start_ms < current.end_ms:
            current.overlap = True
            following.overlap = True


def _word_turns(words: list[_Word]) -> list[SpeakerTurn]:
    groups: list[list[_Word]] = []
    for word in words:
        if not groups or groups[-1][-1].speaker != word.speaker:
            groups.append([word])
        else:
            groups[-1].append(word)

    turns = []
    for group in groups:
        confidences = [word.confidence for word in group if word.confidence is not None]
        speaker_confidences = [
            word.speaker_confidence
            for word in group
            if word.speaker_confidence is not None
        ]
        turns.append(
            SpeakerTurn(
                speaker=group[0].speaker,
                start_ms=group[0].start_ms,
                end_ms=max(word.end_ms for word in group),
                text=" ".join(word.text for word in group),
                confidence=_mean(confidences),
                speaker_confidence=_mean(speaker_confidences),
                uncertain=any(
                    _is_uncertain(word.confidence, word.speaker_confidence)
                    for word in group
                ),
            )
        )
    _mark_overlaps(turns)
    return turns


def build_turns(response: dict[str, Any]) -> list[SpeakerTurn]:
    """Build turns from word labels, falling back to provider utterances."""

    raw_words = response.get("words")
    if not raw_words:
        raw_words = [
            word
            for utterance in response.get("utterances") or []
            for word in utterance.get("words") or []
        ]
    if raw_words:
        words = [
            _Word(
                speaker=word["speaker"],
                text=word["text"],
                start_ms=word["start"],
                end_ms=word["end"],
                confidence=word.get("confidence"),
                speaker_confidence=word.get("speaker_confidence"),
            )
            for word in raw_words
        ]
        return _word_turns(words)

    turns = [
        SpeakerTurn(
            speaker=utterance["speaker"],
            start_ms=utterance["start"],
            end_ms=utterance["end"],
            text=utterance["text"],
            confidence=utterance.get("confidence"),
            speaker_confidence=utterance.get("speaker_confidence"),
            uncertain=_is_uncertain(
                utterance.get("confidence"), utterance.get("speaker_confidence")
            ),
        )
        for utterance in response.get("utterances") or []
    ]
    _mark_overlaps(turns)
    return turns


def _request_json(
    session: requests.Session,
    method: str,
    url: str,
    api_key: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Make one API request, retrying a transient failure once."""

    headers = {"authorization": api_key, **kwargs.pop("headers", {})}
    for attempt in range(2):
        try:
            response = session.request(
                method,
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
                **kwargs,
            )
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 0:
                continue
            raise

        if response.status_code < 400:
            return response.json()

        detail = response.text[:500]
        error = RuntimeError(
            f"AssemblyAI returned HTTP {response.status_code}: {detail}"
        )
        transient = response.status_code == 429 or response.status_code >= 500
        if not transient or attempt == 1:
            raise error

        retry_after = response.headers.get("Retry-After")
        time.sleep(float(retry_after) if retry_after else 1)

    raise AssertionError("unreachable")


def _cache_path(audio: bytes, settings: Settings, cache_dir: Path) -> Path:
    fingerprint = {
        "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "base_url": settings.stt_base_url,
        "model": settings.stt_model,
        "language": "en",
        "speakers": 2,
    }
    digest = hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True).encode()
    ).hexdigest()
    return cache_dir / f"{digest}.json"


def _to_transcript(
    response: dict[str, Any], call_id: str, settings: Settings
) -> Transcript:
    try:
        return Transcript(
            call_id=call_id,
            provider="assemblyai",
            model=response.get("speech_model_used") or settings.stt_model,
            duration_ms=round(response["audio_duration"] * 1000),
            turns=build_turns(response),
        )
    except KeyError as error:
        raise RuntimeError(
            f"AssemblyAI response is missing required field: {error.args[0]}"
        ) from error


def transcribe(
    audio_path: str | Path,
    *,
    call_id: str | None = None,
    settings: Settings | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    session: requests.Session | None = None,
) -> Transcript:
    """Transcribe a local WAV or MP3 into a normalized speaker-turn transcript."""

    path = Path(audio_path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("audio_path must be a WAV or MP3 file")
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio = path.read_bytes()
    if not audio:
        raise ValueError("audio_path must not be empty")

    settings = settings or Settings.from_env(require_opencode_key=False)
    resolved_call_id = call_id or path.stem
    cache_path = _cache_path(audio, settings, Path(cache_dir))
    response = load_json_object(cache_path) if use_cache else None

    if response is None:
        owns_session = session is None
        session = session or requests.Session()
        try:
            upload = _request_json(
                session,
                "POST",
                f"{settings.stt_base_url}/v2/upload",
                settings.assemblyai_api_key,
                data=audio,
                headers={"content-type": "application/octet-stream"},
            )
            created = _request_json(
                session,
                "POST",
                f"{settings.stt_base_url}/v2/transcript",
                settings.assemblyai_api_key,
                json={
                    "audio_url": upload["upload_url"],
                    "speech_models": [settings.stt_model],
                    "language_code": "en",
                    "speaker_labels": True,
                    # The API rejects speakers_expected combined with speaker_options.
                    "speaker_options": {
                        "min_speakers_expected": 2,
                        "max_speakers_expected": 2,
                        "include_speaker_confidence": True,
                    },
                },
            )
            deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
            while True:
                response = _request_json(
                    session,
                    "GET",
                    f"{settings.stt_base_url}/v2/transcript/{created['id']}",
                    settings.assemblyai_api_key,
                )
                if response.get("status") == "completed":
                    break
                if response.get("status") == "error":
                    raise RuntimeError(
                        "AssemblyAI transcription failed: "
                        f"{response.get('error', 'unknown error')}"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "AssemblyAI transcription did not complete within "
                        f"{POLL_TIMEOUT_SECONDS} seconds"
                    )
                time.sleep(POLL_INTERVAL_SECONDS)
            if use_cache:
                save_json_object(cache_path, response)
        finally:
            if owns_session:
                session.close()

    return _to_transcript(response, resolved_call_id, settings)
