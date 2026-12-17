"""Saaras batch transcription and speaker-turn construction."""

from datetime import timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from scam_call_analysis.cache import load_json_object, save_json_object
from scam_call_analysis.config import Settings
from scam_call_analysis.schemas import SpeakerTurn, Transcript

AUDIO_MIME_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg"}
FFPROBE_TIMEOUT_SECONDS = 10
MP3_DECODE_TIMEOUT_SECONDS = 30
MAX_TURN_OVERRUN_MS = 500
REQUEST_TIMEOUT_SECONDS = 30
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 180
POLL_TIMEOUT_MESSAGE = (
    f"Sarvam transcription did not complete within {POLL_TIMEOUT_SECONDS} seconds"
)
DEFAULT_CACHE_DIR = Path(".cache/sarvam/transcription")


def probe_duration_seconds(audio_path: Path) -> float:
    """Read the full recording duration, including any trailing silence."""

    if audio_path.suffix.lower() == ".mp3":
        return _decoded_mp3_duration(audio_path)
    output = _duration_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        FFPROBE_TIMEOUT_SECONDS,
    )
    try:
        duration = float(output.strip())
    except ValueError as error:
        raise RuntimeError("Could not read the uploaded audio duration") from error
    if not math.isfinite(duration) or duration < 0:
        raise RuntimeError("Could not read the uploaded audio duration")
    return duration


def _decoded_mp3_duration(audio_path: Path) -> float:
    # VBR MP3 headers can report an estimate. Count decoded samples without
    # keeping the decoded audio in memory.
    output = _duration_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-nostats",
            "-progress",
            "pipe:1",
            "-i",
            str(audio_path),
            "-map",
            "0:a:0",
            "-af",
            "asetpts=N/SR/TB",
            "-f",
            "null",
            "-",
        ],
        MP3_DECODE_TIMEOUT_SECONDS,
    )
    times = [
        line.partition("=")[2]
        for line in output.splitlines()
        if line.startswith("out_time_us=")
    ]
    if not times or not times[-1].isdecimal():
        raise RuntimeError("Could not read the uploaded audio duration")
    return int(times[-1]) / 1_000_000


def _duration_output(command: list[str], timeout: int) -> str:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "FFmpeg/ffprobe is required to check call length. Install FFmpeg, "
            "then try again."
        ) from error
    except subprocess.SubprocessError as error:
        raise RuntimeError("Could not read the uploaded audio duration") from error
    if result.returncode != 0:
        raise RuntimeError("Could not read the uploaded audio duration")
    return result.stdout


def _mark_overlaps(segments: list[tuple[float, float, SpeakerTurn]]) -> None:
    for index, (_, end, current) in enumerate(segments):
        for following_index in range(index + 1, len(segments)):
            following_start, _, following = segments[following_index]
            if following_start >= end:
                break
            if current.speaker != following.speaker:
                current.overlap = True
                following.overlap = True


def _build_turns(response: dict[str, Any], duration_ms: int) -> list[SpeakerTurn]:
    try:
        entries = response["diarized_transcript"]["entries"]
    except (KeyError, TypeError) as error:
        raise RuntimeError("Sarvam returned no diarized speaker segments") from error
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Sarvam returned no diarized speaker segments")

    # A rounded duration can extend past the last audio sample.
    safe_end_ms = duration_ms - 1
    segments = []
    try:
        for entry in entries:
            start = entry["start_time_seconds"]
            end = entry["end_time_seconds"]
            start_ms = _milliseconds(start)
            end_ms = _milliseconds(end)
            if (
                0 < end_ms - duration_ms <= MAX_TURN_OVERRUN_MS
                and start_ms < safe_end_ms
            ):
                end_ms = safe_end_ms
                end = end_ms / 1000
            turn = SpeakerTurn(
                speaker=entry["speaker_id"].strip(),
                text=entry["transcript"],
                start_ms=start_ms,
                end_ms=end_ms,
            )
            segments.append((start, end, turn))
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as error:
        raise RuntimeError(
            "Sarvam returned invalid speaker segments or timestamps"
        ) from error
    if len({turn.speaker for _, _, turn in segments}) != 2:
        raise RuntimeError("Expected exactly two speakers in the Sarvam transcript")
    segments.sort(key=lambda segment: segment[0])
    _mark_overlaps(segments)
    return [turn for _, _, turn in segments]


def _milliseconds(seconds: float) -> int:
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Timestamps must be finite and non-negative")
    return round(seconds * 1000)


def _retry_delay_seconds(retry_after: str | None) -> float:
    if not retry_after:
        return 1
    try:
        delay = float(retry_after)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(retry_after)
        except (ValueError, OverflowError):
            return 1
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0, retry_at.timestamp() - time.time())
    return delay if delay >= 0 else 1


def _request(
    session: requests.Session,
    method: str,
    url: str,
    *,
    deadline: float | None = None,
    **kwargs: Any,
) -> requests.Response:
    """Make a bounded request; retry a transient failure on a safe operation."""

    attempts = 1 if method == "POST" else 2
    for attempt in range(attempts):
        timeout = float(REQUEST_TIMEOUT_SECONDS)
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise TimeoutError(POLL_TIMEOUT_MESSAGE)
        try:
            response = session.request(
                method,
                url,
                timeout=timeout,
                allow_redirects=False,
                **kwargs,
            )
        except requests.RequestException as error:
            if attempt + 1 < attempts and isinstance(
                error, (requests.ConnectionError, requests.Timeout)
            ):
                continue
            raise RuntimeError(
                "Could not reach Sarvam transcription or storage"
            ) from error

        if 200 <= response.status_code < 300:
            return response

        http_error = RuntimeError(
            f"Sarvam transcription or storage returned HTTP {response.status_code}"
        )
        transient = response.status_code == 429 or response.status_code >= 500
        if not transient or attempt + 1 == attempts:
            raise http_error

        delay = _retry_delay_seconds(response.headers.get("Retry-After"))
        if deadline is not None and delay >= deadline - time.monotonic():
            raise TimeoutError(POLL_TIMEOUT_MESSAGE) from http_error
        if delay > REQUEST_TIMEOUT_SECONDS:
            raise http_error
        time.sleep(delay)

    raise AssertionError("unreachable")


def _request_json(
    session: requests.Session, method: str, url: str, **kwargs: Any
) -> dict[str, Any]:
    try:
        data = _request(session, method, url, **kwargs).json()
    except ValueError as error:
        raise RuntimeError("Sarvam transcription returned invalid JSON") from error
    if not isinstance(data, dict):
        raise RuntimeError("Sarvam transcription returned invalid JSON")
    return data


def _storage_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("Expected an HTTPS storage URL")
    return url


def _wait_for_output(
    session: requests.Session, job_url: str, headers: dict[str, str]
) -> str:
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while True:
        status = _request_json(
            session, "GET", f"{job_url}/status", headers=headers, deadline=deadline
        )
        state = status.get("job_state")
        if state == "Failed" or status.get("failed_files_count"):
            raise RuntimeError("Sarvam transcription job failed")
        if state == "Completed":
            return status["job_details"][0]["outputs"][0]["file_name"]
        if state not in ("Accepted", "Pending", "Running"):
            raise RuntimeError("Sarvam returned an unexpected transcription job status")
        time.sleep(min(POLL_INTERVAL_SECONDS, max(0, deadline - time.monotonic())))


def _run_batch(
    session: requests.Session,
    audio: bytes,
    suffix: str,
    settings: Settings,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    base_url = f"{settings.sarvam_base_url}/speech-to-text/job/v1"
    headers = {"api-subscription-key": settings.sarvam_api_key}
    file_name = f"call{suffix}"
    try:
        job = _request_json(
            session,
            "POST",
            base_url,
            headers=headers,
            json={"job_parameters": parameters},
        )
        job_id = job["job_id"]
        job_url = f"{base_url}/{quote(job_id, safe='')}"
        upload = _request_json(
            session,
            "POST",
            f"{base_url}/upload-files",
            headers=headers,
            json={"job_id": job_id, "files": [file_name]},
        )
        upload_url = _storage_url(upload["upload_urls"][file_name]["file_url"])
        upload_headers = {"content-type": AUDIO_MIME_TYPES[suffix]}
        if upload["storage_container_type"] in ("Azure", "Azure_V1"):
            upload_headers["x-ms-blob-type"] = "BlockBlob"
        # A caller-supplied API session may have credentials in its default headers.
        with requests.Session() as storage:
            _request(storage, "PUT", upload_url, data=audio, headers=upload_headers)
            _request(session, "POST", f"{job_url}/start", headers=headers)
            output_name = _wait_for_output(session, job_url, headers)
            download = _request_json(
                session,
                "POST",
                f"{base_url}/download-files",
                headers=headers,
                json={"job_id": job_id, "files": [output_name]},
            )
            download_url = _storage_url(
                download["download_urls"][output_name]["file_url"]
            )
            return _request_json(storage, "GET", download_url, headers={})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            "Sarvam returned invalid transcription batch details"
        ) from error


def _cache_path(
    audio: bytes, settings: Settings, parameters: dict[str, Any], cache_dir: Path
) -> Path:
    fingerprint = {
        "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "base_url": settings.sarvam_base_url,
        "parameters": parameters,
    }
    digest = hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True).encode()
    ).hexdigest()
    return cache_dir / f"{digest}.json"


def _to_transcript(
    response: dict[str, Any], call_id: str, settings: Settings, duration_ms: int
) -> Transcript:
    try:
        return Transcript(
            call_id=call_id,
            language=response.get("language_code"),
            provider="sarvam",
            model=settings.stt_model,
            duration_ms=duration_ms,
            turns=_build_turns(response, duration_ms),
        )
    except ValueError as error:
        raise RuntimeError(
            "Sarvam returned invalid transcript timing or language"
        ) from error


def transcribe(
    audio_path: str | Path,
    *,
    call_id: str | None = None,
    duration_ms: int | None = None,
    settings: Settings | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    session: requests.Session | None = None,
) -> Transcript:
    """Transcribe a local WAV or MP3 into a normalized speaker-turn transcript."""

    path = Path(audio_path)
    suffix = path.suffix.lower()
    if suffix not in AUDIO_MIME_TYPES:
        raise ValueError("audio_path must be a WAV or MP3 file")
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio = path.read_bytes()
    if not audio:
        raise ValueError("audio_path must not be empty")
    if duration_ms is None:
        duration_ms = _milliseconds(probe_duration_seconds(path))
    if duration_ms <= 0:
        raise ValueError("The recording must have a positive duration")

    settings = settings or Settings.from_env()
    resolved_call_id = call_id or path.stem
    parameters = {
        "model": settings.stt_model,
        "language_code": "unknown",
        "mode": "codemix",
        "with_diarization": True,
        "num_speakers": 2,
    }
    cache_path = _cache_path(audio, settings, parameters, Path(cache_dir))
    cached = load_json_object(cache_path) if use_cache else None
    if cached is not None:
        try:
            return _to_transcript(cached, resolved_call_id, settings, duration_ms)
        except RuntimeError:
            pass

    owns_session = session is None
    session = session or requests.Session()
    try:
        response = _run_batch(session, audio, suffix, settings, parameters)
    finally:
        if owns_session:
            session.close()

    transcript = _to_transcript(response, resolved_call_id, settings, duration_ms)
    if use_cache:
        save_json_object(cache_path, response)
    return transcript
