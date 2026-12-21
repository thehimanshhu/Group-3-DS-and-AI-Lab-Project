"""Combine diarized speech by speaker and request a verdict from the detector."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
import re
import subprocess
import wave

import requests

from scam_call_analysis.schemas import Transcript

CLIP_SAMPLE_RATE = 48_000
CLIP_SAMPLE_BYTES = 2
DETECTOR_CLIP_LIMIT_MS = 30_000
DETECTOR_TRIM_TARGET_MS = 25_000
FFMPEG_TIMEOUT_SECONDS = 15
PREDICT_TIMEOUT_SECONDS = (5, 90)
LIKELY_AI_GENERATED = "Likely AI-Generated"
VERDICT_LABELS = {
    "likely real": "Likely Real",
    "uncertain": "Uncertain",
    "likely AI-generated": LIKELY_AI_GENERATED,
}


class VoiceDetectionError(RuntimeError):
    """An individual clip could not be prepared or scored."""


class VoiceDetectionDailyLimit(VoiceDetectionError):
    """The service will not score more clips today."""


@dataclass(frozen=True)
class VoiceClip:
    speaker: str
    start_ms: int
    end_ms: int
    skip_reason: str | None = None


def plan_speaker_clips(transcript: Transcript) -> dict[str, list[VoiceClip]]:
    """Group every non-overlapping turn by speaker, in first-appearance order."""

    clips_by_speaker: dict[str, list[VoiceClip]] = {}
    for turn in transcript.turns:
        clips = clips_by_speaker.setdefault(turn.speaker, [])
        if turn.overlap:
            continue
        clips.append(VoiceClip(turn.speaker, turn.start_ms, turn.end_ms))
    return clips_by_speaker


def _extract_pcm(audio_path: Path, clip: VoiceClip) -> bytes:
    """Return the clip's raw mono 48 kHz PCM samples, with no WAV header."""

    duration_ms = clip.end_ms - clip.start_ms
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-ss",
                f"{clip.start_ms / 1000:.3f}",
                "-f",
                audio_path.suffix.lower().removeprefix("."),
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-t",
                f"{duration_ms / 1000:.3f}",
                "-ac",
                "1",
                "-ar",
                str(CLIP_SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=True,
        )
    except FileNotFoundError as error:
        raise VoiceDetectionError("FFmpeg is required") from error
    except (OSError, subprocess.SubprocessError) as error:
        raise VoiceDetectionError("could not extract audio") from error

    expected_bytes = duration_ms * CLIP_SAMPLE_RATE * CLIP_SAMPLE_BYTES // 1_000
    if len(result.stdout) != expected_bytes:
        raise VoiceDetectionError("could not extract the full clip")
    return result.stdout


def _wav_bytes(pcm: bytes) -> bytes:
    """Wrap raw mono 48 kHz PCM in a WAV header with the actual frame count."""

    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(CLIP_SAMPLE_BYTES)
        wav.setframerate(CLIP_SAMPLE_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def extract_voice_clip(audio_path: Path, clip: VoiceClip) -> bytes:
    """Return one clip as an in-memory WAV."""

    return _wav_bytes(_extract_pcm(audio_path, clip))


def extract_speaker_clip(audio_path: Path, clips: Sequence[VoiceClip]) -> bytes:
    """Return one speaker's segments joined back-to-back as a single WAV."""

    if not clips:
        raise VoiceDetectionError("no eligible clips for speaker")
    pcm = b"".join(_extract_pcm(audio_path, clip) for clip in clips)
    return _wav_bytes(pcm)


def _limit_detector_clips(clips: Sequence[VoiceClip]) -> Sequence[VoiceClip]:
    if sum(clip.end_ms - clip.start_ms for clip in clips) < DETECTOR_CLIP_LIMIT_MS:
        return clips

    limited = []
    remaining_ms = DETECTOR_TRIM_TARGET_MS
    for clip in clips:
        duration_ms = clip.end_ms - clip.start_ms
        if duration_ms >= remaining_ms:
            limited.append(replace(clip, end_ms=clip.start_ms + remaining_ms))
            break
        limited.append(clip)
        remaining_ms -= duration_ms
    return limited


def _detector_error_message(response: requests.Response) -> str:
    fallback = f"detector returned HTTP {response.status_code}"
    if response.status_code not in (413, 422):
        return fallback
    try:
        error = response.json()
    except ValueError:
        return fallback
    if not isinstance(error, dict) or error.get("error") not in (
        "file_too_large",
        "clip_too_short",
        "clip_too_long",
        "no_speech",
    ):
        return fallback
    message = error.get("message")
    return message if isinstance(message, str) and message.strip() else fallback


def predict_voice(
    session: requests.Session,
    predict_url: str,
    audio_path: Path,
    clips: Sequence[VoiceClip],
) -> str:
    """Send one speaker's combined clip to the detector; return its verdict."""

    if not clips:
        raise VoiceDetectionError("no eligible clips for speaker")
    safe_speaker = re.sub(r"[^A-Za-z0-9_-]+", "_", clips[0].speaker).strip("_")
    filename = f"speaker_{safe_speaker or 'speaker'}.wav"
    wav = extract_speaker_clip(audio_path, _limit_detector_clips(clips))
    try:
        response = session.post(
            predict_url,
            files={"file": (filename, wav, "audio/wav")},
            timeout=PREDICT_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
        if response.status_code == 429:
            raise VoiceDetectionDailyLimit
        if response.status_code != 200:
            raise VoiceDetectionError(_detector_error_message(response))
        payload = response.json()
    except requests.RequestException as error:
        raise VoiceDetectionError("detector request failed") from error

    verdict = payload.get("verdict") if isinstance(payload, dict) else None
    if not isinstance(verdict, str) or verdict not in VERDICT_LABELS:
        raise VoiceDetectionError("invalid detector verdict")
    return VERDICT_LABELS[verdict]
