"""Clip diarized speech and request a verdict from the voice detector."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import subprocess
import wave

import requests

from scam_call_analysis.schemas import Transcript

MIN_CLIP_MS = 4_000
MAX_CLIP_MS = 30_000
CLIP_SAMPLE_RATE = 48_000
CLIP_SAMPLE_BYTES = 2
FFMPEG_TIMEOUT_SECONDS = 15
PREDICT_TIMEOUT_SECONDS = (5, 90)
VERDICT_LABELS = {
    "likely real": "Likely real",
    "uncertain": "Uncertain",
    "likely AI-generated": "Likely AI-generated",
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


def plan_voice_clips(transcript: Transcript) -> list[VoiceClip]:
    """Use whole turns where possible, and split long turns without short tails."""

    clips = []
    for turn in transcript.turns:
        duration_ms = turn.end_ms - turn.start_ms
        if turn.overlap:
            clips.append(
                VoiceClip(
                    turn.speaker, turn.start_ms, turn.end_ms, "overlapping speech"
                )
            )
        elif duration_ms < MIN_CLIP_MS:
            clips.append(
                VoiceClip(turn.speaker, turn.start_ms, turn.end_ms, "under 4 seconds")
            )
        else:
            part_count = (duration_ms + MAX_CLIP_MS - 1) // MAX_CLIP_MS
            for part in range(part_count):
                start_ms = turn.start_ms + duration_ms * part // part_count
                end_ms = turn.start_ms + duration_ms * (part + 1) // part_count
                clips.append(VoiceClip(turn.speaker, start_ms, end_ms))
    return clips


def extract_voice_clip(audio_path: Path, clip: VoiceClip) -> bytes:
    """Return an in-memory WAV with a header containing the actual frame count."""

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

    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(CLIP_SAMPLE_BYTES)
        wav.setframerate(CLIP_SAMPLE_RATE)
        wav.writeframes(result.stdout)
    return buffer.getvalue()


def predict_voice(
    session: requests.Session, predict_url: str, audio_path: Path, clip: VoiceClip
) -> str:
    """Send one clip to the detector and return its display verdict."""

    wav = extract_voice_clip(audio_path, clip)
    try:
        response = session.post(
            predict_url,
            files={"file": ("clip.wav", wav, "audio/wav")},
            timeout=PREDICT_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
        if response.status_code == 429:
            raise VoiceDetectionDailyLimit
        if response.status_code != 200:
            raise VoiceDetectionError(f"detector returned HTTP {response.status_code}")
        payload = response.json()
    except requests.RequestException as error:
        raise VoiceDetectionError("detector request failed") from error

    verdict = payload.get("verdict") if isinstance(payload, dict) else None
    if not isinstance(verdict, str) or verdict not in VERDICT_LABELS:
        raise VoiceDetectionError("invalid detector verdict")
    return VERDICT_LABELS[verdict]
