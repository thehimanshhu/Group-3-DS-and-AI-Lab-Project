"""Streamlit interface for reviewing scam-call risk evidence."""

from dataclasses import dataclass, field
from html import escape
import hmac
import math
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
from typing import Any

import requests
import streamlit as st

from scam_call_analysis.analysis import analyze
from scam_call_analysis.config import Settings
from scam_call_analysis.indicators import INDICATOR_DESCRIPTIONS
from scam_call_analysis.schemas import AnalysisResult, Evidence, SpeakerTurn, Transcript
from scam_call_analysis.transcription import transcribe
from scam_call_analysis.voice_detection import (
    LIKELY_AI_GENERATED,
    VoiceClip,
    VoiceDetectionDailyLimit,
    VoiceDetectionError,
    plan_speaker_clips,
    predict_voice,
)

MAX_AUDIO_SECONDS = 300.0
SUPPORTED_UPLOAD_EXTENSIONS = {".wav", ".mp3"}
UPLOAD_DIRECTORY = Path(".cache/uploads")
FFPROBE_TIMEOUT_SECONDS = 10

PAGE_CSS = """
.block-container {
  max-width: 1120px;
}

.app-header {
  margin-bottom: 1.25rem;
}

main h1.app-title {
  color: #17222b;
  font-size: 2.35rem;
  font-weight: 600;
  letter-spacing: -0.035rem;
  line-height: 1.1;
  margin: 0;
}

.app-intro {
  color: #52606d;
  font-size: 1rem;
  line-height: 1.55;
  margin: 0.5rem 0 0;
}

.privacy-note {
  border-left: 3px solid #8aa4b8;
  color: #52606d;
  font-size: 0.9rem;
  line-height: 1.5;
  margin-top: 1rem;
  padding: 0.35rem 0 0.35rem 0.8rem;
}

.risk-panel {
  align-items: center;
  background: #ffffff;
  border: 1px solid #dde4e9;
  border-left: 6px solid #6b7c8a;
  border-radius: 8px;
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  justify-content: space-between;
  margin-bottom: 1rem;
  padding: 1rem 1.15rem;
}

.risk-panel.low { border-left-color: #16803c; }
.risk-panel.medium { border-left-color: #9a6700; }
.risk-panel.high { border-left-color: #b42318; }

.risk-title {
  color: #52606d;
  font-size: 0.86rem;
  font-weight: 600;
  margin: 0;
}

.risk-value {
  font-size: 1.7rem;
  font-weight: 650;
  line-height: 1.2;
  margin: 0.15rem 0 0;
}

.risk-value.low { color: #16803c; }
.risk-value.medium { color: #9a6700; }
.risk-value.high { color: #b42318; }

.risk-reason {
  color: #384450;
  flex: 1 1 22rem;
  font-size: 0.98rem;
  line-height: 1.55;
  margin: 0;
  max-width: 46rem;
}

main h2.section-title {
  color: #17222b;
  font-size: 1.05rem;
  font-weight: 650;
  margin: 0 0 0.65rem;
}

.evidence-item,
.transcript-line {
  background: #ffffff;
  border: 1px solid #e2e8ec;
  border-radius: 7px;
  margin-bottom: 0.65rem;
  padding: 0.75rem 0.85rem;
}

.evidence-item {
  border-left: 4px solid #b42318;
}

.evidence-meta,
.transcript-meta {
  color: #5b6a76;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.82rem;
  font-variant-numeric: tabular-nums;
  margin: 0 0 0.35rem;
}

.evidence-indicator {
  color: #17222b;
  font-weight: 620;
  margin: 0 0 0.25rem;
}

.evidence-quote,
.transcript-text {
  color: #253039;
  font-size: 0.95rem;
  line-height: 1.55;
  margin: 0;
  overflow-wrap: anywhere;
}

.transcript-line.suspicious {
  background: #fff5f4;
  border-color: #f0c8c3;
  border-left: 4px solid #b42318;
}

.empty-note {
  color: #66757f;
  font-size: 0.92rem;
  line-height: 1.5;
}

@media (max-width: 640px) {
  .risk-panel {
    align-items: flex-start;
    flex-direction: column;
  }
}
"""


def missing_api_keys() -> list[str]:
    """Return required API key variable names that are not set."""

    return [
        name
        for name in ("ASSEMBLYAI_API_KEY", "OPENCODE_API_KEY")
        if not os.environ.get(name, "").strip()
    ]


def password_matches(provided: str, expected: str) -> bool:
    """Return True only when a non-empty expected password matches."""

    return bool(expected) and hmac.compare_digest(provided, expected)


def render_password_gate() -> bool:
    """Block upload/analysis until APP_PASSWORD matches; open when unset."""

    expected = os.environ.get("APP_PASSWORD", "")
    if not expected:
        return True
    if st.session_state.get("password_authenticated"):
        return True
    entered = st.text_input("Password", type="password", key="app_password")
    if password_matches(entered or "", expected):
        st.session_state["password_authenticated"] = True
        return True
    if entered:
        st.error("Incorrect password.")
    return False


def upload_extension(file_name: str) -> str:
    """Return the normalized uploaded-file extension."""

    return Path(file_name).suffix.lower()


def audio_mime_type(file_name: str) -> str:
    """Return the browser MIME type for a supported upload."""

    extension = upload_extension(file_name)
    if extension == ".wav":
        return "audio/wav"
    if extension == ".mp3":
        return "audio/mpeg"
    raise ValueError("Upload must be a WAV or MP3 file")


def write_private_audio(audio: bytes, file_name: str) -> Path:
    """Write upload bytes to a short-lived owner-only file for the API pipeline."""

    extension = upload_extension(file_name)
    if extension not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise ValueError("Upload must be a WAV or MP3 file")
    if not audio:
        raise ValueError("Upload must not be empty")

    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(UPLOAD_DIRECTORY, 0o700)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix="upload-", suffix=extension, dir=UPLOAD_DIRECTORY
    )
    temporary_path = Path(temporary_name)
    os.chmod(temporary_path, 0o600)
    try:
        with os.fdopen(file_descriptor, "wb") as temporary_file:
            temporary_file.write(audio)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def probe_duration_seconds(audio_path: Path) -> float:
    """Read audio duration with ffprobe, rejecting unreadable media."""

    try:
        result = subprocess.run(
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
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT_SECONDS,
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
    try:
        duration = float(result.stdout.strip())
    except ValueError as error:
        raise RuntimeError("Could not read the uploaded audio duration") from error
    if not math.isfinite(duration) or duration < 0:
        raise RuntimeError("Could not read the uploaded audio duration")
    return duration


def ensure_short_call(audio_path: Path) -> None:
    """Reject audio longer than the prototype's five-minute limit."""

    duration = probe_duration_seconds(audio_path)
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(
            "This prototype accepts calls up to 5 minutes. "
            f"The uploaded file is {duration / 60:.1f} minutes long."
        )


def format_timestamp(milliseconds: int) -> str:
    """Format milliseconds as minutes:seconds."""

    total_seconds = milliseconds // 1000
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes:02d}:{seconds:02d}"


def evidence_turn_keys(evidence: list[Evidence]) -> set[tuple[str, int, int]]:
    """Return the transcript turn identities supported by verified evidence."""

    return {(item.speaker, item.start_ms, item.end_ms) for item in evidence}


def request_playback(milliseconds: int) -> None:
    """Start audio playback at an evidence timestamp on the next rerun."""

    st.session_state["playback_start_ms"] = milliseconds
    st.session_state["autoplay_requested"] = True


@dataclass
class AnalysisRequest:
    signature: tuple[str, str]
    _lock: Lock = field(default_factory=Lock, init=False)
    _outcome: tuple[Transcript, AnalysisResult] | str | None = field(
        default=None, init=False
    )

    def run(
        self, audio: bytes, file_name: str
    ) -> tuple[Transcript, AnalysisResult] | str:
        # A fast rerun can overlap the original run. Both use this request's outcome.
        with self._lock:
            if self._outcome is None:
                try:
                    self._outcome = analyze_upload(
                        audio, file_name, Settings.from_env()
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    self._outcome = f"Analysis failed: {error}"
            return self._outcome


def request_analysis(signature: tuple[str, str] | None) -> None:
    """Queue analysis for the recording associated with the clicked button."""

    if (
        signature is not None
        and signature == st.session_state.get("upload_signature")
        and st.session_state.get("analysis_result") is None
        and st.session_state.get("analysis_request") is None
    ):
        st.session_state.pop("analysis_error", None)
        st.session_state["analysis_request"] = AnalysisRequest(signature)


def reset_analysis() -> None:
    """Clear the current call result and playback selection."""

    for key in (
        "analysis_request",
        "analysis_error",
        "analysis_result",
        "transcript",
        "voice_detection_results",
        "voice_detection_daily_limit",
        "playback_start_ms",
        "autoplay_requested",
        "upload_signature",
        "uploaded_audio",
    ):
        st.session_state.pop(key, None)


def render_custom_styles() -> None:
    st.html(
        f"""
        <style>
        {PAGE_CSS}
        </style>
        """
    )


def render_header() -> None:
    st.markdown(
        """
        <header class="app-header">
          <h1 class="app-title">Scam Call Review</h1>
          <p class="app-intro">
            Upload a two-person English phone call to see a speaker-labelled
            transcript, a risk level, and the evidence behind it.
          </p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_upload() -> Any:
    return st.file_uploader(
        "Call recording",
        type=["wav", "mp3"],
        accept_multiple_files=False,
        key="audio_uploader",
    )


def render_privacy_note() -> None:
    st.markdown(
        """
        <footer class="privacy-note">
          Audio and transcript text are sent to AssemblyAI and OpenCode Go.
          Hosted responses, including transcript and analysis text, are cached
          in the owner-only .cache directory until you delete them.
          Use synthetic or consented recordings only.
        </footer>
        """,
        unsafe_allow_html=True,
    )


def render_risk(result: AnalysisResult) -> None:
    risk = result.risk_level.value.lower()
    st.markdown(
        f"""
        <section class="risk-panel {risk}">
          <div>
            <p class="risk-title">Scam risk</p>
            <p class="risk-value {risk}">{escape(result.risk_level.value)}</p>
          </div>
          <p class="risk-reason">{escape(result.reason)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_player(audio: bytes, file_name: str) -> None:
    playback_ms = st.session_state.get("playback_start_ms", 0)
    autoplay = st.session_state.pop("autoplay_requested", False)
    st.audio(
        audio,
        format=audio_mime_type(file_name),
        start_time=playback_ms / 1000,
        autoplay=autoplay,
        alt="Recording of the uploaded call",
    )


def render_evidence(result: AnalysisResult) -> None:
    st.markdown('<h2 class="section-title">Evidence</h2>', unsafe_allow_html=True)
    if not result.evidence:
        st.markdown(
            '<p class="empty-note">No verified suspicious moments were found.</p>',
            unsafe_allow_html=True,
        )
        return

    for index, item in enumerate(result.evidence):
        timestamp = format_timestamp(item.start_ms)
        st.button(
            f"{timestamp} · Speaker {item.speaker}",
            icon=":material/play_arrow:",
            type="tertiary",
            width="content",
            help=f"Play from {timestamp}",
            key=f"play-evidence-{index}",
            on_click=request_playback,
            args=(item.start_ms,),
        )
        st.markdown(
            f"""
            <article class="evidence-item">
              <p class="evidence-meta">
                {escape(format_timestamp(item.start_ms))} · Speaker {escape(item.speaker)}
              </p>
              <p class="evidence-indicator">
                {escape(INDICATOR_DESCRIPTIONS[item.indicator])}
              </p>
              <p class="evidence-quote">“{escape(item.quote)}”</p>
            </article>
            """,
            unsafe_allow_html=True,
        )


def render_transcript(transcript: Transcript, evidence: list[Evidence]) -> None:
    st.markdown('<h2 class="section-title">Transcript</h2>', unsafe_allow_html=True)
    highlighted = evidence_turn_keys(evidence)
    if not transcript.turns:
        st.markdown(
            '<p class="empty-note">No speech was detected in this recording.</p>',
            unsafe_allow_html=True,
        )
        return

    for turn in transcript.turns:
        suspicious = (turn.speaker, turn.start_ms, turn.end_ms) in highlighted
        css_class = "transcript-line suspicious" if suspicious else "transcript-line"
        render_turn(turn, css_class)


def render_turn(turn: SpeakerTurn, css_class: str) -> None:
    st.markdown(
        f"""
        <article class="{css_class}">
          <p class="transcript-meta">
            {escape(format_timestamp(turn.start_ms))} · Speaker {escape(turn.speaker)}
          </p>
          <p class="transcript-text">{escape(turn.text)}</p>
        </article>
        """,
        unsafe_allow_html=True,
    )


def render_speaker_voice_clip(
    speaker: str, clips: list[VoiceClip], status: str
) -> None:
    if clips:
        total_ms = sum(clip.end_ms - clip.start_ms for clip in clips)
        segment_word = "segment" if len(clips) == 1 else "segments"
        meta = (
            f"Speaker {escape(speaker)} · {len(clips)} {segment_word} · "
            f"{format_timestamp(total_ms)} total"
        )
    else:
        meta = f"Speaker {escape(speaker)}"
    css_class = "transcript-line"
    if status == LIKELY_AI_GENERATED:
        css_class += " suspicious"
    st.markdown(
        f"""
        <article class="{css_class}">
          <p class="transcript-meta">{meta}</p>
          <p class="transcript-text">{escape(status)}</p>
        </article>
        """,
        unsafe_allow_html=True,
    )


def render_voice_detection(
    transcript: Transcript, audio: bytes, file_name: str
) -> None:
    st.markdown('<h2 class="section-title">AI Detection</h2>', unsafe_allow_html=True)
    st.caption("Check voices sends one combined clip per speaker to the detector.")

    clips_by_speaker = plan_speaker_clips(transcript)
    results = st.session_state.setdefault("voice_detection_results", {})
    limit_reached = st.session_state.get("voice_detection_daily_limit", False)
    pending = [
        speaker
        for speaker, clips in clips_by_speaker.items()
        if clips and speaker not in results
    ]
    action = st.empty()
    check_pressed = action.button(
        "Check voices", key="check_voices", disabled=not pending or limit_reached
    )
    if not check_pressed and not results and pending and not limit_reached:
        return

    feedback = st.empty()
    if limit_reached:
        feedback.warning("The voice detector reached its daily limit.")

    rows = {}
    for speaker, clips in clips_by_speaker.items():
        row = st.empty()
        rows[speaker] = row
        if clips:
            status = results.get(
                speaker, "Waiting…" if check_pressed else "Not analyzed"
            )
        else:
            status = "Not analyzed · overlapping speech only"
        with row:
            render_speaker_voice_clip(speaker, clips, status)

    if not check_pressed or not pending or limit_reached:
        return

    try:
        audio_path = write_private_audio(audio, file_name)
    except (OSError, ValueError):
        feedback.error("Could not prepare the recording for voice detection.")
        return

    try:
        action.empty()
        settings = Settings.from_env(
            require_assemblyai_key=False, require_opencode_key=False
        )
        with (
            feedback,
            st.spinner("Checking voice clips…"),
            requests.Session() as session,
        ):
            for speaker in pending:
                clips = clips_by_speaker[speaker]
                try:
                    verdict = predict_voice(
                        session, settings.voice_predict_url, audio_path, clips
                    )
                except VoiceDetectionDailyLimit:
                    st.session_state["voice_detection_daily_limit"] = True
                    break
                except VoiceDetectionError as error:
                    verdict = f"Unavailable · {error}"
                results[speaker] = verdict
                with rows[speaker]:
                    render_speaker_voice_clip(speaker, clips, verdict)
    finally:
        audio_path.unlink(missing_ok=True)
    st.rerun()


def analyze_upload(
    audio: bytes,
    file_name: str,
    settings: Settings,
) -> tuple[Transcript, AnalysisResult]:
    """Run the existing pipelines against one in-memory upload."""

    temporary_path = write_private_audio(audio, file_name)
    try:
        ensure_short_call(temporary_path)
        transcript = transcribe(
            temporary_path,
            call_id=Path(file_name).stem,
            settings=settings,
        )
        result = analyze(transcript, settings=settings)
        return transcript, result
    finally:
        temporary_path.unlink(missing_ok=True)


def render_result(
    transcript: Transcript,
    result: AnalysisResult,
    audio: bytes,
    file_name: str,
) -> None:
    render_risk(result)
    evidence_column, transcript_column, voice_column = st.columns(
        [0.82, 1.18, 0.8], gap="medium", vertical_alignment="top"
    )
    with evidence_column:
        render_evidence(result)
    with transcript_column:
        render_transcript(transcript, result.evidence)
    with voice_column:
        render_voice_detection(transcript, audio, file_name)


def render() -> None:
    """Render the single-page review interface."""

    render_custom_styles()
    with st.container(width=1120):
        render_header()

        if not render_password_gate():
            return

        missing_keys = missing_api_keys()
        if missing_keys:
            st.warning(
                "Set the required API keys before analyzing a call: "
                + ", ".join(missing_keys)
                + ". Copy .env.example to the Git-ignored .env file, then run Streamlit "
                "with `uv run --env-file .env streamlit run "
                "src/scam_call_analysis/app.py`."
            )

        st.markdown("Upload a WAV or MP3 recording, up to 5 minutes.")
        # Single populated column: uploader and player stack as half-width rows.
        upload_column, _ = st.columns(2, gap="medium")
        with upload_column:
            uploaded = render_upload()

        signature = (uploaded.name, uploaded.file_id) if uploaded is not None else None
        if st.session_state.get("upload_signature") != signature:
            reset_analysis()
            if signature is not None:
                st.session_state["upload_signature"] = signature

        audio = b""
        if uploaded is not None:
            if "uploaded_audio" not in st.session_state:
                st.session_state["uploaded_audio"] = uploaded.read()
            audio = st.session_state["uploaded_audio"]
            if audio and upload_extension(uploaded.name) in SUPPORTED_UPLOAD_EXTENSIONS:
                with upload_column:
                    render_player(audio, uploaded.name)

        transcript = st.session_state.get("transcript")
        result = st.session_state.get("analysis_result")
        request: AnalysisRequest | None = st.session_state.get("analysis_request")
        if request is not None and request.signature != signature:
            request = None
        if result is not None:
            st.button("Start Over", type="primary", on_click=reset_analysis)
        else:
            st.button(
                "Analyze Call",
                key="analyze_call",
                type="primary",
                on_click=request_analysis,
                args=(signature,),
                disabled=bool(missing_keys) or uploaded is None or request is not None,
            )
        if error_message := st.session_state.get("analysis_error"):
            st.error(error_message)
        spinner_slot = st.empty()
        if uploaded is not None and transcript is not None and result is not None:
            render_result(transcript, result, audio, uploaded.name)

        render_privacy_note()

        if uploaded is None or request is None or missing_keys or result is not None:
            return
        try:
            with spinner_slot.container(), st.spinner("Analyzing call…"):
                outcome = request.run(audio, uploaded.name)
            if isinstance(outcome, str):
                st.session_state["analysis_error"] = outcome
            else:
                transcript, result = outcome
                st.session_state["transcript"] = transcript
                st.session_state["analysis_result"] = result
                st.session_state.setdefault("playback_start_ms", 0)
        finally:
            st.session_state.pop("analysis_request", None)
        st.rerun()


if __name__ == "__main__":
    st.set_page_config(
        page_title="Scam call review",
        page_icon=":material/phone_in_talk:",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    render()
