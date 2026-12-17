"""Evaluate the recorded benchmark through the bonus app's hosted pipeline."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any
import unicodedata

import requests
from pydantic import ValidationError

from evaluation_report import write_report
from scam_call_analysis.analysis import SYSTEM_PROMPT, analyze
from scam_call_analysis.cache import load_json_object, save_json_object
from scam_call_analysis.config import Settings
from scam_call_analysis.schemas import Transcript
from scam_call_analysis.transcription import (
    AUDIO_MIME_TYPES,
    probe_duration_seconds,
    transcribe,
)
from scam_call_analysis.voice_detection import (
    VoiceDetectionDailyLimit,
    VoiceDetectionError,
    plan_speaker_clips,
    predict_voice,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evaluation/recordings.csv"
LANGUAGES = ("en", "hi", "ta", "te")
CASE_IDS = tuple(f"EV-{kind}{number:02d}" for kind in "SG" for number in range(1, 6))
PILOT = {("en", "EV-S01"), ("en", "EV-G01")}
ROLES = ("caller", "recipient")
PIPELINE_ERRORS = (OSError, ValueError, RuntimeError, requests.RequestException)


@dataclass(frozen=True)
class Case:
    row: dict[str, str]
    audio: Path
    sha256: str
    duration_ms: int
    script_turns: list[tuple[str, str]]
    voice_setup: str

    @property
    def call_id(self) -> str:
        return f"call-{self.sha256[:12]}"

    @property
    def key(self) -> tuple[str, str]:
        return self.row["language"], self.row["case_id"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def case_key(value: str) -> tuple[str, str]:
    language, _, case_id = value.partition(":")
    key = language.lower(), case_id.upper()
    if key[0] not in LANGUAGES or key[1] not in CASE_IDS:
        raise argparse.ArgumentTypeError(
            "expected a language and case ID, e.g. en:EV-G04"
        )
    return key


def read_cases(selected_keys: set[tuple[str, str]] | None = None) -> list[Case]:
    """Validate the case matrix and record the confirmed voice setup of each clip."""
    cases = []
    scripts: dict[Path, dict[str, str]] = {}
    with MANIFEST.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            language, case_id = row["language"], row["case_id"]
            if selected_keys is not None and (language, case_id) not in selected_keys:
                continue
            audio = ROOT / row["audio_path"]
            script = ROOT / row["script_path"]
            source_risk = (
                ("scam", "High") if case_id.startswith("EV-S") else ("genuine", "Low")
            )
            if (
                audio.parent != ROOT / "evaluation/audio"
                or audio.suffix.lower() not in AUDIO_MIME_TYPES
                or script
                != ROOT / f"evaluation/conversations/conversations_{language}.md"
                or (row["expected_intent"], row["expected_risk"]) != source_risk
            ):
                raise ValueError(f"Inconsistent reference row: {language} {case_id}")
            if script not in scripts:
                parts = re.split(
                    r"^### (EV-[SG]\d{2}) — [^\n]+\n",
                    script.read_text(encoding="utf-8"),
                    flags=re.M,
                )
                scripts[script] = dict(zip(parts[1::2], parts[2::2]))
            turns = re.findall(
                r"^(Caller|Recipient): (.+)$",
                scripts[script].get(case_id, ""),
                flags=re.M,
            )
            if {role for role, _ in turns} != {"Caller", "Recipient"}:
                raise ValueError(f"Missing two-speaker script for {language} {case_id}")
            duration = probe_duration_seconds(audio)
            if not 0 < duration <= 300:
                raise ValueError(
                    f"Recording must be between 0 and 300 seconds: {audio.name}"
                )
            # The recorded Tamil and Telugu calls use two AI voices, even where
            # the original recording plan in the script heading says otherwise.
            voice_setup = "AI-AI" if language in ("ta", "te") else row["voice_setup"]
            if voice_setup not in ("AI-AI", "AI-Human", "Human-Human"):
                raise ValueError(f"Unknown voice setup for {language} {case_id}")
            cases.append(
                Case(
                    row,
                    audio,
                    digest(audio),
                    round(duration * 1000),
                    turns,
                    voice_setup,
                )
            )
    expected = (
        selected_keys
        if selected_keys is not None
        else {(language, case_id) for language in LANGUAGES for case_id in CASE_IDS}
    )
    if len(cases) != len(expected) or {case.key for case in cases} != expected:
        raise ValueError(
            "Expected one recording for every requested language and case ID"
        )
    if len({case.call_id for case in cases}) != len(cases):
        raise ValueError("The evaluation contains duplicate audio or neutral IDs")
    return cases


def checkpoint(path: Path) -> dict[str, Any]:
    data = load_json_object(path)
    if data is None and path.exists():
        raise ValueError(f"Invalid checkpoint: {path}")
    return data or {}


class SpendLimit(RuntimeError):
    """Another request would exceed the conservative spend estimate."""


class EvaluationSession(requests.Session):
    """Pace batch requests and reserve spend before billable requests are sent."""

    def __init__(
        self, ledger_path: Path, settings: Settings, budget_paise: int
    ) -> None:
        super().__init__()
        self.ledger_path = ledger_path
        self.ledger = checkpoint(ledger_path)
        self.budget_paise = budget_paise
        self.batch_url = f"{settings.sarvam_base_url}/speech-to-text/job/v1"
        self.analysis_url = f"{settings.sarvam_base_url}/v2/chat/completions"
        self.last_batch = float("-inf")
        self.duration_ms = 0

    def reserve(self, stage: str, paise: int) -> None:
        reserved = self.ledger.get("reserved_paise", 0) + paise
        if reserved > self.budget_paise:
            raise SpendLimit(
                "Paused: the next request would exceed the local spend cap estimate."
            )
        self.ledger["reserved_paise"] = reserved
        self.ledger[stage] = self.ledger.get(stage, 0) + 1
        save_json_object(self.ledger_path, self.ledger)

    def request(
        self, method: str, url: str | bytes, *args: Any, **kwargs: Any
    ) -> requests.Response:
        address = url.decode() if isinstance(url, bytes) else url
        if address == self.batch_url or address.startswith(f"{self.batch_url}/"):
            # Published Pay as you go batch limit: 20 requests/minute.
            time.sleep(max(0, 3.15 - (time.monotonic() - self.last_batch)))
            if method == "POST" and address.endswith("/start"):
                # ₹0.59/minute rounded to seconds, with room for language
                # detection (10%), tax, and price/rounding variance (25%).
                amount = math.ceil(
                    math.ceil(self.duration_ms / 1000) * 59 * 1.10 * 1.25 / 60
                )
                self.reserve("transcription_starts", amount)
            self.last_batch = time.monotonic()
        elif address == self.analysis_url and method == "POST":
            payload = kwargs["json"]
            # Conservative token allowance: wire bytes plus framing overhead,
            # and all allowed output tokens at ₹10/₹25 per million tokens.
            input_allowance = len(json.dumps(payload).encode("utf-8")) + 2048
            amount = math.ceil(
                (input_allowance * 1000 + payload["max_tokens"] * 2500)
                * 1.25
                / 1_000_000
            )
            self.reserve("analysis_attempts", amount)
        return super().request(method, url, *args, **kwargs)


def normalized(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFC", text).casefold()
        if unicodedata.category(char)[0] in "LMN"
    )


def match_speakers(case: Case, transcript: Transcript) -> dict[str, str]:
    """Match diarized turns to scripted roles without using the analyzer's role labels."""
    speakers = sorted({turn.speaker for turn in transcript.turns})
    if len(speakers) != 2:
        return {}
    references = [(role.lower(), normalized(text)) for role, text in case.script_turns]
    support: Counter[tuple[str, str]] = Counter()
    for turn in transcript.turns:
        text = normalized(turn.text)
        if len(text) < 24:
            continue
        scores = dict.fromkeys(ROLES, 0.0)
        for role, reference in references:
            similarity = SequenceMatcher(None, reference, text, autojunk=False).ratio()
            scores[role] = max(scores[role], similarity)
        caller_score, recipient_score = scores["caller"], scores["recipient"]
        if (
            max(caller_score, recipient_score) >= 0.65
            and abs(caller_score - recipient_score) >= 0.12
        ):
            role = "caller" if caller_score > recipient_score else "recipient"
            support[turn.speaker, role] += len(text)
    for caller, recipient in (speakers, speakers[::-1]):
        if support[caller, "caller"] >= max(
            30, 2 * support[caller, "recipient"]
        ) and support[recipient, "recipient"] >= max(
            30, 2 * support[recipient, "caller"]
        ):
            return {"caller": caller, "recipient": recipient}
    return {}


def script_tokens(turns: list[str]) -> list[str]:
    return [token for word in " ".join(turns).split() if (token := normalized(word))]


def audit_assignments(cases: list[Case], calls: dict[str, dict[str, Any]]) -> list[str]:
    """Flag a much closer script match without silently changing the reference."""
    references = {
        case.key: script_tokens([text for _, text in case.script_turns])
        for case in cases
    }
    flagged = []
    for case in cases:
        record = calls[case.call_id]
        if "transcript" not in record:
            continue
        tokens = script_tokens([turn["text"] for turn in record["transcript"]["turns"]])
        matches = {
            case_id: SequenceMatcher(None, text, tokens, autojunk=False).ratio()
            for (lang, case_id), text in references.items()
            if lang == case.key[0]
        }
        closest = max(matches, key=matches.__getitem__)
        expected = matches[case.key[1]]
        review = (
            closest != case.key[1]
            and matches[closest] >= 0.55
            and matches[closest] - expected >= 0.18
        )
        record["script_match"] = {
            "expected_similarity": round(expected, 3),
            "closest_case": closest,
            "closest_similarity": round(matches[closest], 3),
            "needs_review": review,
        }
        if review:
            flagged.append(
                f"{case.audio.name} (assigned {case.key[1]}, closer to {closest})"
            )
    return flagged


def run_risk(
    cases: list[Case],
    calls: dict[str, dict[str, Any]],
    directory: Path,
    settings: Settings,
    budget_paise: int,
) -> str | None:
    with EvaluationSession(directory / "spend.json", settings, budget_paise) as session:
        for case in cases:
            record = calls[case.call_id]
            path = directory / "calls" / f"{case.call_id}.json"
            if "analysis" in record or "risk_error" in record:
                continue
            print(f"{case.audio.name}: risk and evidence", flush=True)
            stage = "transcription"
            try:
                if "transcript" in record:
                    transcript = Transcript.model_validate(record["transcript"])
                else:
                    session.duration_ms = case.duration_ms
                    transcript = transcribe(
                        case.audio,
                        call_id=case.call_id,
                        duration_ms=case.duration_ms,
                        settings=settings,
                        use_cache=False,
                        session=session,
                    )
                    record["transcript"] = transcript.model_dump(mode="json")
                    record["script_speakers"] = match_speakers(case, transcript)
                    record["script_case"] = case.key[1]
                    save_json_object(path, record)
                stage = "analysis"
                result = analyze(
                    transcript, settings=settings, use_cache=False, session=session
                )
                record["analysis"] = result.model_dump(mode="json")
                print(
                    f"  {result.risk_level}: {len(result.evidence)} verified evidence items",
                    flush=True,
                )
            except SpendLimit as error:
                return str(error)
            except PIPELINE_ERRORS as error:
                lines = str(error).splitlines()
                message = lines[0] if lines else type(error).__name__
                if isinstance(error.__cause__, ValidationError):
                    details = "; ".join(
                        item["msg"] for item in error.__cause__.errors()
                    )
                    message = f"{message}: {details}"
                record["risk_error"] = f"{stage}: {message}".replace(
                    settings.sarvam_api_key, "[redacted]"
                )
                print(f"  {record['risk_error']}", flush=True)
                if re.search(r"HTTP (?:401|402|403)\b", record["risk_error"]):
                    save_json_object(path, record)
                    return f"Paused on a provider access error ({stage})."
            save_json_object(path, record)
    return None


def run_voices(
    cases: list[Case],
    calls: dict[str, dict[str, Any]],
    directory: Path,
    settings: Settings,
) -> str | None:
    with requests.Session() as session:
        for case in cases:
            record = calls[case.call_id]
            if "analysis" not in record:
                continue  # The app offers voice checks only after a risk result.
            path = directory / "calls" / f"{case.call_id}.json"
            voices = record.setdefault("voices", {})
            transcript = Transcript.model_validate(record["transcript"])
            for speaker, clips in plan_speaker_clips(transcript).items():
                if speaker in voices:
                    continue
                try:
                    verdict = predict_voice(
                        session, settings.voice_predict_url, case.audio, clips
                    )
                    voices[speaker] = {"verdict": verdict}
                except VoiceDetectionDailyLimit:
                    return "Voice pass paused: the detector returned its daily quota response."
                except (VoiceDetectionError, ValueError) as error:
                    voices[speaker] = {"error": str(error)}
                save_json_object(path, record)
                print(
                    f"{case.audio.name}: speaker {speaker} {voices[speaker]}",
                    flush=True,
                )
    return None


def run_metadata(cases: list[Case], settings: Settings) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    return {
        "revision": revision,
        "stt_model": settings.stt_model,
        "analysis_model": settings.llm_model,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "voice_detector": settings.voice_predict_url,
        "manifest_sha256": digest(MANIFEST),
        "scripts": {
            path: digest(ROOT / path)
            for path in sorted({case.row["script_path"] for case in cases})
        },
        "audio": {case.row["audio_path"]: case.sha256 for case in cases},
        "voice_setups": {case.call_id: case.voice_setup for case in cases},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id", default="baseline", help="Name under .cache/evaluation/"
    )
    parser.add_argument(
        "--stage", choices=("all", "risk", "voice", "report"), default="all"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--pilot", action="store_true", help="Process only English EV-S01 and EV-G01"
    )
    selection.add_argument(
        "--case",
        action="append",
        type=case_key,
        metavar="LANG:CASE",
        help="Evaluate and report on this case only; repeat to select more",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all inputs without network calls",
    )
    parser.add_argument(
        "--budget-inr", type=Decimal, help="Approved cumulative Sarvam spend cap"
    )
    args = parser.parse_args()
    risk_requested = args.stage in ("all", "risk") and not args.dry_run
    voice_requested = args.stage in ("all", "voice") and not args.dry_run
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("--run-id must use only letters, numbers, underscores, or hyphens")
    if risk_requested and (
        args.budget_inr is None
        or not args.budget_inr.is_finite()
        or args.budget_inr < Decimal("0.01")
    ):
        parser.error("the live risk pass requires a positive --budget-inr")

    try:
        cases = read_cases(set(args.case) if args.case else None)
        speaker_counts = Counter(
            source for case in cases for source in case.voice_setup.split("-")
        )
        print(
            f"{len(cases)} recordings, {sum(case.duration_ms for case in cases) / 60_000:.1f} minutes; "
            f"{speaker_counts['AI']} AI and {speaker_counts['Human']} human speaker instances.",
            flush=True,
        )
        if args.case:
            print(
                "Selected: " + ", ".join(case.audio.name for case in cases), flush=True
            )
        if args.dry_run:
            return
        settings = Settings.from_env(require_sarvam_key=risk_requested)
        if risk_requested and settings.sarvam_base_url != Settings.sarvam_base_url:
            raise ValueError(
                "Budget estimates apply only to the approved Sarvam endpoint"
            )
        if voice_requested and settings.voice_predict_url != Settings.voice_predict_url:
            raise ValueError("Voice checks require the approved project endpoint")
        directory = ROOT / ".cache/evaluation" / args.run_id
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(directory, 0o700)
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata_path = directory / "run.json"
            current = run_metadata(cases, settings)
            metadata = checkpoint(metadata_path)
            if metadata:
                previous = metadata["inputs"]
                # Calls and paid checkpoints are keyed by audio content. A
                # rename can change the paths without changing the experiment.
                if sorted(previous["audio"].values()) != sorted(
                    current["audio"].values()
                ) or any(
                    previous[key] != value
                    for key, value in current.items()
                    if key not in ("audio", "manifest_sha256")
                ):
                    raise ValueError(
                        "Run audio, scripts, or model configuration changed; choose a new --run-id"
                    )
                if previous != current:
                    metadata.setdefault("previous_manifest_sha256", []).append(
                        previous["manifest_sha256"]
                    )
                    metadata["inputs"] = current
                    save_json_object(metadata_path, metadata)
            else:
                metadata = {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "inputs": current,
                }
                save_json_object(metadata_path, metadata)
            calls = {
                case.call_id: checkpoint(directory / "calls" / f"{case.call_id}.json")
                for case in cases
            }
            for case in cases:
                record = calls[case.call_id]
                if "transcript" in record and record.get("script_case") != case.key[1]:
                    transcript = Transcript.model_validate(record["transcript"])
                    record["script_speakers"] = match_speakers(case, transcript)
                    record["script_case"] = case.key[1]
                    save_json_object(
                        directory / "calls" / f"{case.call_id}.json", record
                    )
            selected = [case for case in cases if not args.pilot or case.key in PILOT]
            notes = []
            if risk_requested and args.budget_inr is not None:
                status = run_risk(
                    selected, calls, directory, settings, int(args.budget_inr * 100)
                )
                if status:
                    notes.append(status)
            if voice_requested:
                status = run_voices(selected, calls, directory, settings)
                if status:
                    notes.append(status)
            flagged = audit_assignments(cases, calls)
            if flagged:
                notes.append(
                    "Reference assignments need review: " + "; ".join(flagged) + "."
                )
            spend = checkpoint(directory / "spend.json")
            write_report(directory, cases, calls, metadata, spend, notes)
            for note in notes:
                print(note, flush=True)
            print(f"Report: {directory / 'report.md'}", flush=True)
    except (*PIPELINE_ERRORS, KeyError, InvalidOperation) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error


if __name__ == "__main__":
    main()
