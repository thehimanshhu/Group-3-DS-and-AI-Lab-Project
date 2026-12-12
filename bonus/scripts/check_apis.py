"""Run a billable Sarvam check with the example transcript or a supplied call."""

import argparse
from pathlib import Path

import requests

from scam_call_analysis.analysis import analyze
from scam_call_analysis.config import Settings
from scam_call_analysis.schemas import Transcript
from scam_call_analysis.transcription import transcribe

EXAMPLE_TRANSCRIPT = Path(__file__).resolve().parents[1] / "examples/transcript.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_path",
        nargs="?",
        type=Path,
        help="Synthetic or consented two-person WAV/MP3 to check both APIs",
    )
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
        with requests.Session() as session:
            if args.audio_path is not None:
                transcript = transcribe(
                    args.audio_path, settings=settings, use_cache=False, session=session
                )
                print(f"Speech-to-text: OK (model={transcript.model})")
            else:
                transcript = Transcript.model_validate_json(
                    EXAMPLE_TRANSCRIPT.read_text(encoding="utf-8")
                )
            result = analyze(
                transcript, settings=settings, use_cache=False, session=session
            )
            print(f"Scam analysis: OK (model={result.model})")
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Connectivity check failed: {error}") from error


if __name__ == "__main__":
    main()
