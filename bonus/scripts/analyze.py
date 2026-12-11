"""Analyze a transcript JSON file or a local WAV/MP3 recording."""

import argparse
import json
from pathlib import Path

import requests

from scam_call_analysis.analysis import analyze
from scam_call_analysis.config import Settings
from scam_call_analysis.schemas import Transcript
from scam_call_analysis.transcription import transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="Transcript JSON, WAV, or MP3")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    parser.add_argument(
        "--no-cache", action="store_true", help="Do not read or write hosted API caches"
    )
    args = parser.parse_args()

    try:
        is_transcript = args.input_path.suffix.lower() == ".json"
        settings = Settings.from_env(
            require_assemblyai_key=not is_transcript,
            require_opencode_key=True,
        )
        if is_transcript:
            transcript = Transcript.model_validate(
                json.loads(args.input_path.read_text())
            )
        else:
            transcript = transcribe(
                args.input_path,
                settings=settings,
                use_cache=not args.no_cache,
            )
        result = analyze(
            transcript,
            settings=settings,
            use_cache=not args.no_cache,
        )
        output = result.model_dump_json(indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output)
    except (
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
        requests.RequestException,
    ) as error:
        raise SystemExit(f"Analysis failed: {error}") from error

    if args.output:
        print(f"Analysis written to {args.output}")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
