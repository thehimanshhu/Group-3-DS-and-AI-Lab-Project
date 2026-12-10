"""Transcribe a local WAV or MP3 into speaker-labelled JSON."""

import argparse
from pathlib import Path

import requests

from scam_call_analysis.config import Settings
from scam_call_analysis.transcription import transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_path", type=Path)
    parser.add_argument("--call-id", help="Defaults to the audio filename stem")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    parser.add_argument(
        "--no-cache", action="store_true", help="Do not read or write cached responses"
    )
    args = parser.parse_args()

    try:
        transcript = transcribe(
            args.audio_path,
            call_id=args.call_id,
            settings=Settings.from_env(require_opencode_key=False),
            use_cache=not args.no_cache,
        )
        output = transcript.model_dump_json(indent=2) + "\n"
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
        raise SystemExit(f"Transcription failed: {error}") from error

    if args.output:
        print(f"Transcript written to {args.output}")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
