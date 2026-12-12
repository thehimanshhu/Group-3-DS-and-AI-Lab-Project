# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "edge-tts",
# ]
# ///

"""Generate an MP3 from text using Microsoft Edge neural TTS."""

import argparse
from pathlib import Path

import edge_tts

DEFAULT_VOICE = "en-US-AriaNeural"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output.mp3"),
        help="MP3 file to write (default: output.mp3)",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help=f"English neural voice (default: {DEFAULT_VOICE})",
    )
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("text must not be empty")

    try:
        edge_tts.Communicate(args.text, args.voice).save_sync(args.output)
    except Exception as error:
        raise SystemExit(f"TTS failed: {error}") from error

    print(f"Audio written to {args.output}")


if __name__ == "__main__":
    main()
