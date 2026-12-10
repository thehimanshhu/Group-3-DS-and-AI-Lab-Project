"""Private, atomic JSON caching for hosted API responses."""

import json
import os
from pathlib import Path
import tempfile
from typing import Any


def load_json_object(cache_path: Path) -> dict[str, Any] | None:
    """Load a cached object, treating missing or invalid content as a miss."""

    if not cache_path.exists():
        return None
    try:
        response = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return response if isinstance(response, dict) else None


def save_json_object(cache_path: Path, response: dict[str, Any]) -> None:
    """Write a JSON object with owner-only permissions and atomic replacement."""

    cache_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(cache_path.parent, 0o700)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            os.chmod(temporary_path, 0o600)
            json.dump(response, temporary_file)
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
