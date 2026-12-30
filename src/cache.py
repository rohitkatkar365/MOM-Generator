"""Local cache of finished work, so the same recording is never processed twice.

Transcription, clean-up and minutes are slow on free API tiers. Results are stored as JSON
under data/cache (git-ignored, owner-only permissions), keyed by the hash of the uploaded
file plus the settings used. "Delete this meeting's data" removes them. Set
CACHE_RESULTS=0 to keep nothing on disk.
"""
import json
import logging
import os
import re

from .config import settings
from .transcript import Segment

log = logging.getLogger("ramsetu")
_KEY = re.compile(r"^[A-Za-z0-9_]{1,80}$")


def _path(key: str) -> str | None:
    if not settings.cache_results or not _KEY.match(key or ""):
        return None
    return os.path.join(settings.cache_dir, key + ".json")


def load(key: str):
    path = _path(key)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def save(key: str, value) -> None:
    path = _path(key)
    if not path:
        return
    try:
        os.makedirs(settings.cache_dir, mode=0o700, exist_ok=True)
        temporary = path + ".tmp"
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w",
                  encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False)
        os.replace(temporary, path)
    except OSError as exc:
        log.warning("cache write failed: %s", type(exc).__name__)


def delete_prefix(prefix: str) -> int:
    """Remove every cached file whose key starts with `prefix`. Returns how many."""
    if not _KEY.match(prefix or "") or not os.path.isdir(settings.cache_dir):
        return 0
    removed = 0
    for name in os.listdir(settings.cache_dir):
        if name.startswith(prefix) and name.endswith(".json"):
            try:
                os.remove(os.path.join(settings.cache_dir, name))
                removed += 1
            except OSError:
                pass
    return removed


def segments_to_json(segments: list[Segment]) -> list[dict]:
    return [{"speaker": s.speaker, "text": s.text, "start": s.start, "quality": s.quality}
            for s in segments]


def segments_from_json(items) -> list[Segment]:
    """Rebuild segments from cached JSON, validating shape (a cache file is still input)."""
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            out.append(Segment(str(item.get("speaker", "")), item["text"],
                               float(item.get("start", 0.0)),
                               "low" if item.get("quality") == "low" else "ok"))
    return out
