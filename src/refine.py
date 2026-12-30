"""Turn raw speech-recognition output into one clean English transcript.

Whisper output for noisy or mixed-language meetings is unreliable and differs from run to
run. For such audio the recording is transcribed more than once (different language
settings); here the LLM reads those versions side by side, a short time window at a time, and
writes what was said in faithful English. Anything it cannot make out must be marked
[unclear] instead of guessed. Timestamps are kept.
"""
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event

from pydantic import BaseModel, Field

from .config import settings
from .llm import LLMConfigError, invoke_patiently
from .prompts import REFINE_PROMPT
from .transcript import Segment
from .visuals import screen_context

log = logging.getLogger("ramsetu")
UNCLEAR = "[unclear]"
_ONLY_UNCLEAR = re.compile(r"^[\s\W]*(\[unclear\][\s\W]*)+$", re.IGNORECASE)


class RefineError(Exception):
    """Raised with a message that is safe to show to the user."""


class Line(BaseModel):
    second: int = Field(description="Start time of the utterance in seconds, taken from the input")
    text: str = Field(description="Faithful English rendering, or [unclear]")


class Lines(BaseModel):
    lines: list[Line]


def is_unclear(text: str) -> bool:
    return bool(_ONLY_UNCLEAR.match(text or ""))


def clean_terms(terms: str) -> str:
    """User-supplied names/terms: keep it short and free of markup or instructions."""
    terms = re.sub(r"[^\w\s,.&/()'+@-]", " ", terms or "", flags=re.UNICODE)
    return " ".join(terms.split())[:700]


def windows(versions: list[list[Segment]], seconds: int, max_chars: int):
    """Yield (start, end, [lines of version 1, lines of version 2, ...]) in time order.

    A window closes after `seconds`, or earlier when its text would exceed `max_chars`.
    """
    events = sorted(((seg.start, index, seg) for index, version in enumerate(versions)
                     for seg in version), key=lambda e: (e[0], e[1]))
    if not events:
        return
    start, size = events[0][0], 0
    current = [[] for _ in versions]
    for when, index, seg in events:
        if any(current) and (when - start >= seconds or size + len(seg.text) > max_chars):
            yield start, when, current
            start, size, current = when, 0, [[] for _ in versions]
        current[index].append(seg)
        size += len(seg.text)
    yield start, events[-1][0] + 30, current


def _render(versions: list[list[Segment]]) -> str:
    blocks = []
    for number, version in enumerate(versions, 1):
        lines = "\n".join(f"[{int(seg.start)}] {seg.text}" for seg in version) or "(nothing recognised)"
        blocks.append(f"<version_{number}>\n{lines}\n</version_{number}>")
    return "\n".join(blocks)


def _context(window: list[list[Segment]] | None) -> str:
    """The last few raw lines of the previous window, for continuity. Raw recogniser text is
    known before any request is made, which is what lets the windows run in parallel."""
    if not window:
        return "(start of the meeting)"
    longest = max(window, key=lambda version: sum(len(seg.text) for seg in version))
    return "\n".join(seg.text[:300] for seg in longest[-3:]) or "(nothing recognised)"


def _refine_window(chain, number: int, start: float, end: float, window, previous, known: str,
                   stop: Event, screen: str = "(nothing)") -> list[Segment]:
    """Clean up one time window. Returns its lines in time order."""
    result = None
    for attempt in (1, 2):
        if stop.is_set():                               # another window already failed
            raise RefineError("Clean-up stopped.")
        try:
            result = invoke_patiently(chain, {"versions": _render(window), "terms": known,
                                              "count": len(window), "context": _context(previous),
                                              "screen": screen},
                                      waits=12)
            break
        except LLMConfigError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            log.warning("refine window %d attempt %d failed: %s %s",
                        number, attempt, type(exc).__name__, status or "")
            if status in (413, 429) and attempt == 2:
                raise RefineError("The model's rate limit was reached while cleaning the "
                                  "transcript. Wait a minute and try again.") from None
    if result is None:
        raise RefineError("The transcript could not be cleaned up. Try again, or turn off "
                          "the clean-up option.")
    lines = []
    for line in result.lines:                           # model output is untrusted: validate
        text = " ".join(str(line.text).split())[:1500]
        if not text:
            continue
        second = float(min(max(line.second, int(start)), int(end)))
        quality = "low" if UNCLEAR in text.lower() else "ok"
        lines.append(Segment("", text, second, quality))
    lines.sort(key=lambda seg: seg.start)
    return lines


def refine_transcript(versions: list[list[Segment]], llm, terms: str = "", progress=None,
                      screen_notes: list[dict] | None = None) -> list[Segment]:
    """Return one English transcript built from one or more recogniser versions.

    Windows are independent, so several are sent at once (REFINE_WORKERS) and the results are
    put back in time order. `progress` is only ever called from the calling thread.
    """
    versions = [v for v in versions if v]
    if not versions:
        raise RefineError("There is no transcript to clean up.")
    parts = list(windows(versions, settings.refine_window_seconds, settings.refine_batch_chars))
    chain = REFINE_PROMPT | llm.with_structured_output(Lines, method="json_schema")
    known = clean_terms(terms) or "none given"
    stop = Event()
    cleaned: list[list[Segment]] = [[] for _ in parts]
    with ThreadPoolExecutor(max_workers=settings.refine_workers) as pool:
        futures = {pool.submit(_refine_window, chain, index + 1, start, end, window,
                               parts[index - 1][2] if index else None, known, stop,
                               screen_context(screen_notes or [], start, end)): index
                   for index, (start, end, window) in enumerate(parts)}
        try:
            for done, future in enumerate(as_completed(futures), 1):
                cleaned[futures[future]] = future.result()
                if progress:
                    progress(done / len(parts))
        except BaseException:
            stop.set()                                  # do not keep spending the quota
            for future in futures:
                future.cancel()
            raise
    output: list[Segment] = []
    for lines in cleaned:
        for seg in lines:                               # collapse runs of [unclear]
            if is_unclear(seg.text) and output and is_unclear(output[-1].text):
                continue
            output.append(seg)
    if not any(not is_unclear(seg.text) for seg in output):
        raise RefineError("The recording could not be understood well enough to transcribe.")
    return output
