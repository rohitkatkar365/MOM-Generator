"""Transcript sources that need no audio processing: the Fathom API and pasted text."""
import html as htmllib
import json
import logging
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import requests

from .config import settings
from .url_utils import link_token

log = logging.getLogger("ramsetu")
_TS = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})$")
_PASTED = re.compile(
    r"^\s*\[?(?:(?P<h>\d{1,2}):)?(?P<m>\d{1,2}):(?P<s>\d{2})\]?\s*[-–]?\s*(?P<rest>.*)$")
_SPEAKER = re.compile(r"^(?P<name>[^\W\d_][\w .'\-]{0,40}):\s+(?P<text>\S.*)$")


class FathomError(Exception):
    """Raised with a message that is safe to show to the user."""


@dataclass
class Segment:
    speaker: str      # "" when unknown (uploads, some pasted text)
    text: str
    start: float      # seconds from the start of the recording
    quality: str = "ok"   # "low" when the speech recogniser was unsure (uploads only)


def _get(path: str, api_key: str, **params) -> dict:
    if not api_key:
        raise FathomError("Add your Fathom API key to use Fathom links.")
    if api_key.startswith("whs"):
        raise FathomError("That value is a Fathom webhook secret, not an API key. Create an API "
                          "key in Fathom > User Settings > API Access.")
    try:
        response = requests.get(
            settings.fathom_base + path, params=params, timeout=(5, 30), allow_redirects=False,
            headers={"X-Api-Key": api_key, "Accept": "application/json"})
    except requests.RequestException as exc:
        log.warning("fathom request failed: %s", type(exc).__name__)
        raise FathomError("Could not reach Fathom. Check your connection and try again.") from None
    if response.status_code == 401:
        raise FathomError("The Fathom API key is missing or invalid.")
    if response.status_code == 429:
        raise FathomError("Fathom rate limit reached. Please try again in a minute.")
    if response.status_code != 200:
        log.warning("fathom returned HTTP %s for %s", response.status_code, path.split("/")[1])
        raise FathomError("Fathom could not provide this recording right now.")
    try:
        data = response.json()
    except ValueError:
        raise FathomError("Fathom returned an unexpected response.") from None
    if not isinstance(data, dict):
        raise FathomError("Fathom returned an unexpected response.")
    return data


def find_meeting(token: str, api_key: str) -> dict:
    """Resolve a link token to a meeting by scanning the account's meetings.

    The API is keyed by recording_id, not by link, so we match the token against the last
    path segment of each meeting's `url` and `share_url`.
    """
    cursor = None
    for _ in range(settings.max_lookup_pages):
        page = _get("/meetings", api_key, **({"cursor": cursor} if cursor else {}))
        items = page.get("items")
        for meeting in items if isinstance(items, list) else []:
            if isinstance(meeting, dict) and token in (
                    link_token(meeting.get("url")), link_token(meeting.get("share_url"))):
                return meeting
        cursor = page.get("next_cursor")
        if not isinstance(cursor, str) or not cursor:
            break
    raise FathomError("This recording was not found in your Fathom account. The API key can only "
                      "read meetings you recorded or that were shared with your team.")


def _seconds(timestamp) -> float:
    match = _TS.match(timestamp) if isinstance(timestamp, str) else None
    if not match:
        return 0.0
    h, m, s = (int(x) for x in match.groups())
    return float(h * 3600 + m * 60 + s)


def get_fathom_transcript(token: str, api_key: str) -> tuple[str, str, list[Segment]]:
    """Return (recording_id, title, segments) for the recording behind a link token."""
    meeting = find_meeting(token, api_key)
    try:
        recording_id = str(int(meeting["recording_id"]))
    except (KeyError, TypeError, ValueError):
        raise FathomError("Fathom returned an unexpected response.") from None
    data = _get(f"/recordings/{recording_id}/transcript", api_key)

    segments, total = [], 0
    turns = data.get("transcript")
    for turn in turns if isinstance(turns, list) else []:
        if not isinstance(turn, dict) or not isinstance(turn.get("text"), str):
            continue
        text = " ".join(turn["text"].split())
        if not text:
            continue
        speaker = turn.get("speaker") if isinstance(turn.get("speaker"), dict) else {}
        name = speaker.get("display_name")
        name = " ".join(name.split())[:80] if isinstance(name, str) and name.strip() else "Unknown speaker"
        total += len(text)
        if total > settings.max_transcript_chars:
            break
        segments.append(Segment(name, text, _seconds(turn.get("timestamp"))))
    if not segments:
        raise FathomError("Fathom has no transcript for this recording yet. Try again later.")

    title = meeting.get("title") or meeting.get("meeting_title")
    title = " ".join(title.split())[:200] if isinstance(title, str) and title.strip() else "Meeting"
    return recording_id, title, segments


# ------------------------------------------------------------ public share link (no API key)
_PUBLIC_BASE = "https://fathom.video"          # fixed host, never user-supplied
_MAX_PUBLIC_BYTES = 8_000_000
_DATA_PAGE = re.compile(r'data-page="([^"]*)"')
_TOKEN_OK = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_PUBLIC_FAIL = ("Could not read this Fathom link. Make sure sharing is set to 'Anyone with the "
                "link', or add a Fathom API key.")


def _public_get(path: str, token: str, accept: str) -> str:
    """GET a fixed fathom.video path with the share token. Size-capped, no redirects."""
    try:
        response = requests.get(
            _PUBLIC_BASE + path, params={"token": token} if path.startswith("/calls/") else None,
            timeout=(5, 30), allow_redirects=False, stream=True,
            headers={"Accept": accept, "User-Agent": "Mozilla/5.0 (Ramsetu)"})
        if response.status_code != 200:
            log.warning("fathom public page returned HTTP %s", response.status_code)
            raise FathomError(_PUBLIC_FAIL)
        body = b""
        for chunk in response.iter_content(65536):
            body += chunk
            if len(body) > _MAX_PUBLIC_BYTES:
                raise FathomError(_PUBLIC_FAIL)
    except requests.RequestException as exc:
        log.warning("fathom public request failed: %s", type(exc).__name__)
        raise FathomError("Could not reach Fathom. Check your connection and try again.") from None
    return body.decode("utf-8", errors="replace")


class _TranscriptHTML(HTMLParser):
    """Reads Fathom's copy-transcript HTML: <p><a ...timestamp=N>@0:06</a> - <b>Name</b></p>
    followed by one or more <p>text</p>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.segments: list[Segment] = []
        self._in_p = False
        self._start = None
        self._bold = False
        self._name: list[str] = []
        self._text: list[str] = []
        self._speaker = ""
        self._cur_start = 0.0

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self._in_p, self._start, self._name, self._text = True, None, [], []
        elif tag == "a" and self._in_p:
            href = dict(attrs).get("href") or ""
            stamp = parse_qs(urlparse(href).query).get("timestamp", [""])[0]
            try:
                self._start = float(stamp)
            except ValueError:
                pass
        elif tag == "b" and self._in_p and self._start is not None:
            self._bold = True

    def handle_endtag(self, tag):
        if tag == "b":
            self._bold = False
        elif tag == "p" and self._in_p:
            self._in_p = False
            if self._start is not None:               # header line: new speaker turn
                name = " ".join("".join(self._name).split())
                name = re.sub(r"\s*\([^)]*\)\s*$", "", name)[:80]   # drop "(email)"
                self._speaker = name or "Unknown speaker"
                self._cur_start = self._start
            else:
                text = " ".join("".join(self._text).split())
                if text:
                    self.segments.append(Segment(self._speaker or "Unknown speaker", text,
                                                 self._cur_start))

    def handle_data(self, data):
        if self._in_p:
            (self._name if self._bold else self._text).append(data)


def get_public_transcript(token: str) -> tuple[str, str, list[Segment]]:
    """Read a transcript from a public Fathom share link; no API key needed.

    Works when the owner set sharing to 'Anyone with the link'. Only fixed fathom.video
    paths are requested; the call id comes from the page and must be a plain integer.
    """
    if not _TOKEN_OK.match(token or ""):
        raise FathomError("That Fathom link does not point to a recording.")
    page = _public_get(f"/share/{token}", token, "text/html")
    match = _DATA_PAGE.search(page)
    try:
        props = json.loads(htmllib.unescape(match.group(1)))["props"]
        call = props["call"]
        recording_id = str(int(call["id"]))
    except (AttributeError, KeyError, TypeError, ValueError):
        raise FathomError(_PUBLIC_FAIL) from None
    try:
        data = json.loads(_public_get(f"/calls/{recording_id}/copy_transcript", token,
                                      "application/json"))
        markup = data["html"]
    except (KeyError, TypeError, ValueError):
        raise FathomError(_PUBLIC_FAIL) from None
    if not isinstance(markup, str):
        raise FathomError(_PUBLIC_FAIL)

    parser = _TranscriptHTML()
    parser.feed(markup)
    segments, total = [], 0
    for seg in parser.segments:
        total += len(seg.text)
        if total > settings.max_transcript_chars:
            break
        segments.append(seg)
    if not segments:
        raise FathomError("Fathom has no transcript for this recording yet. Try again later.")
    title = call.get("title") or call.get("topic")
    title = " ".join(title.split())[:200] if isinstance(title, str) and title.strip() else "Meeting"
    return recording_id, title, segments


def get_transcript_for_link(token: str, api_key: str) -> tuple[str, str, list[Segment]]:
    """Public share link first (no key); fall back to the API when a key is configured."""
    try:
        return get_public_transcript(token)
    except FathomError:
        if not api_key:
            raise
    return get_fathom_transcript(token, api_key)


def parse_pasted_transcript(text: str) -> list[Segment]:
    """Turn pasted transcript text into segments.

    Understands optional leading timestamps ("12:34", "[01:02:03]") and "Name: text" lines;
    anything else becomes plain text with no speaker.
    """
    text = (text or "")[: settings.max_transcript_chars]
    segments, last_start = [], 0.0
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        match = _PASTED.match(line)
        if match and match.group("rest"):
            last_start = float(int(match.group("h") or 0) * 3600
                               + int(match.group("m")) * 60 + int(match.group("s")))
            line = match.group("rest")
        speaker = ""
        named = _SPEAKER.match(line)
        if named:
            speaker, line = named.group("name").strip(), named.group("text")
        segments.append(Segment(speaker, line, last_start))
    if not segments:
        raise ValueError("The pasted transcript is empty.")
    return segments
