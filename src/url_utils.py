"""Validation of the pasted Fathom link.

The link is never fetched. We only extract its last path segment (the "token") and compare
it with the recordings the Fathom API returns, so all outbound traffic goes to one fixed host.
"""
import re
from urllib.parse import urlparse

ALLOWED_HOSTS = {"fathom.video", "www.fathom.video"}   # exact match, no substring checks
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_BAD_LINK = "Please paste a Fathom recording link, for example https://fathom.video/share/..."


def link_token(url: str | None) -> str:
    """Last path segment: https://fathom.video/share/AbC123 -> AbC123."""
    if not isinstance(url, str):
        return ""
    return urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]


def parse_fathom_url(url: str) -> str:
    """Return the link token, or raise ValueError with a message that is safe to display."""
    url = (url or "").strip()
    if len(url) > 500:
        raise ValueError(_BAD_LINK)
    parsed = urlparse(url)
    try:
        port = parsed.port
    except ValueError:
        raise ValueError(_BAD_LINK) from None
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "https" or host not in ALLOWED_HOSTS or parsed.username
            or parsed.password or port not in (None, 443)):
        raise ValueError(_BAD_LINK)
    token = link_token(url)
    if not _TOKEN.match(token):
        raise ValueError("That Fathom link does not point to a recording.")
    return token
