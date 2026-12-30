"""Names and terms that make the recogniser clean-up and the minutes more accurate.

The language models cannot be retrained here, but they are told the right spelling of the
words speech recognition keeps getting wrong. Those words come from three places: what the
user types, what slides and screens show (terms_from_text), and a small list remembered
from earlier meetings on this machine (data/cache/glossary.json, same CACHE_RESULTS switch,
removable with "Forget saved terms").
"""
import re
from collections import Counter

from . import cache
from .refine import clean_terms

SAVED_KEY = "glossary"
MAX_SAVED = 120
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Acronyms, CamelCase, and words with digits or inner capitals: AMS, HRMS, iPhone, D1, R-Halo.
_CODE = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+\d+[A-Za-z0-9]*"
                   r"|[A-Z][a-z]?-[A-Z][a-z]+)\b")
_NAME = re.compile(r"\b[A-Z][a-z]{2,}\b")
_COMMON = {"the", "and", "for", "with", "this", "that", "from", "date", "name", "title", "page",
           "total", "status", "action", "yes", "not", "all", "new", "add", "edit", "delete",
           "save", "cancel", "submit", "search", "home", "menu", "view", "list", "type", "none",
           "email", "phone", "address", "number", "description", "details", "summary", "back",
           "next", "close", "open", "settings", "help", "login", "logout", "user", "users",
           "meeting", "chat", "participants", "mute", "share", "screen", "record", "recording",
           "pdf", "png", "jpg", "mb", "gb", "ok", "ui", "id", "no", "api"}


def terms_from_text(texts: list[str], limit: int = 25) -> list[str]:
    """Likely names and technical terms in on-screen text, most frequent first."""
    count: Counter[str] = Counter()
    seen_name: Counter[str] = Counter()
    for text in texts:
        found = set(_EMAIL.findall(text)) | set(_CODE.findall(text))
        for term in found:
            if term.lower() not in _COMMON:
                count[term] += 1
        for word in set(_NAME.findall(text)):                  # plain capitalised words:
            if word.lower() not in _COMMON:                    # keep only if they recur
                seen_name[word] += 1
    for word, n in seen_name.items():
        if n >= 2:
            count[word] += n
    return [term for term, _ in count.most_common(limit)]


def split_terms(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"[,\n;]", clean_terms_keep(text)) if t.strip()]


def clean_terms_keep(text: str) -> str:
    return re.sub(r"[^\w\s,.&/()'+@;-]", " ", text or "", flags=re.UNICODE)


def combine(*groups) -> str:
    """User terms first, then the others; duplicates removed (case-insensitive). The result is
    what the model receives, so it goes through the same sanitiser as typed terms."""
    seen, out = set(), []
    for group in groups:
        items = split_terms(group) if isinstance(group, str) else list(group)
        for item in items:
            key = item.lower()
            if item and key not in seen:
                seen.add(key)
                out.append(item)
    return clean_terms(", ".join(out))


def saved_terms() -> list[str]:
    data = cache.load(SAVED_KEY)
    items = data.get("terms") if isinstance(data, dict) else None
    return [t for t in items if isinstance(t, str)][:MAX_SAVED] if isinstance(items, list) else []


def remember(*groups) -> None:
    """Add terms to the saved list (newest first, bounded)."""
    fresh = split_terms(combine(*groups))
    merged = []
    for term in [*fresh, *saved_terms()]:
        if term.lower() not in {m.lower() for m in merged}:
            merged.append(term)
    cache.save(SAVED_KEY, {"terms": merged[:MAX_SAVED]})


def forget() -> None:
    cache.delete_prefix(SAVED_KEY)
