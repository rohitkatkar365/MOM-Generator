"""Uploaded video/audio -> transcript.

Pipeline, tuned on a noisy, multi-speaker Hindi/English recording:
1. ffmpeg: extract the audio as 16 kHz mono FLAC (lossless; noise filters made Whisper worse).
2. Find pauses; leave out long silences (Whisper invents text for silence) and cut the speech
   into pieces of about five minutes at pauses (long pieces give Whisper more context).
3. Whisper (Groq) on each piece, once per language setting. Spoken Hindi/Hinglish is
   transcribed twice, as Urdu and as Hindi: the two are the same spoken language and the
   Urdu setting recovered far more of the speech in testing. The versions are merged later
   by src/refine.py.
4. Drop known hallucinations, loops and very low-confidence output; flag doubtful segments.
"""
import hashlib
import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import cache
from .config import settings
from .transcript import Segment

log = logging.getLogger("ramsetu")
ALLOWED_EXT = {".mp4", ".mov", ".m4a", ".mkv", ".webm", ".mp3", ".wav"}
# Label -> Whisper language codes to run (None = let Whisper detect the language).
LANGUAGES = {"English": ["en"], "Hindi / Hinglish": ["ur", "hi"], "Auto-detect": [None],
             "Marathi": ["mr"], "Gujarati": ["gu"], "Tamil": ["ta"], "Telugu": ["te"],
             "Bengali": ["bn"], "Urdu": ["ur"]}

# Text Whisper commonly produces for silence or noise rather than speech.
_JUNK = {"thank you", "thanks", "thank you for watching", "thanks for watching", "you", "bye",
         "okay", "ok", "hmm", "uh", "so", "झाल", "सब्सक्राइब", "धन्यवाद", "सब्सक्राइब करें",
         "background", "music", "applause"}
_JUNK_PHRASES = re.compile(
    r"(?:और\s+)?(?:चैनल\s+को\s+)?सब्सक्राइब(?:\s+(?:करें|करते\s+हैं|कर\s+दो|करो|करने|जरूर\s+करें))?|"
    r"thank you for watching\.?|please subscribe\.?", re.IGNORECASE)
_LOOP = re.compile(r"(\b\S+(?:\s+\S+){0,3}?)(?:[\s,.।]+\1){2,}", re.IGNORECASE)
_SILENCE = re.compile(r"silence_(start|end):\s*(-?[0-9.]+)")
_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):([0-9.]+)")


class UploadError(Exception):
    """Raised with a message that is safe to show to the user."""


# ------------------------------------------------------------------ validation
def _container(head: bytes) -> str | None:
    """Identify the media container from its first bytes (magic numbers)."""
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "mp4"                                   # mp4 / mov / m4a
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"                              # mkv / webm
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    return None


_EXPECTED = {".mp4": "mp4", ".mov": "mp4", ".m4a": "mp4", ".mkv": "matroska",
             ".webm": "matroska", ".wav": "wav", ".mp3": "mp3"}


def validate_upload(name: str, size: int, head: bytes) -> str:
    """Check extension, size and file signature. Returns the (lower-case) extension."""
    ext = os.path.splitext(name or "")[1].lower()
    if ext not in ALLOWED_EXT:
        raise UploadError("Unsupported file type. Use MP4, MOV, MKV, WEBM, MP3, M4A or WAV.")
    if size <= 0:
        raise UploadError("The uploaded file is empty.")
    if size > settings.max_upload_mb * 1024 * 1024:
        raise UploadError(f"The file is larger than {settings.max_upload_mb} MB.")
    if _container(head) != _EXPECTED[ext]:
        raise UploadError("The file content does not match its type. Upload a real video or audio file.")
    return ext


# ------------------------------------------------------------------ ffmpeg
def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg                      # bundled binary, no system install needed
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise UploadError("ffmpeg is not available on this server, so uploads cannot be "
                          "processed.") from None


def _run(args: list[str], timeout: int = 1800) -> str:
    """Run ffmpeg without a shell; return its stderr (where ffmpeg reports everything)."""
    try:
        done = subprocess.run([_ffmpeg(), "-nostdin", "-hide_banner", *args], check=True,
                              timeout=timeout, capture_output=True)
    except subprocess.TimeoutExpired:
        raise UploadError("The file took too long to process.") from None
    except subprocess.CalledProcessError:
        raise UploadError("No readable audio track was found in this file.") from None
    return done.stderr.decode("utf-8", "ignore")


def prepare_audio(src: str, out_dir: str) -> tuple[str, float, list[tuple[float, float]]]:
    """Clean the audio and analyse it. Returns (flac_path, duration_seconds, silences)."""
    clean = os.path.join(out_dir, "clean.flac")
    _run(["-loglevel", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", clean])
    report = _run(["-i", clean, "-af", "silencedetect=noise=-40dB:d=0.35", "-f", "null", "-"])
    match = _DURATION.search(report)
    if not match:
        raise UploadError("No readable audio track was found in this file.")
    duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
    silences, start = [], None
    for kind, value in _SILENCE.findall(report):
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            silences.append((start, float(value)))
            start = None
    if start is not None:                              # file ends during a silence
        silences.append((start, duration))
    return clean, duration, silences


def plan_chunks(duration: float, silences: list[tuple[float, float]], target: float = 300.0,
                shortest: float = 240.0, longest: float = 360.0,
                skip_silence: float = 4.0) -> list[tuple[float, float]]:
    """Split speech into pieces of about `target` seconds, cutting at pauses.

    Silences of `skip_silence` seconds or more are left out entirely.
    """
    regions, cursor = [], 0.0
    for start, end in sorted(silences):
        if end - start >= skip_silence:
            if start - cursor > 0.4:
                regions.append((cursor, start))
            cursor = max(cursor, end)
    if duration - cursor > 0.4:
        regions.append((cursor, duration))

    pauses = [(s + e) / 2 for s, e in silences]
    chunks = []
    for begin, finish in regions:
        t = begin
        while finish - t > longest:
            options = [p for p in pauses if t + shortest <= p <= t + longest]
            cut = min(options, key=lambda p: abs(p - (t + target))) if options else t + target
            chunks.append((t, cut))
            t = cut
        chunks.append((t, finish))
    return chunks


# ------------------------------------------------------------------ transcript clean-up
def _field(segment, name, default=None):
    if isinstance(segment, dict):
        return segment.get(name, default)
    return getattr(segment, name, default)


def _norm(text: str) -> str:
    return re.sub(r"[^\w]+", " ", text.lower(), flags=re.UNICODE).strip()


def clean_segments(raw: list[dict]) -> list[Segment]:
    """Filter Whisper output: remove hallucinations and loops, flag low-confidence segments.

    `raw` items: {"text", "start", "avg_logprob", "compression_ratio"}.
    """
    kept, previous = [], ""
    for item in raw:
        text = " ".join(str(item.get("text", "")).split())
        text = _JUNK_PHRASES.sub(" ", text)
        text = _LOOP.sub(r"\1", text)                       # "AMS. AMS. AMS. AMS." -> "AMS."
        text = " ".join(text.split()).strip(" ,-")
        normal = _norm(text)
        if len(normal) < 2 or normal in _JUNK or normal == previous:
            continue
        logprob = float(item.get("avg_logprob") or 0.0)
        ratio = float(item.get("compression_ratio") or 0.0)
        if logprob < -1.25 or ratio > 2.8:                  # noise or runaway repetition
            continue
        quality = "low" if logprob < -0.7 else "ok"
        kept.append(Segment("", text, float(item.get("start") or 0.0), quality))
        previous = normal
    return kept


def _with_rate_limit_retry(call, attempts: int = 8, max_wait: float = 90.0):
    """Run `call`, waiting out Groq 429s (honouring Retry-After) with jittered backoff."""
    from groq import RateLimitError
    for attempt in range(attempts):
        try:
            return call()
        except RateLimitError as exc:
            header = getattr(getattr(exc, "response", None), "headers", {}) or {}
            try:
                wait = float(header.get("retry-after", 0))
            except ValueError:
                wait = 0.0
            wait = wait or min(2 ** attempt * 2, max_wait)
            if attempt == attempts - 1 or wait > max_wait:     # hourly/daily quota: waiting won't help
                raise UploadError("Groq rate limit reached. Wait a few minutes (or use a smaller "
                                  "file / a single language) and try again.") from exc
            log.info("groq 429, waiting %.0fs (attempt %d/%d)", wait, attempt + 1, attempts)
            time.sleep(wait + random.uniform(0, 1.5))


# ------------------------------------------------------------------ main entry point
def transcribe_upload(uploaded, groq_api_key: str, language: str = "Auto-detect",
                      progress=None) -> tuple[str, list[list[Segment]], dict]:
    """Validate a Streamlit UploadedFile and transcribe it.

    `language` is a key of LANGUAGES. Returns (source_id, versions, stats) where `versions`
    holds one cleaned transcript per language setting that was run (best first).
    """
    if not groq_api_key:
        raise UploadError("Add a Groq API key to transcribe uploaded files.")
    if language not in LANGUAGES:
        raise UploadError("Unsupported language.")
    codes = LANGUAGES[language]
    data = uploaded.getbuffer()
    ext = validate_upload(uploaded.name, uploaded.size, bytes(data[:16]))
    digest = hashlib.sha256(data).hexdigest()[:16]
    source_id = f"upload_{digest}_{codes[0] or 'auto'}{len(codes)}"

    cached = cache.load(source_id)
    if cached:
        versions = [v for v in (cache.segments_from_json(x) for x in cached.get("versions", [])) if v]
        if versions:
            log.info("upload transcript loaded from cache: source=%s", source_id)
            if progress:
                progress(1.0)
            return source_id, versions, {**cached.get("stats", {}), "cached": True}

    from groq import Groq
    client = Groq(api_key=groq_api_key, max_retries=0, timeout=300)   # retries handled in recognise()
    raw: list[list[dict]] = [[] for _ in codes]
    with tempfile.TemporaryDirectory(prefix="ramsetu_") as tmp:   # removed even on failure
        src = os.path.join(tmp, "input" + ext)                       # never the user's file name
        with open(src, "wb") as handle:
            handle.write(data)
        clean, duration, silences = prepare_audio(src, tmp)
        os.remove(src)
        chunks = plan_chunks(duration, silences)
        if not chunks:
            raise UploadError("No speech was detected in this file.")
        audio = []
        for index, (start, end) in enumerate(chunks):
            part = os.path.join(tmp, f"part_{index:04d}.flac")
            _run(["-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                  "-i", clean, "-af", "asetnsamples=n=4096:p=1",     # pad the last frame: the
                  "-c:a", "flac", part], timeout=300)                  # FLAC encoder rejects tiny ones
            with open(part, "rb") as handle:
                audio.append(handle.read())
            os.remove(part)

    def recognise(index: int, slot: int) -> list[dict]:
        extra = {"language": codes[slot]} if codes[slot] else {}
        result = _with_rate_limit_retry(lambda: client.audio.transcriptions.create(
            file=(f"part_{index:04d}.flac", audio[index]), model=settings.whisper_model,
            response_format="verbose_json", temperature=0.0, **extra))
        return [{"text": _field(seg, "text", ""),
                 "start": float(_field(seg, "start", 0.0)) + chunks[index][0],
                 "avg_logprob": _field(seg, "avg_logprob", 0.0),
                 "compression_ratio": _field(seg, "compression_ratio", 0.0)}
                for seg in getattr(result, "segments", None) or []]

    # Every piece and language pass is independent, so they are sent in parallel.
    jobs = [(index, slot) for index in range(len(chunks)) for slot in range(len(codes))]
    results: dict[tuple[int, int], list[dict]] = {}
    with ThreadPoolExecutor(max_workers=settings.transcribe_workers) as pool:
        futures = {pool.submit(recognise, index, slot): (index, slot) for index, slot in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            if progress:
                progress(done / len(jobs))
    for index, slot in jobs:                                # reassemble in time order
        raw[slot].extend(results[(index, slot)])

    versions = []
    for items in raw:
        segments, total = [], 0
        for segment in clean_segments(items):
            total += len(segment.text)
            if total > settings.max_transcript_chars:
                break
            segments.append(segment)
        versions.append(segments)
    versions = [v for v in versions if v]
    if not versions:
        raise UploadError("No speech was detected in this file.")
    versions.sort(key=lambda v: sum(len(s.text) for s in v), reverse=True)   # fullest first
    best = versions[0]
    low = sum(1 for s in best if s.quality == "low")
    stats = {"duration": duration, "speech_seconds": sum(end - start for start, end in chunks),
             "chunks": len(chunks), "passes": len(codes), "segments": len(best),
             "clarity": round(100 * (1 - low / len(best)))}
    log.info("upload transcribed: source=%s chunks=%d passes=%d kept=%d clarity=%d",
             source_id, len(chunks), len(codes), len(best), stats["clarity"])
    cache.save(source_id, {"versions": [cache.segments_to_json(v) for v in versions], "stats": stats})
    return source_id, versions, stats
