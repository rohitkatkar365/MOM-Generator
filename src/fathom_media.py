"""Download the recording behind a public Fathom share link (no API key).

Only fixed fathom.video paths are requested: the playlist for the share token, and the chunk
URLs it lists, each checked against a strict pattern. The result is remuxed to MP4 so it can
go through the same transcription and slide-reading code as an uploaded file.
"""
import bisect
import logging
import os
import re
import subprocess
import tempfile
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor

import requests

from .config import settings
from .media import UploadError, _ffmpeg
from .transcript import Segment

log = logging.getLogger("ramsetu")
_BASE = "https://fathom.video"
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_HEADERS = {"User-Agent": "Mozilla/5.0 (Ramsetu)"}
_STORAGE_HOST = "fathom-recording-data.storage.googleapis.com"   # the one redirect we follow
_STORAGE_PATH = re.compile(r"^/chunk/[A-Za-z0-9_./-]{1,200}$")
_MAX_PLAYLIST = 2_000_000
_MAX_CHUNKS = 3000                 # 6 s each: about 5 hours


class MediaFile:
    """Just enough of Streamlit's UploadedFile for the transcription and screen readers."""

    def __init__(self, name: str, data: bytes):
        self.name, self._data = name, data
        self.size = len(data)

    def getbuffer(self):
        return memoryview(self._data)


def _read(response, limit: int) -> bytes:
    if response.status_code != 200:
        raise UploadError("Fathom would not share the video for this link.")
    body = b""
    for part in response.iter_content(262144):
        body += part
        if len(body) > limit:
            raise UploadError(f"The recording is larger than {settings.max_upload_mb} MB.")
    return body


def _fetch(path: str, limit: int) -> bytes:
    """GET a fixed fathom.video path. A video chunk answers with one redirect to Fathom's signed
    storage URL; that single hop is followed only if the host and path match exactly."""
    response = requests.get(_BASE + path, timeout=(5, 60), allow_redirects=False, stream=True,
                            headers=_HEADERS)
    if response.status_code in (301, 302, 303, 307):
        target = urlparse(response.headers.get("Location", ""))
        if (target.scheme != "https" or target.hostname != _STORAGE_HOST or target.username
                or target.port not in (None, 443) or not _STORAGE_PATH.match(target.path)):
            raise UploadError("Fathom would not share the video for this link.")
        response = requests.get(target.geturl(), timeout=(5, 60), allow_redirects=False,
                                stream=True, headers={"User-Agent": _HEADERS["User-Agent"]})
    return _read(response, limit)


def download_fathom_media(token: str, progress=None, want_frames: bool = True):
    """Fetch every video chunk of a public share link. Returns (audio, frames):
    a small mono audio file for transcription and [(second, jpeg)] of the slides / shared screen.
    The full video is held on disk only while this runs."""
    if not _TOKEN.match(token or ""):
        raise UploadError("That Fathom link does not point to a recording.")
    from .visuals import extract_frames, has_video
    limit = settings.fathom_max_download_mb * 1024 * 1024
    try:
        playlist = _fetch(f"/share/{token}/video.m3u8", _MAX_PLAYLIST).decode("utf-8", "replace")
        allowed = re.compile(rf"^/share/{re.escape(token)}/video_chunk\?key=[A-Za-z0-9%._~/-]{{1,300}}$")
        paths = [line.strip() for line in playlist.splitlines()
                 if line.strip() and not line.startswith("#")]
        if not paths or len(paths) > _MAX_CHUNKS or not all(allowed.match(p) for p in paths):
            raise UploadError("Fathom would not share the video for this link.")
        with tempfile.TemporaryDirectory(prefix="ramsetu_") as tmp:
            total_bytes = [0]

            def get(path):
                data = _fetch(path, limit)
                total_bytes[0] += len(data)
                if total_bytes[0] > limit:
                    raise UploadError(f"The recording is larger than {settings.fathom_max_download_mb} MB.")
                return data

            ts = os.path.join(tmp, "all.ts")
            with ThreadPoolExecutor(max_workers=6) as pool, open(ts, "wb") as out:
                for count, data in enumerate(pool.map(get, paths), 1):   # results come back in order
                    out.write(data)
                    if progress:                       # only from this thread: Streamlit requires it
                        progress(min(0.85, 0.85 * count / len(paths)))
            audio_path = os.path.join(tmp, "audio.m4a")
            subprocess.run([_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", ts,
                            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "48k",
                            audio_path], check=True, timeout=1800, capture_output=True)
            if progress:
                progress(0.92)
            frames = extract_frames(ts, tmp) if want_frames and has_video(ts) else []
            with open(audio_path, "rb") as handle:
                audio = handle.read()
    except requests.RequestException as exc:
        log.warning("fathom media download failed: %s", type(exc).__name__)
        raise UploadError("Could not download the recording from Fathom.") from None
    except (subprocess.SubprocessError, OSError):
        raise UploadError("The downloaded recording could not be read.") from None
    if progress:
        progress(1.0)
    return MediaFile("fathom_recording.m4a", audio), frames


def label_speakers(segments: list[Segment], fathom: list[Segment]) -> list[Segment]:
    """Give each recognised line the name of whoever Fathom says was speaking at that time."""
    turns = sorted({(s.start, s.speaker) for s in fathom if s.speaker and s.speaker != "Unknown speaker"})
    if not turns:
        return segments
    starts = [t[0] for t in turns]
    out = []
    for seg in segments:
        i = bisect.bisect_right(starts, seg.start + 0.5) - 1
        out.append(Segment(turns[max(i, 0)][1], seg.text, seg.start, seg.quality))
    return out
