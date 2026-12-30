"""Transcript segments -> LangChain Documents with timestamp and speaker metadata."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .refine import is_unclear


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def has_speakers(segments) -> bool:
    return any(seg.speaker for seg in segments)


def build_documents(segments, source_id: str) -> list[Document]:
    """Group turns into ~60 second blocks, then split oversized blocks.

    Each chunk keeps "Speaker: text" lines and inherits the start time of its block.
    Lines that are entirely [unclear] are left out so they cannot be retrieved or summarised.
    """
    segments = [seg for seg in segments if not is_unclear(seg.text)]
    has_times = any(seg.start > 0 for seg in segments)
    blocks, buf, speakers, start, size = [], [], set(), 0.0, 0

    def flush():
        if buf:
            blocks.append(Document(page_content="\n".join(buf), metadata={
                "source_id": source_id, "start": start,
                "timestamp": fmt_ts(start) if has_times else "n/a",
                "speakers": ", ".join(sorted(speakers))}))

    for seg in segments:
        if buf and (seg.start - start >= 60 or size >= settings.chunk_size):
            flush()
            buf, speakers, size = [], set(), 0
        if not buf:
            start = seg.start
        line = f"{seg.speaker}: {seg.text}" if seg.speaker else seg.text
        buf.append(line)
        size += len(line)
        if seg.speaker:
            speakers.add(seg.speaker)
    flush()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
        separators=["\n", ". ", "? ", "! ", " ", ""])
    docs = splitter.split_documents(blocks)
    for position, doc in enumerate(docs):
        doc.metadata["position"] = position
    return docs


def transcript_text(segments) -> str:
    """Plain-text transcript for download."""
    lines = []
    has_times = any(seg.start > 0 for seg in segments)
    for seg in segments:
        prefix = f"[{fmt_ts(seg.start)}] " if has_times else ""
        who = f"{seg.speaker}: " if seg.speaker else ""
        lines.append(f"{prefix}{who}{seg.text}")
    return "\n".join(lines)
