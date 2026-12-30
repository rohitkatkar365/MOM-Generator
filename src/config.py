"""Central settings. Everything tunable lives here; secrets come only from the environment."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

if os.getenv("FORCE_IPV4", "").strip().lower() in ("1", "true", "yes"):
    # Some networks advertise IPv6 but cannot route it; Python then waits for each IPv6
    # address to time out before trying IPv4, which makes every API call and the model
    # download hang. This makes name resolution return IPv4 addresses only.
    import socket

    _getaddrinfo = socket.getaddrinfo

    def _ipv4_only(host, port, family=0, *args, **kwargs):
        return _getaddrinfo(host, port, socket.AF_INET, *args, **kwargs)

    socket.getaddrinfo = _ipv4_only


def _int(name: str, default: int, lo: int, hi: int) -> int:
    """Read an integer env var and clamp it to a sane range (env is external input too)."""
    try:
        return max(lo, min(hi, int(os.getenv(name, default))))
    except ValueError:
        return default


def _choice(name: str, default: str, allowed: set[str]) -> str:
    value = os.getenv(name, default).strip().lower()
    return value if value in allowed else default


@dataclass(frozen=True)
class Settings:
    # Fathom
    fathom_base: str = "https://api.fathom.ai/external/v1"   # fixed host, never user-supplied
    max_lookup_pages: int = _int("FATHOM_MAX_LOOKUP_PAGES", 25, 1, 200)
    # Largest recording downloaded from a public link (kept on disk briefly, then discarded).
    fathom_max_download_mb: int = _int("FATHOM_MAX_DOWNLOAD_MB", 3000, 50, 20000)

    # Uploads / speech-to-text
    max_upload_mb: int = _int("MAX_UPLOAD_MB", 500, 1, 2000)
    whisper_model: str = os.getenv("WHISPER_MODEL", "whisper-large-v3")
    audio_part_seconds: int = 600

    # Slides / shared screens / screenshots (read by a vision model)
    screen_reading: bool = os.getenv("SCREEN_READING", "1").strip().lower() in ("1", "true", "yes")
    vision_model_groq: str = os.getenv("VISION_MODEL_GROQ", "qwen/qwen3.8-27b")
    max_frames: int = _int("MAX_FRAMES", 20, 1, 200)
    frame_interval: int = _int("FRAME_INTERVAL_SECONDS", 45, 5, 600)
    scene_threshold: float = _int("SCENE_THRESHOLD_PERCENT", 8, 1, 60) / 100
    screen_workers: int = _int("SCREEN_WORKERS", 2, 1, 6)
    max_images: int = _int("MAX_IMAGES", 10, 1, 40)
    max_image_mb: int = _int("MAX_IMAGE_MB", 8, 1, 30)

    # Embeddings / vector store
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    vector_backend: str = _choice("VECTOR_BACKEND", "faiss", {"faiss", "chroma"})
    chroma_dir: str = os.getenv("CHROMA_DIR", "data/chroma")
    cache_dir: str = os.getenv("CACHE_DIR", "data/cache")
    cache_results: bool = os.getenv("CACHE_RESULTS", "1").strip().lower() in ("1", "true", "yes")
    transcribe_workers: int = _int("TRANSCRIBE_WORKERS", 2, 1, 8)
    chunk_size: int = _int("CHUNK_SIZE", 1000, 200, 4000)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 150, 0, 1000)
    top_k: int = _int("TOP_K", 7, 1, 20)

    # LLM
    llm_provider: str = _choice("LLM_PROVIDER", "groq", {"groq", "openrouter"})
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    groq_reasoning_effort: str = _choice("GROQ_REASONING_EFFORT", "low", {"low", "medium", "high"})

    # Limits (cost and abuse control)
    max_transcript_chars: int = _int("MAX_TRANSCRIPT_CHARS", 600_000, 1_000, 5_000_000)
    max_question_chars: int = 1000
    max_questions_per_session: int = _int("MAX_QUESTIONS_PER_SESSION", 200, 1, 10_000)
    # Sized for a ~8,000 tokens-per-minute budget (Groq free tier): one request must fit in it.
    mom_batch_chars: int = _int("MOM_BATCH_CHARS", 8_000, 1_000, 200_000)
    mom_outline_chars: int = _int("MOM_OUTLINE_CHARS", 9_000, 1_000, 200_000)
    # Second pass per part: the model re-checks its notes against the transcript. More
    # accurate minutes, about twice the requests. Set MOM_REVIEW=0 to skip it.
    mom_review: bool = os.getenv("MOM_REVIEW", "1").strip().lower() in ("1", "true", "yes")
    # Task-alignment agent: one extra small request that cleans each action item and links it
    # to its discussion topic. Set MOM_ALIGN_TASKS=0 to skip it.
    mom_align_tasks: bool = os.getenv("MOM_ALIGN_TASKS", "1").strip().lower() in ("1", "true", "yes")
    llm_max_retries: int = _int("LLM_MAX_RETRIES", 6, 0, 20)
    refine_batch_chars: int = _int("REFINE_BATCH_CHARS", 3_000, 500, 50_000)
    refine_window_seconds: int = _int("REFINE_WINDOW_SECONDS", 120, 30, 900)
    # Clean-up requests sent at once. More is faster until the provider's rate limit is reached.
    refine_workers: int = _int("REFINE_WORKERS", 2, 1, 8)
    # Free-tier pacing: tokens per minute the app allows itself (Groq free: ~8,000). Requests
    # wait for room instead of failing with 429 and sleeping 20-90 s. 0 = no pacing (paid plans).
    llm_tpm: int = _int("LLM_TOKENS_PER_MINUTE", 7000, 0, 10_000_000)


settings = Settings()
