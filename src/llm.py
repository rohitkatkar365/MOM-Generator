"""Chat-model factory: Groq or OpenRouter behind one LangChain interface."""
import logging
import threading
import time
from collections import deque

from .config import settings


class LLMConfigError(Exception):
    """Raised with a message that is safe to show to the user."""


def get_llm(provider: str, api_key: str, model: str | None = None, temperature: float = 0.0):
    if not api_key:
        raise LLMConfigError(f"Add your {'Groq' if provider == 'groq' else 'OpenRouter'} API key first.")
    if provider == "groq":
        from langchain_groq import ChatGroq
        name = model or settings.groq_model
        # Reasoning models spend output tokens on hidden reasoning; "low" keeps each request
        # inside the free tier's tokens-per-minute budget.
        extra = {"reasoning_effort": settings.groq_reasoning_effort} if "gpt-oss" in name else {}
        return ChatGroq(model=name, api_key=api_key, temperature=temperature,
                        max_retries=settings.llm_max_retries, timeout=120, **extra)
    if provider == "openrouter":                 # OpenRouter exposes an OpenAI-compatible API
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or settings.openrouter_model, api_key=api_key,
                          base_url="https://openrouter.ai/api/v1",
                          temperature=temperature, max_retries=settings.llm_max_retries, timeout=120)
    raise LLMConfigError("Unknown LLM provider.")


class QuotaExhausted(LLMConfigError):
    """The provider's daily allowance is used up; waiting a minute will not help."""


DAILY_LIMIT = ("Today's free allowance for this AI model is used up. Try again in a few hours, "
               "switch the AI provider in the sidebar, or upgrade the provider plan.")


def status_of(exc: Exception):
    return getattr(exc, "status_code", None)


def _daily_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return status_of(exc) == 429 and ("per day" in text or "(tpd)" in text or "(rpd)" in text)


class Pacer:
    """Keeps requests inside a tokens-per-minute budget (free tiers), shared by all threads.

    Each request reserves an estimate (input about 1 token per 3 characters, plus room for the
    answer) and waits until the last 60 seconds have room for it. Waiting here is cheaper than a
    429 reply followed by the provider's retry delay. tpm=0 turns it off.
    """

    def __init__(self, tpm: int, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.clock, self.sleep = tpm, clock, sleep
        self.log, self.lock = deque(), threading.Lock()

    def wait(self, tokens: int) -> float:
        """Reserve `tokens`; returns the seconds spent waiting."""
        if self.tpm <= 0:
            return 0.0
        tokens, waited = min(tokens, self.tpm), 0.0
        while True:
            with self.lock:
                now = self.clock()
                while self.log and now - self.log[0][0] >= 60:
                    self.log.popleft()
                used = sum(t for _, t in self.log)
                if used + tokens <= self.tpm or not self.log:
                    self.log.append((now, tokens))
                    return waited
                pause = max(0.5, 60 - (now - self.log[0][0]) + 0.2)
            self.sleep(pause)
            waited += pause


pacer = Pacer(settings.llm_tpm)
ANSWER_TOKENS = 1200


def estimate_tokens(payload) -> int:
    text = " ".join(str(v) for v in payload.values()) if isinstance(payload, dict) else str(payload)
    return len(text) // 3 + 700 + ANSWER_TOKENS          # + the fixed instructions of the prompt


def invoke_patiently(chain, payload, waits: int = 8, sleep=time.sleep):
    """Invoke a chain, waiting out per-minute rate limits (HTTP 429) and brief network
    drops (up to three) instead of failing.

    Free tiers allow only a few thousand tokens per minute, so a long meeting is a queue of
    requests that must be paced. Other errors are raised unchanged.
    """
    for attempt in range(waits + 1):
        pacer.wait(estimate_tokens(payload))
        try:
            return chain.invoke(payload)
        except Exception as exc:
            if _daily_limit(exc):
                raise QuotaExhausted(DAILY_LIMIT) from None
            network = status_of(exc) is None and any(
                word in type(exc).__name__ for word in ("Connection", "Timeout"))
            if not (status_of(exc) == 429 or (network and attempt < 3)) or attempt == waits:
                raise
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            try:
                delay = float(headers.get("retry-after", 20))
            except (TypeError, ValueError):
                delay = 20.0
            delay = 6.0 if network else min(max(delay, 5.0), 90.0) + 1.0
            logging.getLogger("ramsetu").info("rate limited; waiting %.0fs (%d/%d)",
                                                 delay, attempt + 1, waits)
            sleep(delay)


def stream_patiently(chain, payload, waits: int = 3, sleep=time.sleep):
    """Stream a chain's output; if the request is rate limited before any text arrives,
    wait and start again (a short wait is better than an error in a chat)."""
    for attempt in range(waits + 1):
        started = False
        pacer.wait(estimate_tokens(payload))
        try:
            for piece in chain.stream(payload):
                started = True
                yield piece
            return
        except Exception as exc:
            if _daily_limit(exc):
                raise QuotaExhausted(DAILY_LIMIT) from None
            if started or status_of(exc) != 429 or attempt == waits:
                raise
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            try:
                delay = float(headers.get("retry-after", 15))
            except (TypeError, ValueError):
                delay = 15.0
            sleep(min(max(delay, 3.0), 60.0) + 1.0)
