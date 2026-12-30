"""Hugging Face embeddings + FAISS (in memory) or ChromaDB (persisted), with hybrid retrieval.

FAISS indexes are kept in memory only: LangChain's FAISS persistence uses pickle, which we
avoid. Choose VECTOR_BACKEND=chroma when indexes must survive a restart.
"""
import math
import re
from collections import Counter
from functools import lru_cache

from .config import settings

_SOURCE_ID = re.compile(r"^[A-Za-z0-9_]{1,48}$")
_STOP = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "and", "or", "in", "on", "for",
         "it", "that", "this", "what", "who", "when", "where", "why", "how", "did", "do", "does",
         "about", "with", "be", "been", "will", "would", "should", "can", "could", "they", "we"}


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    common = {"model_name": settings.embedding_model,
              "encode_kwargs": {"normalize_embeddings": True}}
    try:        # use the cached copy without contacting the Hub (fast, works offline)
        return HuggingFaceEmbeddings(model_kwargs={"local_files_only": True}, **common)
    except Exception:
        return HuggingFaceEmbeddings(**common)      # first run: download the model


def _check(source_id: str) -> str:
    if not _SOURCE_ID.match(source_id or ""):
        raise ValueError("Invalid source id.")
    return source_id


def _chroma(source_id: str):
    from langchain_chroma import Chroma
    return Chroma(collection_name=f"src_{_check(source_id)}", embedding_function=get_embeddings(),
                  persist_directory=settings.chroma_dir)


def build_index(source_id: str, docs, backend: str | None = None):
    """Embed the chunks and return a vector store (reusing a persisted Chroma collection)."""
    backend = backend or settings.vector_backend
    if backend == "chroma":
        store = _chroma(source_id)
        if not store.get(limit=1)["ids"]:
            store.add_documents(docs)
        return store
    from langchain_community.vectorstores import FAISS
    _check(source_id)
    return FAISS.from_documents(docs, get_embeddings())


def delete_index(source_id: str, backend: str | None = None) -> None:
    """Remove persisted data for a source (FAISS is memory-only, nothing to delete)."""
    if (backend or settings.vector_backend) == "chroma":
        _chroma(source_id).delete_collection()


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower(), flags=re.UNICODE) if w not in _STOP]


class KeywordIndex:
    """Small BM25 index: finds chunks that contain the exact words of the question
    (names, numbers, product terms) which meaning-based search can miss."""

    def __init__(self, docs, k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.counts = [Counter(_words(d.page_content)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = (sum(self.lengths) / len(docs)) if docs else 0.0
        frequency = Counter(word for c in self.counts for word in c)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in frequency.items()}

    def search(self, query: str, k: int) -> list:
        terms = _words(query)
        scored = []
        for index, counts in enumerate(self.counts):
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.average or 1))
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scored.append((score, index))
        return [self.docs[i] for _, i in sorted(scored, reverse=True)[:k]]


class HybridRetriever:
    """Meaning-based search + keyword search, fused by rank, plus neighbouring context."""

    def __init__(self, store, docs):
        self.docs = docs
        self.keyword = KeywordIndex(docs)
        self.semantic = store.as_retriever(
            search_type="mmr", search_kwargs={"k": settings.top_k, "fetch_k": max(20, settings.top_k * 4)})

    def invoke(self, query: str) -> list:
        scores, by_position = Counter(), {}
        for results in (self.semantic.invoke(query), self.keyword.search(query, settings.top_k)):
            for rank, doc in enumerate(results):
                position = doc.metadata.get("position", id(doc))
                scores[position] += 1.0 / (60 + rank)          # reciprocal rank fusion
                by_position[position] = doc
        best = [p for p, _ in scores.most_common(settings.top_k)]
        chosen = set(best)
        for position in best[:2]:                              # context around the top hits
            if isinstance(position, int):
                chosen.update(p for p in (position - 1, position + 1) if 0 <= p < len(self.docs))
        ordered = sorted(chosen, key=lambda p: p if isinstance(p, int) else 10**9)
        return [self.docs[p] if isinstance(p, int) and p < len(self.docs) else by_position[p]
                for p in ordered]


def get_retriever(store, docs):
    return HybridRetriever(store, docs)
