"""History-aware, transcript-grounded question answering."""
from langchain_core.output_parsers import StrOutputParser

from .config import settings
from .llm import invoke_patiently, stream_patiently
from .prompts import CONDENSE_PROMPT, QA_PROMPT


def format_context(docs) -> str:
    return "\n\n".join(f"[{d.metadata.get('timestamp', 'n/a')}]\n{d.page_content}" for d in docs)


def _history_text(history, turns: int = 6) -> str:
    return "\n".join(f"{role}: {text[:1500]}" for role, text in history[-turns:])


def answer(question: str, history: list, retriever, llm):
    """Return (token_stream, source_docs). `history` is a list of (role, text) tuples."""
    question = " ".join(question.split())[: settings.max_question_chars]
    standalone = question
    if history:                                     # resolve "it", "that point", ...
        rewritten = invoke_patiently(CONDENSE_PROMPT | llm | StrOutputParser(),
                                     {"history": _history_text(history), "question": question}, waits=3)
        rewritten = " ".join(rewritten.split())
        if 0 < len(rewritten) <= settings.max_question_chars * 2:
            standalone = rewritten
    docs = retriever.invoke(standalone)
    chain = QA_PROMPT | llm | StrOutputParser()
    return stream_patiently(chain, {"context": format_context(docs), "question": standalone}), docs
