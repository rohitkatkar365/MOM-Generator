"""Minutes of Meeting.

The transcript is processed in small batches. Each batch is turned into structured, detailed
notes; the notes are merged in code (no detail is lost and no single request grows with the
length of the meeting); a final small request writes the title, objective and summary. Every
request stays within a low tokens-per-minute budget such as Groq's free tier.

Accuracy controls: every decision and action item must carry a verbatim quote from the
transcript, which is checked in code; figures are checked against the transcript; items that
cannot be matched are flagged for review rather than presented as fact. Each part's notes
are re-checked against the transcript by a second request (MOM_REVIEW), later parts are told
what was already noted, and a topic that continues in a later part joins its earlier section.
"""
import json
import logging
import re
from difflib import SequenceMatcher

from pydantic import BaseModel, Field

from .config import settings
from .llm import LLMConfigError, invoke_patiently
from .prompts import (MOM_EXTRACT_PROMPT, MOM_OVERVIEW_PROMPT, MOM_REVIEW_PROMPT, MOM_TASKS_PROMPT,
                      SPEAKERS_KNOWN, SPEAKERS_UNKNOWN)
from .refine import clean_terms

log = logging.getLogger("ramsetu")
NOT_SPECIFIED = "Not specified"


class MomError(Exception):
    """Raised with a message that is safe to show to the user."""


class DiscussionTopic(BaseModel):
    topic: str = Field(description="Name of the topic discussed")
    details: list[str] = Field(default_factory=list, description=(
        "2-6 short points (one sentence each): what is to be done, exact names, numbers, conclusions"))


class Decision(BaseModel):
    decision: str = Field(description="What was agreed")
    rationale: str = Field(default=NOT_SPECIFIED, description="Why it was decided, if stated")
    decided_by: str = Field(default=NOT_SPECIFIED, description="Who made or confirmed it, if stated")
    evidence: str = Field(default="", description="Exact words from the transcript that prove it")
    verified: bool = Field(default=True, description="Leave true; set by the system")


class ActionItem(BaseModel):
    task: str = Field(description="What has to be done, specific enough to act on")
    owner: str = Field(default=NOT_SPECIFIED, description="Person responsible, only if stated")
    deadline: str = Field(default=NOT_SPECIFIED, description="Due date, only if mentioned")
    priority: str = Field(default=NOT_SPECIFIED, description="High, Medium or Low, only if evident")
    context: str = Field(default="", description="Background or dependency needed to do the task")
    topic: str = Field(default="", description="Discussion topic the task came from; set by the system")
    evidence: str = Field(default="", description="Exact words from the transcript that prove it")
    verified: bool = Field(default=True, description="Leave true; set by the system")


class AlignedTask(BaseModel):
    index: int = Field(description="Index of the task, copied from the input")
    topic: str = Field(default="General", description="Topic name copied from the topic list")
    task: str = Field(description="One clear action starting with a verb")
    owner: str = Field(default=NOT_SPECIFIED)
    deadline: str = Field(default=NOT_SPECIFIED)
    priority: str = Field(default=NOT_SPECIFIED)
    context: str = Field(default="")


class TaskAlignment(BaseModel):
    tasks: list[AlignedTask] = Field(default_factory=list)


class BatchNotes(BaseModel):
    """Detailed notes for one part of the transcript."""
    meeting_date: str = Field(default=NOT_SPECIFIED, description="Date of the meeting, if mentioned")
    attendees: list[str] = Field(default_factory=list, description="People who speak")
    people_mentioned: list[str] = Field(default_factory=list, description="People named, not speaking")
    discussion: list[DiscussionTopic] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    risks_and_concerns: list[str] = Field(default_factory=list)
    key_facts_and_figures: list[str] = Field(default_factory=list)
    follow_up_tasks: list[str] = Field(default_factory=list)
    next_meeting: str = Field(default=NOT_SPECIFIED, description="Next meeting, if mentioned")


class Overview(BaseModel):
    title: str = Field(description="Short, specific meeting title")
    objective: str = Field(default=NOT_SPECIFIED, description="Purpose / agenda of the meeting")
    summary: str = Field(description="Short summary: one paragraph of 3-4 sentences")


class MinutesOfMeeting(BatchNotes):
    title: str = Field(default="Meeting")
    objective: str = Field(default=NOT_SPECIFIED)
    summary: str = Field(default="")
    removed_facts: int = Field(default=0, description="Figures dropped: not found in transcript")


# ------------------------------------------------------------------ batching
def batches(docs, max_chars: int | None = None):
    """Yield groups of chunks whose combined text fits one LLM call."""
    max_chars = max_chars or settings.mom_batch_chars
    batch, size = [], 0
    for doc in docs:
        if batch and size + len(doc.page_content) > max_chars:
            yield batch
            batch, size = [], 0
        batch.append(doc)
        size += len(doc.page_content)
    if batch:
        yield batch


def _text(group) -> str:
    return "\n".join(f"[{d.metadata.get('timestamp', 'n/a')}] {d.page_content}" for d in group)


# ------------------------------------------------------------------ verification
def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def is_supported(evidence: str, source: str) -> bool:
    """True when the quoted evidence really appears in the source text.

    Allows small differences (punctuation, a dropped word) but requires a long continuous
    run of the same words, so a paraphrase or an invented quote does not pass.
    """
    quote, text = _tokens(evidence), _tokens(source)
    if len(quote) < 3 or not text:
        return False
    match = SequenceMatcher(None, text, quote, autojunk=False).find_longest_match(
        0, len(text), 0, len(quote))
    return match.size >= max(3, int(0.6 * len(quote)))


def figures_supported(fact: str, source_numbers: set[str]) -> bool:
    """Every number in the fact must occur in the transcript."""
    return all(number in source_numbers for number in re.findall(r"\d+", fact))


def verify_notes(notes: BatchNotes, source: str) -> tuple[BatchNotes, int]:
    """Flag decisions/actions whose quote is not in the transcript; drop unsupported figures."""
    for item in [*notes.decisions, *notes.action_items]:
        item.verified = is_supported(item.evidence, source)
    spoken = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", " ", source)      # ignore timestamps
    numbers = set(re.findall(r"\d+", spoken))
    facts = [f for f in notes.key_facts_and_figures if figures_supported(f, numbers)]
    removed = len(notes.key_facts_and_figures) - len(facts)
    notes.key_facts_and_figures = facts
    return notes, removed


# ------------------------------------------------------------------ merging
def _key(text: str) -> str:
    return re.sub(r"[^\w]+", "", str(text).lower(), flags=re.UNICODE)


def _unique(items, key=_key):
    seen, out = set(), []
    for item in items:
        k = key(item)
        if k and k not in seen:
            seen.add(k)
            out.append(item)
    return out


def _first_known(values) -> str:
    return next((v for v in values if v and v.strip() and v.strip() != NOT_SPECIFIED), NOT_SPECIFIED)


def merge_topics(parts: list[BatchNotes]) -> list[DiscussionTopic]:
    """One section per topic name: a topic continued in a later part joins the earlier one."""
    merged: dict[str, DiscussionTopic] = {}
    for topic in (t for p in parts for t in p.discussion):
        points = [d for d in topic.details if str(d).strip()]
        if not topic.topic.strip() or not points:
            continue
        existing = merged.get(_key(topic.topic))
        if existing:
            existing.details = _unique([*existing.details, *points])
        else:
            merged[_key(topic.topic)] = topic.model_copy(update={"details": _unique(points)})
    return list(merged.values())


def notes_so_far(parts: list[BatchNotes], max_chars: int = 1800) -> str:
    """Compact list of what earlier parts already recorded, for the next part's request."""
    lines = []
    for topic in merge_topics(parts):
        lines.append(f"## {topic.topic[:120]}")
        lines += [f"- {d[:160]}" for d in topic.details]
    text = "\n".join(lines)
    return text[-max_chars:] if text else "(nothing yet)"


def merge_notes(parts: list[BatchNotes]) -> MinutesOfMeeting:
    """Combine per-batch notes in transcript order, dropping exact repeats."""
    attendees = _unique(a for p in parts for a in p.attendees)
    present = {_key(a) for a in attendees}
    return MinutesOfMeeting(
        meeting_date=_first_known(p.meeting_date for p in parts),
        attendees=attendees,
        people_mentioned=[m for m in _unique(m for p in parts for m in p.people_mentioned)
                          if _key(m) not in present],
        discussion=merge_topics(parts),
        decisions=_unique((d for p in parts for d in p.decisions), key=lambda d: _key(d.decision)),
        action_items=_unique((a for p in parts for a in p.action_items),
                             key=lambda a: _key(a.task) + "|" + _key(a.owner)),
        risks_and_concerns=_unique(r for p in parts for r in p.risks_and_concerns),
        key_facts_and_figures=_unique(f for p in parts for f in p.key_facts_and_figures),
        follow_up_tasks=_unique(f for p in parts for f in p.follow_up_tasks),
        next_meeting=_first_known(reversed([p.next_meeting for p in parts])),
    )


def outline(mom: MinutesOfMeeting, max_chars: int | None = None) -> str:
    """Compact outline for the overview request; shrinks detail until it fits the budget."""
    max_chars = max_chars or settings.mom_outline_chars
    for per_topic, clip in ((12, 220), (6, 200), (4, 220), (2, 160), (1, 120), (0, 0)):
        lines = ["Attendees: " + ", ".join(mom.attendees)] if mom.attendees else []
        lines.append("TOPICS:")
        for topic in mom.discussion:
            lines.append(f"- {topic.topic[:150]}")
            lines += [f"    * {d[:clip]}" for d in topic.details[:per_topic]]
        lines.append("DECISIONS (agreed):")
        lines += [f"- {d.decision[:200]}" for d in mom.decisions if d.verified]
        lines.append("ACTION ITEMS:")
        lines += [f"- {a.task[:160]} (owner: {a.owner}, deadline: {a.deadline})"
                  for a in mom.action_items if a.verified]
        lines.append("OPEN QUESTIONS:")
        lines += [f"- {f[:160]}" for f in mom.follow_up_tasks[:12]]
        text = "\n".join(lines)
        if len(text) <= max_chars:
            return text
    return text[:max_chars]


# ------------------------------------------------------------------ generation
def _structured(prompt, llm, schema, payload, what: str):
    """Invoke with schema-validated output; model output is untrusted, so retry once."""
    # Schema-constrained JSON first (the model cannot emit malformed output); tool calling
    # as the fallback for models that do not support it.
    for attempt, method in ((1, "json_schema"), (2, "function_calling")):
        try:
            result = invoke_patiently(prompt | llm.with_structured_output(schema, method=method), payload)
            if isinstance(result, schema):
                return result
        except LLMConfigError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            log.warning("mom %s attempt %d failed: %s %s", what, attempt, type(exc).__name__, status or "")
            if status == 413:
                raise MomError("This request is larger than the model's per-minute token limit. "
                               "Lower MOM_BATCH_CHARS in .env or switch LLM provider.") from None
            if status == 429 and attempt == 2:
                raise MomError("The model's rate limit was reached. Wait a minute and try again, "
                               "or switch LLM provider.") from None
    raise MomError("The model did not return valid minutes. Please try again or switch model.")


def _review(notes: BatchNotes, llm, payload: dict, index: int) -> BatchNotes:
    """Second pass: the model checks its own notes against the same transcript part.
    If the check fails (size or rate limit), the first-pass notes are kept."""
    try:
        return _structured(MOM_REVIEW_PROMPT, llm, BatchNotes,
                           {**payload, "notes": notes.model_dump_json(exclude={"meeting_date"})},
                           f"review {index}")
    except LLMConfigError:
        raise
    except Exception as exc:
        log.warning("mom review %d skipped: %s", index, type(exc).__name__)
        return notes


def apply_alignment(mom: MinutesOfMeeting, aligned: TaskAlignment) -> int:
    """Apply the agent's answer to the existing action items (evidence and verified are kept).

    Only task wording, topic, context and - when the person is known - owner are taken from the
    model. A topic must be one of the real topic names. Returns how many items were updated."""
    topics = {_key(t.topic): t.topic for t in mom.discussion}
    people = {_key(p) for p in [*mom.attendees, *mom.people_mentioned]}
    done = set()
    for row in aligned.tasks:
        if not 0 <= row.index < len(mom.action_items) or row.index in done:
            continue
        done.add(row.index)
        item = mom.action_items[row.index]
        item.topic = topics.get(_key(row.topic), "General")
        if row.task.strip():
            item.task = row.task.strip()
        item.context = row.context.strip()
        for field in ("deadline", "priority"):
            value = getattr(row, field).strip()
            if value and (getattr(item, field) == NOT_SPECIFIED or value == getattr(item, field)):
                setattr(item, field, value)
        owner = row.owner.strip()
        if owner and (item.owner == NOT_SPECIFIED or _key(owner) in people or _key(owner) == _key(item.owner)):
            item.owner = owner
    for index, item in enumerate(mom.action_items):
        if index not in done:
            item.topic = item.topic or "General"
    return len(done)


def align_tasks(mom: MinutesOfMeeting, llm) -> None:
    """Agent step: clean each action item and link it to its discussion topic.
    If the request fails, the tasks are left as extracted."""
    if not mom.action_items:
        return
    tasks = [{"index": i, "task": a.task, "owner": a.owner, "deadline": a.deadline,
              "priority": a.priority, "context": a.context, "quote": a.evidence[:300]}
             for i, a in enumerate(mom.action_items)]
    payload = {"topics": "\n".join(f"- {t.topic[:150]}" for t in mom.discussion) or "(none)",
               "tasks": json.dumps(tasks, ensure_ascii=False)}
    try:
        aligned = _structured(MOM_TASKS_PROMPT, llm, TaskAlignment, payload, "task alignment")
        apply_alignment(mom, aligned)
    except LLMConfigError:
        raise
    except Exception as exc:
        log.warning("mom task alignment skipped: %s", type(exc).__name__)


def generate_mom(docs, llm, has_speakers: bool = True, progress=None, terms: str = "") -> MinutesOfMeeting:
    groups = list(batches(docs))
    if not groups:
        raise MomError("There is no transcript to summarise.")
    note = SPEAKERS_KNOWN if has_speakers else SPEAKERS_UNKNOWN
    known = clean_terms(terms) or "none given"
    passes = 2 if settings.mom_review else 1
    steps, parts, removed = passes * len(groups) + 1 + int(settings.mom_align_tasks), [], 0
    for index, group in enumerate(groups, 1):
        source = _text(group)
        payload = {"transcript": source, "part": index, "parts": len(groups), "speaker_note": note,
                   "terms": known, "earlier": notes_so_far(parts)}
        notes = _structured(MOM_EXTRACT_PROMPT, llm, BatchNotes, payload, f"extract {index}")
        if settings.mom_review:
            if progress:
                progress((passes * (index - 1) + 1) / steps)
            draft = {_key(i.evidence) for i in [*notes.decisions, *notes.action_items]}
            notes = _review(notes, llm, payload, index)
            # The review may fix items; anything it adds must come with a real quote.
            keep = lambda i: _key(i.evidence) in draft or is_supported(i.evidence, source)
            notes.decisions = [d for d in notes.decisions if keep(d)]
            notes.action_items = [a for a in notes.action_items if keep(a)]
        if not has_speakers:
            notes.people_mentioned = _unique([*notes.attendees, *notes.people_mentioned])
            notes.attendees = []
        notes, dropped = verify_notes(notes, source)
        removed += dropped
        parts.append(notes)
        if progress:
            progress(passes * index / steps)
    mom = merge_notes(parts)
    mom.removed_facts = removed
    if settings.mom_align_tasks:
        align_tasks(mom, llm)
        if progress:
            progress((passes * len(groups) + 1) / steps)
    overview = _structured(MOM_OVERVIEW_PROMPT, llm, Overview, {"outline": outline(mom)}, "overview")
    mom.title, mom.objective, mom.summary = overview.title, overview.objective, overview.summary
    if progress:
        progress(1.0)
    unverified = sum(1 for i in [*mom.decisions, *mom.action_items] if not i.verified)
    log.info("mom generated: batches=%d topics=%d decisions=%d actions=%d unverified=%d",
             len(groups), len(mom.discussion), len(mom.decisions), len(mom.action_items), unverified)
    return mom
