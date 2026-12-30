"""Ramsetu - Streamlit UI. Business logic lives in src/."""
import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from src import cache, glossary, ui
from src.config import settings
from src.exporters import _md, _notes, to_docx, to_markdown, to_pdf
from src.llm import LLMConfigError, get_llm
from src.media import LANGUAGES, UploadError, transcribe_upload
from src.mom_generator import NOT_SPECIFIED, MinutesOfMeeting, MomError, generate_mom
from src.processing import build_documents, fmt_ts, has_speakers, transcript_text
from src.qa_chain import answer
from src.refine import RefineError, is_unclear, refine_transcript
from src.transcript import FathomError, get_transcript_for_link, parse_pasted_transcript
from src.fathom_media import download_fathom_media, label_speakers
from src.url_utils import parse_fathom_url
from src.vector_store import build_index, delete_index, get_retriever
from src.visuals import IMAGE_TYPES, is_screen, merge_screen, read_frame_list, read_images, read_video_screen, to_segments

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ramsetu")

FATHOM, UPLOAD, PASTE = "Fathom", "Upload", "Paste"
UPLOAD_TYPES = ["mp4", "mov", "mkv", "webm", "mp3", "m4a", "wav"]
MINUTES, ASK, TRANSCRIPT = "Minutes", "Ask the meeting", "Transcript"
STARTERS = ["What were the main topics?", "What decisions were made?", "What are the action items?",
            "What risks or concerns were raised?"]
KEYS = {"FATHOM_API_KEY": "Fathom API key", "GROQ_API_KEY": "Groq API key",
        "OPENROUTER_API_KEY": "OpenRouter API key"}
SOURCE_KEYS = ("source_id", "title", "kind", "segments", "original", "docs", "retriever", "stats",
               "speakers", "mom", "cleaned", "terms", "screen")

st.set_page_config(page_title="Ramsetu", page_icon=":clapper:", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)
ss = st.session_state
ss.setdefault("chat", [])
ss.setdefault("questions", 0)
ss.setdefault("sources", {})


def secret(name: str) -> str:
    """API key from the environment, else from this browser session only."""
    return os.getenv(name) or ss.get("key_" + name, "")


def current_llm():
    return get_llm(provider, secret("GROQ_API_KEY" if provider == "groq" else "OPENROUTER_API_KEY"))


def reset_source() -> None:
    for name in SOURCE_KEYS:
        ss.pop(name, None)
    ss.chat, ss.questions, ss.sources = [], 0, {}


def load_minutes(source_id: str):
    """Minutes saved by an earlier run for this exact transcript, if any."""
    saved = cache.load(source_id + "_mom")
    try:
        return MinutesOfMeeting.model_validate(saved) if saved else None
    except ValueError:
        return None


@st.cache_resource
def bg_pool() -> ThreadPoolExecutor:
    """One shared worker for slide reading, so reruns do not leak threads."""
    return ThreadPoolExecutor(max_workers=1)


def process(source: str, url: str, upload, pasted: str, language: str, cleanup: bool, terms: str,
            read_screen: bool = True, images=(), improve: bool = False) -> None:
    """Fetch or create the transcript, read slides/screens, then index it. Raises user-safe errors."""
    original, stats, cleaned = None, {}, False
    screen = {"notes": [], "seen": 0, "read": 0, "failed": 0}
    steps = iter(range(1, 20))
    screen_job = None
    background = bg_pool()
    key = secret("GROQ_API_KEY" if provider == "groq" else "OPENROUTER_API_KEY")
    with st.status("Processing your meeting", expanded=True) as status:
        def step(text: str) -> None:
            st.write(f"**Step {next(steps)}** · {text}")

        fathom_turns, label, frames = None, source, None
        if source == FATHOM:
            step("Finding the recording in Fathom and fetching its transcript")
            token = parse_fathom_url(url)
            source_id, title, segments = get_transcript_for_link(token, secret("FATHOM_API_KEY"))
            fathom_turns = segments
            if improve:
                step("Downloading the recording from the public link")
                bar = st.progress(0.0)
                upload, frames = download_fathom_media(token, progress=bar.progress,
                                                       want_frames=read_screen)
                source = UPLOAD          # from here on it is handled like an uploaded recording
        if source == UPLOAD:        # also reached by a Fathom link whose recording was downloaded
            passes = len(LANGUAGES[language])
            if read_screen:       # slide reading runs alongside transcription (independent work)
                digest = hashlib.sha256(upload.getbuffer()).hexdigest()[:16]
                if frames is not None:           # a Fathom recording: the frames are already taken
                    screen_job = background.submit(read_frame_list, frames, provider, key,
                                                   "fathom_" + digest)
                else:
                    screen_job = background.submit(read_video_screen, upload, provider, key,
                                                   "upload_" + digest)
            step("Transcribing the audio"
                 + (f" ({passes} passes for better coverage, run in parallel)" if passes > 1 else ""))
            bar = st.progress(0.0)
            source_id, versions, stats = transcribe_upload(
                upload, secret("GROQ_API_KEY"), language, progress=bar.progress)
            segments = original = versions[0]
            if fathom_turns:
                versions = [label_speakers(v, fathom_turns) for v in versions]
                segments = original = versions[0]
            else:
                title = os.path.splitext(os.path.basename(upload.name))[0][:120] or "Uploaded recording"
        elif source == PASTE:
            segments = parse_pasted_transcript(pasted)
            source_id = "paste_" + hashlib.sha256(pasted.encode("utf-8", "ignore")).hexdigest()[:16]
            title = "Pasted transcript"

        video_notes, extra_notes = [], []
        if source == UPLOAD and read_screen:
            step("Collecting the slides and shared screens read from the video")
            found = screen_job.result()
            video_notes = found["notes"]
            screen = {k: found.get(k, 0) for k in ("seen", "read", "failed")} | {"notes": []}
            if not found.get("video", True):
                st.write("No video track in this file, so there is nothing to read on screen")
        if images:
            step("Reading the uploaded slides and screenshots")
            bar = st.progress(0.0)
            found = read_images(images, provider, key, progress=bar.progress)
            extra_notes = found["notes"]
            for k in ("seen", "read", "failed"):
                screen[k] += found[k]
        all_notes = [*video_notes, *extra_notes]
        screen["notes"] = all_notes
        auto = glossary.terms_from_text([n["text"] for n in all_notes])
        everything = glossary.combine(terms, auto)

        if source == UPLOAD:
            if cleanup:
                step("Cleaning up the transcript into English "
                     "(waits for the model's rate limit, so this can take several minutes)")
                # "v3": clean-up prompt version; the key also covers the terms and the screen text,
                # so a change to either cleans the transcript again.
                seen = "|".join(n["text"] for n in video_notes)
                source_id += "c" + hashlib.sha256(
                    ("v3|" + everything + "|" + seen).encode("utf-8", "ignore")).hexdigest()[:8]
                saved = cache.segments_from_json(cache.load(source_id))
                if saved:
                    st.write("Found the cleaned transcript from an earlier run")
                    segments = saved
                else:
                    bar = st.progress(0.0)
                    segments = refine_transcript(versions, current_llm(), everything,
                                                 progress=bar.progress, screen_notes=video_notes)
                    cache.save(source_id, cache.segments_to_json(segments))
                cleaned = True
            else:
                step("Clean-up skipped")
            if fathom_turns:                     # clean-up drops names: put Fathom's back, by time
                segments = label_speakers(segments, fathom_turns)
        if all_notes:
            segments = merge_screen(segments, to_segments(all_notes))
            source_id += "s" + hashlib.sha256(
                "|".join(n["text"] for n in all_notes).encode("utf-8", "ignore")).hexdigest()[:8]
        try:
            glossary.remember(terms, auto)
        except Exception as exc:
            log.warning("glossary save failed: %s", type(exc).__name__)

        step("Building the search index")
        docs = build_documents(segments, source_id)
        if not docs:
            raise ValueError("Nothing in this recording could be understood well enough to use.")
        store = build_index(source_id, docs)
        reset_source()
        ss.update(source_id=source_id, title=title, kind=label, segments=segments, original=original,
                  docs=docs, retriever=get_retriever(store, docs), stats=stats, cleaned=cleaned,
                  speakers=has_speakers(segments), mom=load_minutes(source_id), terms=everything,
                  screen=screen)
        log.info("source processed: kind=%s id=%s chunks=%d", label, source_id, len(docs))
        status.update(label="Ready", state="complete")


# ====================================================================== sidebar
with st.sidebar:
    st.markdown(ui.BRAND, unsafe_allow_html=True)
    st.markdown(ui.label("New meeting"), unsafe_allow_html=True)
    # TEMP-DISABLED (paste transcript): put PASTE back in the list below to restore the option.
    source = st.segmented_control("Source", [FATHOM, UPLOAD], default=UPLOAD,
                                  label_visibility="collapsed") or UPLOAD
    url, upload, pasted, language, cleanup, read_screen = "", None, "", "English", False, True
    improve = False
    if source == FATHOM:
        url = st.text_input("Fathom recording link", placeholder="https://fathom.video/share/...")
        st.caption("Public 'Anyone with the link' share links work; no API key needed.")
        # Re-listening is now the only path for Fathom links: Fathom's own transcript is often wrong
        # for Hindi or mixed-language meetings, so the audio is always transcribed again (Fathom's
        # text is used only for the speaker names). Uncomment the toggle to make it optional again.
        # improve = st.toggle("Re-listen to the audio and read the screen", value=True,
        #                     help="Fathom's own transcript is often wrong for Hindi or mixed-language "
        #                          "meetings. This downloads the recording from the public link, "
        #                          "transcribes the audio again, keeps Fathom's speaker names, and reads "
        #                          "slides and shared screens. Slower, much more accurate.")
        improve = True
        st.caption("The audio is transcribed again for accuracy; Fathom's speaker names are kept.")
    if source == UPLOAD or (source == FATHOM and improve):
        if source == UPLOAD:
            upload = st.file_uploader("Video or audio file", type=UPLOAD_TYPES,
                                      help=f"Up to {settings.max_upload_mb} MB")
        names = list(LANGUAGES)
        language = st.selectbox("Spoken language", names, index=names.index("Hindi / Hinglish"),
                                help="Choosing the right language matters more than anything else "
                                     "for transcript accuracy.")
        cleanup = st.toggle("Clean up into English", value=language != "English",
                            help="Rewrites the raw recogniser output as readable English and marks "
                                 "anything that could not be understood as [unclear]. Slower.")
        read_screen = st.toggle("Read slides and shared screens", value=settings.screen_reading,
                                help="Takes a picture at every slide or screen change, reads the text "
                                     "on it and adds it to the transcript, the minutes and the chat. "
                                     "The pictures are sent to the AI provider. Only for video.")
    # TEMP-DISABLED (paste transcript): uncomment to restore the option.
    # elif source == PASTE:
    #     pasted = st.text_area("Transcript text", height=180,
    #                           placeholder="[00:01:20] Priya: Let's start with the release plan...")
    images = st.file_uploader(
        "Slides or screenshots (optional)", type=IMAGE_TYPES, accept_multiple_files=True,
        help=f"Up to {settings.max_images} images, {settings.max_image_mb} MB each. Their text is read "
             "and used like text shown on screen. Works with every source above. Images are sent "
             "to the AI provider.") or []
    terms = st.text_input("Names and terms (recommended)", value=", ".join(glossary.saved_terms()[:40]),
                          placeholder="AMS, HRMS, Priya, Zedon",
                          help="People, products, screens, buttons and email addresses mentioned in the "
                               "meeting. Used by the transcript clean-up, the minutes and the chat to "
                               "spell mis-heard words correctly. Terms found on slides and earlier "
                               "meetings are added automatically.")
    clicked = st.button("Process meeting", type="primary", width="stretch")

    # Settings section hidden on request: the provider and API keys now come from .env only.
    # st.markdown(ui.label("Settings"), unsafe_allow_html=True)
    # providers = ["groq", "openrouter"]
    # provider = st.selectbox("AI provider", providers, index=providers.index(settings.llm_provider))
    # with st.expander("API keys"):
    #     for name, text in KEYS.items():
    #         if os.getenv(name):
    #             st.caption(f"{text}: set in environment")
    #         else:
    #             st.text_input(text, type="password", key="key_" + name,
    #                           help="Kept in this browser session only; never written to disk.")
    provider = settings.llm_provider
    st.caption("Light or dark theme: menu (top right) > Settings.")
    if glossary.saved_terms() and st.button("Forget saved terms", width="stretch"):
        glossary.forget()
        st.rerun()
    if "docs" in ss and st.button("Delete this meeting's data", width="stretch"):
        try:
            delete_index(ss.source_id)
        except Exception as exc:
            log.warning("index delete failed: %s", type(exc).__name__)
        # Uploads: remove every cached result for this file; others: just the saved minutes.
        cache.delete_prefix("_".join(ss.source_id.split("_")[:2]) if ss.source_id.startswith("upload_")
                            else ss.source_id + "_mom")
        reset_source()
        st.rerun()

# ====================================================================== processing
if clicked:
    if not (url or upload or pasted.strip()):
        # TEMP-DISABLED (paste transcript): original message below.
        # st.error("Add a Fathom link, a file or transcript text in the sidebar first.")
        st.error("Add a Fathom link or a file in the sidebar first.")
    else:
        try:
            process(source, url, upload, pasted, language, cleanup, terms, read_screen, images, improve)
            st.rerun()
        except (ValueError, FathomError, UploadError, RefineError, LLMConfigError) as exc:
            st.error(str(exc))                              # canned, user-safe messages only
        except Exception as exc:
            log.error("processing failed: %s", type(exc).__name__)
            st.error("Could not process this input. Please check it and try again.")

# ====================================================================== empty state
if "docs" not in ss or "segments" not in ss:
    if "docs" in ss:                                        # stale session from an older code version
        reset_source()
    st.markdown(ui.hero(), unsafe_allow_html=True)
    st.stop()

# ====================================================================== meeting header
segments = ss.segments
spoken = [s for s in segments if not is_screen(s.text)]
usable = [s for s in spoken if not is_unclear(s.text)]
unclear = sum(1 for s in spoken if s.quality == "low")
clarity = round(100 * (1 - unclear / len(spoken))) if spoken else 0
duration = ss.stats.get("duration") or (spoken[-1].start if spoken else 0)
screen = ss.get("screen") or {}

chips = [(ss.kind, "brand")]
if duration:
    chips.append((fmt_ts(duration), ""))
chips.append((f"{len(usable)} lines", ""))
chips.append(("Speaker names", "ok") if ss.speakers else ("No speaker names", ""))
if ss.cleaned:
    chips.append(("Cleaned into English", "ok"))
if screen.get("read"):
    chips.append((f"{screen['read']} screens read", "ok"))
chips.append((f"{clarity}% clear", "ok" if clarity >= 80 else "warn"))
st.markdown(ui.page_head(ss.title, chips), unsafe_allow_html=True)
# TEMP-DISABLED (transcript view): put TRANSCRIPT back in the list below to restore the tab.
view = st.segmented_control("View", [MINUTES, ASK], default=MINUTES, key="view",
                            label_visibility="collapsed") or MINUTES
if screen.get("failed"):
    st.warning(f"{screen['failed']} of {screen['seen']} slide or screen pictures could not be read "
               "(provider limit or network), so some on-screen text is missing. Process the meeting "
               "again later to retry.")
if view != ASK and clarity < 80:
    st.warning(f"About {100 - clarity}% of this recording could not be understood clearly. The minutes "
               "and answers cover only what was understood, so check them against the recording. "
               "A Fathom link or a clearer recording gives much better results.")

# ====================================================================== minutes
if view == MINUTES:
    mom = ss.get("mom")
    left, right = st.columns([3, 1])
    left.caption("AI-generated minutes can contain mistakes. Decisions and action items are checked "
                 "against a quote from the transcript; anything unmatched is marked for review.")
    if right.button("Regenerate minutes" if mom else "Generate minutes", type="primary", width="stretch"):
        try:
            bar = st.progress(0.0, "Reading the meeting. On free API tiers this takes a few minutes.")
            ss.mom = generate_mom(ss.docs, current_llm(), has_speakers=ss.speakers, progress=bar.progress,
                                  terms=ss.get("terms", ""))
            cache.save(ss.source_id + "_mom", ss.mom.model_dump())
            bar.empty()
            st.rerun()
        except (LLMConfigError, MomError) as exc:
            st.error(str(exc))
        except Exception as exc:
            log.error("mom failed: %s", type(exc).__name__)
            st.error("The AI service could not generate minutes right now. Please try again.")

    if not mom:
        st.markdown(ui.card("No minutes yet", ["Generate detailed Minutes of Meeting: summary, discussion "
                                               "by topic, decisions, action items, "
                                               "risks, key figures and follow-ups."]), unsafe_allow_html=True)
    else:
        review = sum(1 for i in [*mom.decisions, *mom.action_items] if not i.verified)
        st.markdown(ui.kpis([
            ("Topics", len(mom.discussion), "discussed"),
            ("Decisions", len(mom.decisions), "agreed"),
            ("Action items", len(mom.action_items), "to do"),
            ("Needs review", review, "no matching quote" if review else "all matched to a quote"),
        ]), unsafe_allow_html=True)

        meta = []
        if mom.meeting_date.strip() and mom.meeting_date != NOT_SPECIFIED:
            meta.append(f"Meeting date: {mom.meeting_date}")
        if mom.attendees:
            meta.append("Attendees: " + ", ".join(mom.attendees))
        if mom.people_mentioned:
            meta.append("People mentioned: " + ", ".join(mom.people_mentioned))
        paragraphs = [p.strip() for p in mom.summary.split("\n\n") if p.strip()]
        objective = [f"Objective: {mom.objective}"] if mom.objective != NOT_SPECIFIED else []
        st.markdown(ui.card(mom.title, objective + paragraphs + meta), unsafe_allow_html=True)

        st.markdown(ui.section("Key discussion points"), unsafe_allow_html=True)
        if not mom.discussion:
            st.caption("None recorded")
        for number, topic in enumerate(mom.discussion, 1):
            with st.expander(f"{number}. {topic.topic}", expanded=number <= 2):
                st.markdown("\n".join(f"- {_md(point)}" for point in topic.details))

        st.markdown(ui.section("Important decisions"), unsafe_allow_html=True)
        if not mom.decisions:
            st.caption("No explicit decisions were found in the transcript.")
        for decision in mom.decisions:
            details = [f"Decided by {decision.decided_by}" if decision.decided_by != NOT_SPECIFIED else "",
                       f"Why: {decision.rationale}" if decision.rationale != NOT_SPECIFIED else ""]
            st.markdown(ui.item(decision.decision, details, "", not decision.verified),
                        unsafe_allow_html=True)

        st.markdown(ui.section("Action items"), unsafe_allow_html=True)
        if mom.action_items:
            st.dataframe(
                [{"Task": a.task + (f" - {a.context}" if a.context.strip() else ""),
                  "Topic": a.topic or "General", "Owner": a.owner,
                  "Deadline": a.deadline, "Priority": a.priority,
                  "Check": "Matched to quote" if a.verified else "Needs review"}
                 for a in mom.action_items],
                width="stretch", hide_index=True,
                column_config={"Task": st.column_config.TextColumn(width="large")})
        else:
            st.caption("No action items were found in the transcript.")

        col1, col2, col3 = st.columns(3)
        col1.markdown(ui.card("Risks and concerns", bullets=mom.risks_and_concerns), unsafe_allow_html=True)
        col2.markdown(ui.card("Key facts and figures", bullets=mom.key_facts_and_figures),
                      unsafe_allow_html=True)
        col3.markdown(ui.card("Follow-ups and open questions", bullets=mom.follow_up_tasks),
                      unsafe_allow_html=True)
        if mom.next_meeting.strip() and mom.next_meeting != NOT_SPECIFIED:
            st.markdown(ui.card("Next meeting", [mom.next_meeting]), unsafe_allow_html=True)
        for note in _notes(mom)[:-1]:
            st.caption(note)

        st.markdown(ui.section("Export"), unsafe_allow_html=True)
        markdown = to_markdown(mom, ss.title)
        d1, d2, d3, _ = st.columns([1, 1, 1, 2])
        d1.download_button("Markdown", markdown, "minutes.md", "text/markdown", width="stretch")
        d2.download_button(
            "Word (.docx)", to_docx(mom, ss.title), "minutes.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document", width="stretch")
        d3.download_button("PDF", to_pdf(mom, ss.title), "minutes.pdf", "application/pdf", width="stretch")

# ====================================================================== chat
elif view == ASK:
    def show_sources(sources) -> None:
        if not sources:
            return
        with st.expander(f"Sources · {len(sources)} passages"):
            for stamp, speakers, text in sources:
                st.markdown(ui.chips([(stamp, "brand")] + ([(speakers, "")] if speakers else [])),
                            unsafe_allow_html=True)
                st.text(text)

    question = None
    _, mid, _ = st.columns([1, 7, 1])
    with mid:
        if not ss.chat:
            st.markdown(ui.chat_empty(), unsafe_allow_html=True)
            columns = st.columns(2)
            for index, starter in enumerate(STARTERS):
                if columns[index % 2].button(starter, key=f"starter_{index}", width="stretch"):
                    question = starter
        else:
            if st.columns([5, 1])[1].button("New chat", width="stretch"):
                ss.chat, ss.sources = [], {}
                st.rerun()
        for index, (role, text) in enumerate(ss.chat):
            with st.chat_message(role):
                st.markdown(text)
                show_sources(ss.sources.get(index))

    # Not inside a container, so Streamlit pins it to the bottom of the page.
    question = st.chat_input("Ask anything about this meeting",
                             max_chars=settings.max_question_chars) or question
    if question:
        with mid:
            st.chat_message("user").markdown(question)
            if ss.questions >= settings.max_questions_per_session:
                st.warning("Question limit for this session reached. Process the meeting again to continue.")
            else:
                try:
                    with st.chat_message("assistant"):
                        with st.spinner("Searching the transcript"):
                            stream, found = answer(question, ss.chat, ss.retriever, current_llm())
                        reply = st.write_stream(stream)
                        sources = [(d.metadata.get("timestamp", "n/a"), d.metadata.get("speakers", ""),
                                    d.page_content[:700]) for d in found]
                        show_sources(sources)
                    ss.chat += [("user", question), ("assistant", reply)]
                    ss.sources[len(ss.chat) - 1] = sources
                    ss.questions += 1
                except LLMConfigError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    log.error("qa failed: %s", type(exc).__name__)
                    st.error("The AI service could not answer right now (rate limit or network). "
                             "Please try again.")

# ====================================================================== transcript
# TEMP-DISABLED (transcript view): uncomment this block to restore the tab.
# elif view == TRANSCRIPT:
#     c1, c2, c3 = st.columns([3, 2, 1.4])
#     query = c1.text_input("Search", placeholder="Search the transcript", label_visibility="collapsed")
#     show_original = bool(ss.original) and ss.cleaned and c2.toggle(
#         "Show raw recogniser output", help="The unedited speech-recognition text, before clean-up.")
#     shown = ss.original if show_original else segments
#     c3.download_button("Download .txt", transcript_text(shown), "transcript.txt", "text/plain",
#                        width="stretch")
#     html, matches = ui.transcript_html(shown, query)
#     if query:
#         st.caption(f"{matches} matching line(s)")
#     with st.container(height=560, border=True):
#         st.markdown(html, unsafe_allow_html=True)
