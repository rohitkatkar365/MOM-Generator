# Ramsetu

Ask questions about a meeting recording and generate detailed Minutes of Meeting (MOM) from it.

Besides the spoken words, Ramsetu reads what was **shown**: slides and shared screens in an uploaded
video, and slides or screenshots you upload with any source. Their text is added to the transcript
(as `[On screen]` lines), the minutes and the chat.

Three ways to load a meeting:

| Source | How the transcript is obtained | Speaker names | Keys needed |
|---|---|---|---|
| **Fathom** | Fathom API (`fathom.video/share/...` or `/calls/...`) | Yes | Fathom + LLM |
| **Upload** | ffmpeg + Whisper on Groq, then an LLM clean-up into English | No | Groq |
| **Paste** | Text you paste | If lines look like `Name: text` | LLM |

Stack: Streamlit, LangChain, Hugging Face embeddings (`all-MiniLM-L6-v2`, local CPU),
FAISS or ChromaDB, Groq or OpenRouter.

## How accuracy is handled

No setting makes speech recognition perfect, so the app is built to be honest about what it
could not hear rather than to fill gaps.

- **Transcript (uploads).** Long silences are skipped (Whisper invents text for silence),
  known hallucinations and loops are removed, and for Hindi/Hinglish the audio is transcribed
  twice (Whisper's Urdu and Hindi settings; in testing the Urdu setting recovered far more of
  the speech). The LLM then merges the versions into English and must write `[unclear]` for
  anything unintelligible. The header shows the share of lines that were understood.
- **Minutes.** Every decision and action item must carry a verbatim quote, which is checked
  against the transcript in code; unmatched items are marked "needs review". Figures whose
  numbers do not occur in the transcript are dropped. Without speaker labels, people are
  listed as "mentioned", never as attendees. Proposals and questions are not decisions.
- **Review pass.** Each part's notes are checked against the transcript by a
  second request.
- **Q&A.** Retrieval combines meaning-based and keyword search and adds neighbouring
  passages; answers must quote the transcript and cite timestamps, or say it was not discussed.
- **Slides and screens.** A picture is taken at every scene change in an uploaded video (at least
  one per 45 seconds, near-duplicates dropped, at most 40) and read by a vision model. The text is
  marked `[On screen]`, is never treated as speech, decision or attendance, and is used to confirm
  spellings and details; the minutes say "shown on screen" for facts that come only from it.
- **Learning names and terms.** The AI models cannot be retrained here. Accuracy instead improves
  by telling them the right spelling of the words speech recognition gets wrong: terms you type,
  terms found on slides and screens (acronyms, emails, recurring names), and terms remembered from
  earlier meetings (`data/cache/glossary.json`; "Forget saved terms" removes them). They are used
  by the clean-up, the minutes and the chat, and the minutes now write the known spelling
  (only evidence quotes stay word for word).
- **Best results:** use a Fathom link (speaker-labelled transcript) or a clear recording, pick
  the right spoken language, and list names and terms in the sidebar.

Free tier (the default tuning): requests are paced to `LLM_TOKENS_PER_MINUTE` (7000; set 0 on a paid
plan) so they wait for room instead of hitting 429 and sleeping 20-90 s; clean-up runs 2 requests at
once, slides are read at 20 pictures of at most 1024 px with 2 workers, and slide reading gives up at
the first rate-limit reply and the meeting continues without it. Groq also caps audio per hour, and
Hindi/Hinglish uploads use two transcription passes, so about 55 minutes of speech is the most per
hour.

Free-tier limits: Groq allows about 8,000 tokens per minute and caps the audio transcribed per hour,
so a 35-minute Hinglish upload takes roughly 10-15 minutes to process and a few more for
minutes. `MOM_BATCH_CHARS`, `REFINE_WINDOW_SECONDS`, `REFINE_WORKERS` and `GROQ_REASONING_EFFORT` tune this.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your keys
streamlit run app.py        # http://localhost:8501
```

Keys and the AI provider are read from `.env` only; the sidebar Settings section is commented out in `app.py`.

- **Fathom API key**: Fathom > User Settings > API Access. It can read only meetings you
  recorded or that were shared with your team, so links from other workspaces will not resolve.
  Use "Paste transcript" for those.
- **Groq API key**: console.groq.com. Required for uploads (Whisper), even if you answer
  questions with OpenRouter.
- **ffmpeg**: a system `ffmpeg` is used when present; otherwise the bundled `imageio-ffmpeg`
  binary is used, so no system install is needed.

## Configuration

All settings are environment variables (see `.env.example`); defaults are in `src/config.py`.

- `VECTOR_BACKEND=faiss` keeps the index in memory for the session (nothing on disk).
- `VECTOR_BACKEND=chroma` persists indexes in `data/chroma` so a meeting is not re-embedded.
- Slides/screens: `SCREEN_READING` (default on), `VISION_MODEL` / `VISION_MODEL_GROQ` (default
  `qwen/qwen3.8-27b`; with OpenRouter the OpenRouter model is used, so it must accept images),
  `MAX_FRAMES`, `FRAME_INTERVAL_SECONDS`, `SCENE_THRESHOLD_PERCENT`, `SCREEN_WORKERS`,
  `MAX_IMAGES`, `MAX_IMAGE_MB`.
- Upload limit: `MAX_UPLOAD_MB` and `maxUploadSize` in `.streamlit/config.toml` must match.

## Project layout

```
app.py                 Streamlit UI only
src/config.py          settings
src/url_utils.py       Fathom link validation
src/transcript.py      Fathom API client, pasted-transcript parser
src/media.py           upload validation, ffmpeg, Whisper, hallucination filter
src/refine.py          merge recogniser versions into clean English
src/visuals.py         video frames / screenshots -> on-screen text (vision model)
src/glossary.py        names and terms: from slides, typed, remembered
src/ui.py              stylesheet and HTML helpers (all values escaped)
src/processing.py      chunking with timestamp/speaker metadata
src/vector_store.py    embeddings, FAISS / Chroma, hybrid retrieval
src/llm.py             Groq / OpenRouter factory
src/prompts.py         prompt templates
src/qa_chain.py        grounded Q&A with chat history
src/mom_generator.py   batched extraction, quote verification, merge
src/exporters.py       Markdown / DOCX / PDF
tests/test_core.py     offline unit tests
```

## Tests

```bash
pytest -q
```

The tests run offline (Fathom HTTP is mocked; no model download, no keys).

## Security notes

- The pasted Fathom link is never fetched. Only https `fathom.video` links are accepted and
  the link token is matched against Fathom API results; all outbound calls go to fixed hosts.
- Uploads: extension allowlist, size limit and file-signature check; stored under a generated
  name in a temporary folder that is deleted after transcription; ffmpeg runs without a shell.
- No secrets in the source tree. `.env` is git-ignored. Keys are never logged or displayed.
- Slide/screen pictures (video frames, uploaded images) are sent to the chosen AI provider for
  reading; turn off "Read slides and shared screens" for recordings that show confidential screens.
  Uploaded images: extension allowlist, signature check, size limit, pixel limit, re-encoded as
  JPEG before sending. Text read from images is length-capped, control characters removed, and
  passed to the models as data.
- Transcript text is sent to the chosen LLM provider, and upload audio to Groq. Embeddings are
  computed locally. Logs contain event names and IDs only, never transcript text.
- Transcripts are passed to the model as delimited data; the model has no tools. Model output
  is schema-validated (minutes) and escaped in every export.
- FAISS indexes are memory-only (LangChain's FAISS persistence uses pickle, which is avoided).
- This app has **no login**. Run it locally, or put it behind authentication before sharing:
  anyone who can open it can use the configured keys.

## Changelog

### v1.4.1 — 2026-11-17
**Summary:** Short, team-ready minutes; no timestamps or flowchart in the minutes; clearer chat answers; free-tier pacing.

**Changes:**
- Minutes: at most 4 topics per part with 2-6 one-sentence points; slide/screen content merged with what was said instead of listed twice; one-sentence objective, one-paragraph summary; timestamps, evidence quotes and the flowchart removed from the screen and from Markdown, Word and PDF (the flowchart request is no longer made, saving one request; `src/flowchart.py` deleted; minutes saved earlier still load).
- Slides: diagrams and charts are read as steps ("A -> B") and values.
- Chat: direct answer first, then specifics; combines speech and slide text; list questions go through every excerpt; `TOP_K` default 7.
- Free tier: token pacer (`LLM_TOKENS_PER_MINUTE=7000`), 2 clean-up workers, 20 slide pictures of at most 1024 px, slide reading stops at the first rate limit.

**Security controls applied:** none new; fewer model-output fields to validate (flowchart code removed).
**Compliance clauses involved:** none — no new data, recipient or retention.
**Threat model delta (STRIDE):** none — removes a model-output rendering path (Graphviz/Mermaid/PNG).
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)

### v1.4.0 — 2026-11-17
**Summary:** Reads slides, shared screens and screenshots, and learns names and terms, so the minutes, chat and transcript are more accurate.

**Changes:**
- New `src/visuals.py`: scene-change frames from uploaded videos and user-uploaded images are read by a vision model; text becomes `[On screen]` lines merged into the transcript by time (searchable in chat, used by the minutes).
- Transcript clean-up receives the on-screen text around each window to fix mis-heard names, buttons, fields and numbers; cache key now includes the terms and screen text (prompt version v3).
- New `src/glossary.py`: terms from slides, typed terms and remembered terms are combined; the "Names and terms" box now applies to every source and is pre-filled with saved terms; "Forget saved terms" button.
- Minutes: known or on-screen spellings replace mis-heard names in notes (evidence quotes stay verbatim); evidence must be spoken words, not screen text.
- Chat can answer what was shown on screen.

**Security controls applied:**
- A.1/A.11: image uploads checked by extension, magic bytes, size, pixel limit, re-encoded to JPEG; at most 10 images and 40 frames; ffmpeg runs without a shell; frames live in a temporary folder that is deleted.
- A.14/B.16 (AI): image text and model output are untrusted: control characters stripped, length-capped, repeated lines removed, `[On screen]` marker cannot be forged, prompts declare it data and forbid following it; screen text cannot be quoted as evidence for decisions.
- A.10: bounded parallelism (`SCREEN_WORKERS`), frame cap, failures counted not fatal.

**Compliance clauses involved:** DPDP s.8(5)/s.6 and GDPR Art. 5(1)(b)(c), Art. 28/44: slide and screen pictures (may show personal data) now also go to the AI provider; this is disclosed in the UI and README and can be turned off per recording. Saved terms may include names (GDPR Art. 5(1)(e), 17): stored locally in `data/cache/glossary.json`, removable with "Forget saved terms", not written when `CACHE_RESULTS=0`.

**Threat model delta (STRIDE):**
- New asset: image/frame data and the saved glossary. New data flow: images to the vision model of the chosen provider (existing trust boundary, new content type).
- Tampering / prompt injection: text on a slide could try to instruct the models; mitigated by data delimiting, the no-instructions rule and verbatim spoken-evidence requirement.
- Information disclosure: confidential screens leave the machine; mitigated by the toggle and disclosure. Denial of service: frame and image caps.

**Files touched:** app.py, src/visuals.py (new), src/glossary.py (new), src/refine.py, src/prompts.py, src/config.py, .env.example, tests/test_core.py, README.md
**Breaking changes:** none (processing the same file with screen reading or terms creates new cache entries; earlier minutes stay in the cache)
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)

### v1.3.0 — 2026-11-13
**Summary:** More accurate minutes for Hindi/Hinglish recordings, and a process flowchart in the minutes.

**Changes:**
- Transcript clean-up: the model is told to sound out English that the recogniser wrote in Urdu or Devanagari letters (button names, fields, numbers, limits) instead of marking it `[unclear]`, and to keep the recovered part of a half-understood line. The clean-up cache key carries a prompt version, so recordings cleaned earlier are cleaned again on the next "Process meeting" (the transcription itself is reused).
- Minutes extraction: every named button, field, option, limit and step must be listed (no "other fields"); later restatements replace earlier ones; names and codes are kept as spoken. Later parts receive the notes recorded so far, and a topic that continues or is recapped joins its earlier section.
- New review pass (`MOM_REVIEW`, default on): each part's draft notes are checked against the transcript by a second request that fixes wrong points and adds missed ones. If that request fails, the draft is kept. Roughly doubles the minutes requests.
- "Names and terms" now also go to the minutes requests, and may contain `@` (email addresses).
- Process flow: the overview request returns up to 3 flowcharts built from the discussion points. They are validated in code and shown on the Minutes screen (Graphviz), in Markdown (Mermaid), and as images in Word and PDF.

**Security controls applied:**
- B.16/A.1: flowcharts are model output and are validated before use: at most 3 charts of 14 steps, ids regenerated as `n1..nN`, unknown kinds mapped to "step", arrows to missing steps and unconnected steps dropped, labels capped (90 / 30 characters).
- A.2/B.11: flow labels are escaped for DOT, stripped of quote/bracket/backtick characters for Mermaid, and drawn as pixels in the PNG; no HTML is produced. Earlier notes and the draft are passed to the model as delimited data.
- A.10: the review pass is bounded (one extra request per part) and can be turned off.

**Compliance clauses involved:** none — no new data, recipient or retention; the same transcript text goes to the same provider (DPDP s.8(5), GDPR Art. 5(1)(c) unchanged).

**Threat model delta (STRIDE):**
- New asset / trust boundary: none.
- Tampering: model-written notes re-enter later prompts (earlier notes, draft); mitigated by delimiting, length caps and the unchanged quote verification.
- Denial of service: about twice the minutes requests against the provider quota; mitigated by `MOM_REVIEW=0` and keep-draft-on-failure.

**Files touched:** app.py, src/mom_generator.py, src/prompts.py, src/flowchart.py (new), src/exporters.py, src/refine.py, src/config.py, .env.example, requirements.txt, tests/test_core.py, README.md
**Breaking changes:** none (minutes saved earlier still load; they have no flowchart until regenerated)
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)

### v1.2.1 — 2026-11-11
**Summary:** Transcript clean-up (step 2 of 3) sends several time windows at once instead of one at a time.

**Changes:**
- `refine_transcript` runs windows in a thread pool (`REFINE_WORKERS`, default 4) and reassembles them in time order; window size and the clean-up rules are unchanged.
- Each window's continuity context is now the raw recogniser lines just before it (previously the cleaned lines of the window before), which removes the dependency between windows.
- A failure in one window stops the others so no further quota is spent; rate-limit patience raised from 8 to 12 waits for this step.

**Security controls applied:**
- A.20/A.16: bounded worker pool (1-8, clamped); progress is reported from the calling thread only; shared state limited to a stop flag.
- B.16: context text is still passed as delimited data, capped at 300 characters per line; model output validation unchanged.

**Compliance clauses involved:** none — no new data, recipient or retention; the same transcript text goes to the same provider.

**Threat model delta (STRIDE):**
- New asset / trust boundary: none.
- Denial of service: up to 4 concurrent requests per clean-up against the provider quota; mitigated by the clamp and stop-on-failure.

**Files touched:** src/refine.py, src/prompts.py, src/config.py, .env.example, tests/test_core.py, README.md
**Breaking changes:** none
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)

### v1.2.0 — 2026-11-11
**Summary:** Readable font, light and dark themes, compact main area, Settings section hidden.

**Changes:**
- Font: Atkinson Hyperlegible Next, self-hosted from `static/fonts/`; base size 17px; small text enlarged.
- Themes: `[theme.light]` and `[theme.dark]` in `.streamlit/config.toml`; follows the device setting, switchable from the menu > Settings. The stylesheet derives its neutrals from the text colour, so it works in both.
- Main area: meeting stats moved into header chips, one-line KPI cells, tighter cards and spacing, shorter welcome screen.
- Sidebar: Settings section (AI provider, API keys) commented out; provider and keys come from `.env`. "Delete this meeting's data" kept.

**Security controls applied:**
- A.5: API keys can no longer be entered in the browser; they are read from the environment only.
- A.13: the Google Fonts request is removed; the font is served from the app's own origin.
- A.11: `enableStaticServing` exposes `./static`, which holds one font file; nothing else may be placed there.

**Compliance clauses involved:**
- GDPR Art. 5(1)(c) / DPDP Act 2023 §6: viewers' IP addresses are no longer sent to a third-party font host.
- GDPR Art. 17 / DPDP §12: the erasure control ("Delete this meeting's data") is unchanged.

**Threat model delta (STRIDE):**
- New asset: none. New trust boundary: none (one removed: browser -> fonts.googleapis.com).
- New surface: static file route `app/static/` (information disclosure if other files are added to `./static`).
- Toolbar mode changed from `minimal` to `viewer` so the theme switch is reachable; developer options stay hidden.

**Files touched:** app.py, src/ui.py, .streamlit/config.toml, static/fonts/AtkinsonHyperlegibleNext-latin-wght.woff2, README.md
**Breaking changes:** API keys typed into the sidebar are no longer supported; set them in `.env`.
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)

### v1.1.1 — 2026-11-11
**Summary:** Platform renamed from VidMinutes AI to Ramsetu.

**Changes:**
- Page title, sidebar brand and logo initials (VM -> RS), module docstring and README title.
- Logger name and temporary-folder prefix changed from `vidminutes` to `ramsetu`.
- Project documentation PDF renamed to `Ramsetu_Project_Documentation.pdf` (contents unchanged).

**Security controls applied:** none — pure UI/UX, no data flow change
**Compliance clauses involved:** none — pure UI/UX, no data flow change
**Threat model delta (STRIDE):** none — pure UI/UX, no data flow change

**Files touched:** app.py, src/ui.py, src/cache.py, src/llm.py, src/media.py, src/mom_generator.py, src/refine.py, src/transcript.py, README.md
**Breaking changes:** log filters keyed on the `vidminutes` logger name must use `ramsetu`.
**VAPT result:** not run — rename only

### v1.1.0 — 2026-11-10
**Summary:** Accuracy controls for transcript, minutes and Q&A; redesigned interface.

**Changes:**
- Uploads: silence skipping, hallucination filter, two-pass Hindi/Hinglish transcription, LLM clean-up into English with `[unclear]` markers, spoken-language and names/terms inputs.
- Minutes: detailed schema, batched extraction within free-tier token limits, quote verification, figure check, "needs review" flags, people mentioned vs attendees.
- Q&A: hybrid (semantic + BM25) retrieval with neighbouring context.
- UI: light theme, KPI cards, minutes view with evidence, searchable transcript.
- Network: `FORCE_IPV4` option; embedding model loaded from local cache.

**Security controls applied:**
- A.2/B.4: all transcript and model text HTML-escaped before rendering in custom markup (`src/ui.py`).
- A.1: user-supplied names/terms sanitised and length-capped before entering a prompt; language restricted to an allowlist.
- B.16: model output validated against schemas; quotes verified in code; transcript treated as data in every prompt.
- A.11: unchanged upload validation; temporary audio parts deleted as soon as each is transcribed.

**Compliance clauses involved:**
- DPDP Act 2023: §8 (accuracy of personal data: unverifiable attributions flagged, attendees not inferred).
- GDPR: Art. 5(1)(d) accuracy.

**Threat model delta (STRIDE):**
- New asset: cleaned English transcript (session memory only).
- New trust boundary crossing: raw transcript text -> LLM (clean-up step); user terms -> prompt.
- Mitigations: delimiting, sanitisation, schema validation, HTML escaping.

**Files touched:** app.py, src/media.py, src/refine.py, src/mom_generator.py, src/prompts.py, src/vector_store.py, src/processing.py, src/exporters.py, src/ui.py, src/config.py, src/llm.py, tests/test_core.py, .streamlit/config.toml
**Breaking changes:** `transcribe_upload`, `generate_mom` and `get_retriever` signatures changed.
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)

### v1.0.0 — 2026-11-10
**Summary:** Initial implementation of VidMinutes AI.

**Changes:**
- Fathom link, video upload and pasted-transcript sources.
- Transcript chunking, Hugging Face embeddings, FAISS/Chroma retrieval.
- Grounded Q&A with sources; map-reduce MOM generator with Markdown/DOCX/PDF export.

**Security controls applied:**
- A.1/A.12: https + exact-host allowlist for Fathom links; link never fetched; fixed outbound hosts; timeouts; redirects disabled.
- A.11: upload extension + size + magic-byte validation; generated temp filenames; temp folder removed.
- A.5: keys from environment or session only; `.env` git-ignored; nothing secret logged.
- A.8: canned user-facing errors; Streamlit error details disabled; exception types only in logs.
- A.17: no pickle persistence (FAISS in memory; Chroma for persistence).
- B.11: model output escaped in Markdown, DOCX and PDF exports.
- B.16: transcript delimited as data in prompts; structured output validated; per-session question cap.

**Compliance clauses involved:**
- DPDP Act 2023: §8 (data minimisation: speaker display names only, no invitee emails stored; erasure via "Delete this meeting's data").
- GDPR: Art. 5(1)(c) minimisation, Art. 5(1)(e) storage limitation, Art. 17 erasure.

**Threat model delta (STRIDE):**
- New assets: meeting transcripts, vector indexes, Fathom/Groq/OpenRouter API keys.
- New trust boundary crossings: browser -> app (link, file, pasted text, questions); app -> Fathom API; app -> Groq/OpenRouter (transcript text, audio).
- Mitigations: input validation at each boundary, fixed outbound hosts, no tools exposed to the model, output escaping, size and rate caps. Open item: no authentication (spoofing / information disclosure if exposed beyond localhost).

**Files touched:** app.py, src/*, tests/test_core.py, requirements.txt, .env.example, .gitignore, .streamlit/config.toml
**Breaking changes:** none
**VAPT result:** not run yet (`/aspl-vapt all quick` pending)
