"""Presentation helpers: stylesheet and small HTML builders.

Every dynamic value is passed through html.escape before it is placed in markup; transcript
and model text are untrusted.
"""
import re
from html import escape

from .processing import fmt_ts

CSS = """
<style>
/* Atkinson Hyperlegible Next, served from ./static (no third-party font request) */
@font-face{font-family:'Atkinson Hyperlegible Next';font-style:normal;font-weight:200 800;font-display:swap;
  src:url('./app/static/fonts/AtkinsonHyperlegibleNext-latin-wght.woff2') format('woff2');}
/* Neutrals are derived from the inherited text colour, so every rule below works in both the
   light and the dark theme (.streamlit/config.toml) without knowing which one is active. */
:root{
  --vm-line:color-mix(in srgb,currentColor 14%,transparent);
  --vm-muted:color-mix(in srgb,currentColor 70%,transparent);
  --vm-card:color-mix(in srgb,currentColor 4%,transparent);
  --vm-soft:color-mix(in srgb,currentColor 8%,transparent);
  --vm-brand:#4F46E5; --vm-brand-ink:color-mix(in srgb,#6366F1 72%,currentColor);
  --vm-brand-soft:rgba(99,102,241,.14);
  --vm-ok:color-mix(in srgb,#10B981 62%,currentColor); --vm-ok-soft:rgba(16,185,129,.15);
  --vm-warn:color-mix(in srgb,#F59E0B 58%,currentColor); --vm-warn-soft:rgba(245,158,11,.16);
  --vm-radius:12px;
}
html, body, .stApp, .stApp button, .stApp input, .stApp textarea{
  font-family:'Atkinson Hyperlegible Next',system-ui,-apple-system,'Segoe UI',sans-serif;}
footer, [data-testid="stDecoration"]{visibility:hidden;height:0;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1rem;padding-bottom:2rem;max-width:1100px;}
[data-testid="stVerticalBlock"]{gap:.7rem;}

/* sidebar */
[data-testid="stSidebar"]{border-right:1px solid var(--vm-line);}
[data-testid="stSidebar"] .block-container{padding-top:1rem;}
.vm-brand{display:flex;align-items:center;gap:.65rem;margin:.1rem 0 .8rem;}
.vm-logo{width:36px;height:36px;border-radius:10px;display:grid;place-items:center;color:#fff;
  font-weight:700;font-size:15px;background:linear-gradient(135deg,#4F46E5 0%,#7C3AED 100%);
  box-shadow:0 4px 12px rgba(79,70,229,.28);}
.vm-brand b{font-size:1.05rem;display:block;line-height:1.15;}
.vm-brand span{font-size:.8rem;color:var(--vm-muted);}
.vm-label{font-size:.78rem;font-weight:600;letter-spacing:.07em;text-transform:uppercase;
  color:var(--vm-muted);margin:.6rem 0 .3rem;}

/* buttons, inputs */
.stButton>button, .stDownloadButton>button{border-radius:10px;font-weight:600;
  transition:transform .08s ease, box-shadow .15s ease;}
.stButton>button:hover, .stDownloadButton>button:hover{box-shadow:0 2px 10px rgba(15,23,42,.12);}
.stButton>button:active{transform:translateY(1px);}
.stButton>button[kind="primary"]{background:var(--vm-brand);border-color:var(--vm-brand);color:#fff;
  box-shadow:0 4px 14px rgba(79,70,229,.28);}
.stButton>button[kind="primary"]:hover{background:#4338CA;border-color:#4338CA;color:#fff;}
.stTextInput input, .stTextArea textarea, [data-baseweb="select"]>div{border-radius:10px !important;}
[data-testid="stFileUploaderDropzone"]{border-radius:12px;border:1.5px dashed rgba(99,102,241,.5);
  background:var(--vm-brand-soft);}
[data-testid="stExpander"] details{border-radius:12px;border:1px solid var(--vm-line);background:var(--vm-card);}

/* page header */
.vm-head{margin-bottom:.2rem;}
.vm-head h1{font-size:1.4rem;line-height:1.25;margin:0 0 .45rem;padding:0;font-weight:700;letter-spacing:-.01em;
  overflow-wrap:anywhere;}
.vm-chips{display:flex;gap:.4rem;flex-wrap:wrap;}
.vm-chip{font-size:.8rem;font-weight:600;padding:.18rem .6rem;border-radius:999px;background:var(--vm-soft);
  white-space:nowrap;}
.vm-chip.brand{background:var(--vm-brand-soft);color:var(--vm-brand-ink);}
.vm-chip.ok{background:var(--vm-ok-soft);color:var(--vm-ok);}
.vm-chip.warn{background:var(--vm-warn-soft);color:var(--vm-warn);}

/* cards and KPIs */
.vm-card{background:var(--vm-card);border:1px solid var(--vm-line);border-radius:var(--vm-radius);
  padding:.85rem 1rem;margin-bottom:.6rem;}
.vm-card h3{font-size:1.02rem;margin:0 0 .4rem;padding:0;font-weight:650;}
.vm-card p{margin:0 0 .5rem;line-height:1.6;font-size:1rem;}
.vm-card p:last-child{margin-bottom:0;}
.vm-card ul{margin:.1rem 0 0;padding-left:1.1rem;font-size:1rem;line-height:1.55;}
.vm-card li{margin-bottom:.25rem;}
.vm-sub{color:var(--vm-muted);font-size:.9rem;}
.vm-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.6rem;margin:0 0 .6rem;}
.vm-kpi{display:flex;align-items:baseline;gap:.5rem;flex-wrap:wrap;background:var(--vm-card);
  border:1px solid var(--vm-line);border-radius:var(--vm-radius);padding:.5rem .85rem;}
.vm-kpi .v{font-size:1.3rem;font-weight:700;line-height:1.2;font-variant-numeric:tabular-nums;}
.vm-kpi .k{font-size:.9rem;font-weight:600;}
.vm-kpi .s{font-size:.8rem;color:var(--vm-muted);flex-basis:100%;margin-top:-.15rem;}
.vm-section{font-size:1.08rem;font-weight:700;margin:.9rem 0 .4rem;padding-bottom:.3rem;
  border-bottom:1px solid var(--vm-line);}

/* decisions */
.vm-item{border:1px solid var(--vm-line);border-left:4px solid var(--vm-brand);border-radius:10px;
  background:var(--vm-card);padding:.6rem .9rem;margin-bottom:.5rem;}
.vm-item.review{border-left-color:#F59E0B;}
.vm-item .t{font-weight:600;font-size:1rem;line-height:1.45;}
.vm-item .m{font-size:.88rem;color:var(--vm-muted);margin-top:.25rem;line-height:1.5;}
.vm-item q{display:block;margin-top:.4rem;padding:.4rem .7rem;background:var(--vm-soft);border-radius:8px;
  font-size:.9rem;font-style:italic;quotes:"\\201C" "\\201D";}

/* hero / empty state */
.vm-hero{background:linear-gradient(135deg,rgba(99,102,241,.18) 0%,rgba(124,58,237,.09) 55%,transparent 100%);
  border:1px solid rgba(99,102,241,.28);border-radius:16px;padding:1.5rem 1.6rem 1.4rem;margin-bottom:.8rem;}
.vm-hero h1{font-size:1.7rem;line-height:1.2;margin:.5rem 0 .5rem;padding:0;font-weight:750;letter-spacing:-.02em;}
.vm-hero p{font-size:1.02rem;color:var(--vm-muted);max-width:640px;margin:0;line-height:1.55;}
.vm-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.6rem;}
.vm-step{display:flex;gap:.7rem;align-items:flex-start;font-size:1rem;line-height:1.5;margin-bottom:0;}
.vm-step b{flex:none;width:26px;height:26px;border-radius:50%;background:var(--vm-brand);color:#fff;font-size:.85rem;
  display:grid;place-items:center;}

/* transcript */
.vm-tx{font-size:1rem;line-height:1.6;}
.vm-line{display:grid;grid-template-columns:74px 1fr;gap:.75rem;padding:.4rem .3rem;
  border-bottom:1px solid color-mix(in srgb,currentColor 8%,transparent);}
.vm-line:hover{background:var(--vm-card);}
.vm-ts{font-size:.8rem;font-weight:600;color:var(--vm-brand-ink);background:var(--vm-brand-soft);border-radius:6px;
  padding:.12rem .4rem;height:fit-content;text-align:center;font-variant-numeric:tabular-nums;margin-top:.12rem;}
.vm-line .who{font-weight:650;}
.vm-line.low .txt{color:var(--vm-muted);}
.vm-line mark{background:rgba(250,204,21,.45);color:inherit;border-radius:3px;padding:0 .1rem;}
.vm-tag{font-size:.78rem;font-weight:600;color:var(--vm-warn);background:var(--vm-warn-soft);border-radius:999px;
  padding:.05rem .45rem;margin-left:.4rem;white-space:nowrap;}

/* chat, in the style of a chat assistant: user bubbles on the right, plain answers on the left */
[data-testid="stChatMessage"]{background:transparent;border:none;padding:.3rem 0;gap:.8rem;margin-bottom:.2rem;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){flex-direction:row;justify-content:flex-end;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{
  background:var(--vm-soft);border-radius:20px 20px 6px 20px;padding:.6rem 1rem;width:fit-content;max-width:78%;
  flex:0 1 auto;margin:0 0 0 auto;}
[data-testid="stChatMessageAvatarUser"]{display:none;}
[data-testid="stChatMessageAvatarAssistant"]{background:linear-gradient(135deg,#4F46E5,#7C3AED);color:#fff;
  border-radius:10px;}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p{font-size:1.02rem;line-height:1.65;}
[data-testid="stChatMessage"] [data-testid="stExpander"] details{background:transparent;}
[data-testid="stBottomBlockContainer"]{max-width:880px;padding-bottom:1.2rem;}
[data-testid="stChatInput"]{border-radius:26px;box-shadow:0 6px 24px rgba(15,23,42,.14);border:1px solid var(--vm-line);}
[data-testid="stChatInput"]>div{border-radius:26px;}
[data-testid="stChatInput"] textarea{font-size:1.02rem;}
.vm-chat-empty{text-align:center;padding:5vh 0 1rem;}
.vm-chat-empty .logo{width:48px;height:48px;border-radius:14px;margin:0 auto .8rem;display:grid;place-items:center;
  color:#fff;font-weight:700;background:linear-gradient(135deg,#4F46E5,#7C3AED);box-shadow:0 8px 22px rgba(79,70,229,.3);}
.vm-chat-empty h2{font-size:1.5rem;font-weight:700;margin:0 0 .4rem;padding:0;letter-spacing:-.01em;}
.vm-chat-empty p{color:var(--vm-muted);margin:0;font-size:1rem;}
@media (max-width:640px){.vm-hero{padding:1.1rem;}.vm-hero h1{font-size:1.4rem;}.vm-line{grid-template-columns:64px 1fr;}}
</style>
"""

BRAND = ('<div class="vm-brand"><div class="vm-logo">RS</div><div><b>Ramsetu</b>'
         '<span>Meeting intelligence</span></div></div>')


def label(text: str) -> str:
    return f'<div class="vm-label">{escape(text)}</div>'


def section(text: str) -> str:
    return f'<div class="vm-section">{escape(text)}</div>'


def chips(items: list[tuple[str, str]]) -> str:
    """items: (text, style) where style is "", "brand", "ok" or "warn"."""
    return '<div class="vm-chips">' + "".join(
        f'<span class="vm-chip {escape(style)}">{escape(text)}</span>' for text, style in items) + "</div>"


def page_head(title: str, chip_items: list[tuple[str, str]]) -> str:
    return f'<div class="vm-head"><div><h1>{escape(title)}</h1>{chips(chip_items)}</div></div>'


def kpis(items: list[tuple[str, str, str]]) -> str:
    """items: (label, value, sub-text)."""
    cells = "".join(
        f'<div class="vm-kpi"><div class="v">{escape(str(v))}</div><div class="k">{escape(k)}</div>'
        f'<div class="s">{escape(s)}</div></div>' for k, v, s in items)
    return f'<div class="vm-kpis">{cells}</div>'


def card(title: str, paragraphs: list[str] | None = None, bullets: list[str] | None = None,
         empty: str = "None recorded") -> str:
    body = "".join(f"<p>{escape(p)}</p>" for p in paragraphs or [])
    if bullets is not None:
        body += ("<ul>" + "".join(f"<li>{escape(b)}</li>" for b in bullets) + "</ul>") if bullets \
            else f'<p class="vm-sub">{escape(empty)}</p>'
    return f'<div class="vm-card"><h3>{escape(title)}</h3>{body}</div>'


def item(text: str, meta: list[str], quote: str = "", review: bool = False) -> str:
    tag = '<span class="vm-tag">Needs review</span>' if review else ""
    meta_html = f'<div class="m">{escape("  ·  ".join(m for m in meta if m))}</div>' if any(meta) else ""
    quote_html = f"<q>{escape(quote)}</q>" if quote and not review else ""
    return (f'<div class="vm-item{" review" if review else ""}"><div class="t">{escape(text)}{tag}</div>'
            f"{meta_html}{quote_html}</div>")


def hero() -> str:
    steps = "".join(
        f'<div class="vm-card vm-step"><b>{n}</b><div>{escape(text)}</div></div>' for n, text in (
            # TEMP-DISABLED (paste transcript): original step 1 below.
            # (1, "Choose a source in the sidebar: a Fathom link, a video or audio file, or pasted text."),
            (1, "Choose a source in the sidebar: a Fathom link, or a video or audio file."),
            (2, "Press Process meeting. Long uploads take several minutes on free API tiers."),
            (3, "Read the minutes, ask questions, and download the results.")))
    return (
        '<div class="vm-hero"><span class="vm-chip brand">Meeting intelligence</span>'
        "<h1>Turn any meeting recording into minutes you can trust</h1>"
        # TEMP-DISABLED (transcript view): original line was
        # "<p>Get a searchable transcript, detailed Minutes of Meeting and answers grounded in "
        "<p>Get detailed Minutes of Meeting and answers grounded in "
        "what was actually said.</p></div>"
        f'<div class="vm-grid">{steps}</div>')


def chat_empty() -> str:
    return ('<div class="vm-chat-empty"><div class="logo">RS</div><h2>What do you want to know?</h2>'
            "<p>Answers come only from this meeting's transcript, with timestamps. "
            "If something was not said, or could not be heard, you will be told.</p></div>")


def transcript_html(segments, query: str = "", limit: int = 2000) -> tuple[str, int]:
    """Rows of the transcript, optionally filtered and highlighted. Returns (html, matches)."""
    query = " ".join((query or "").split())[:80]
    has_times = any(seg.start > 0 for seg in segments)
    pattern = re.compile(re.escape(escape(query)), re.IGNORECASE) if query else None
    rows, matches = [], 0
    for seg in segments:
        if query and query.lower() not in f"{seg.speaker} {seg.text}".lower():
            continue
        matches += 1
        if len(rows) >= limit:
            continue
        text = escape(seg.text)
        if pattern:
            text = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", text)
        who = f'<span class="who">{escape(seg.speaker)}: </span>' if seg.speaker else ""
        low = seg.quality == "low"
        tag = '<span class="vm-tag">unclear audio</span>' if low else ""
        stamp = fmt_ts(seg.start) if has_times else "--:--"
        rows.append(f'<div class="vm-line{" low" if low else ""}"><span class="vm-ts">{stamp}</span>'
                    f'<div class="txt">{who}{text}{tag}</div></div>')
    return f'<div class="vm-tx">{"".join(rows)}</div>', matches
