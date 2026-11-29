"""Streamlit UI for the Multi-Modal Content Generator."""
from __future__ import annotations

import html
import os
import queue
import threading
import time

import streamlit as st

# Streamlit Cloud: copy secrets into env vars before settings are read
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:
    pass

from studio import ALL_PLATFORMS, Brief, run, save, to_markdown, to_zip  # noqa: E402
from studio.config import settings  # noqa: E402
from studio.groq_client import DailyQuotaError, GroqError  # noqa: E402
from studio.images import FORMATS  # noqa: E402
from studio.pipeline import slug  # noqa: E402
from studio.rules import LINKEDIN_FOLD, X_LIMIT, hook  # noqa: E402

st.set_page_config(page_title="Multi-Modal Content Generator", page_icon="🎨", layout="wide")

EXAMPLES = {
    "☕ Café launch": dict(
        brand="Chai & Code",
        text=("Chai & Code is a new co-working café opening in Indiranagar, Bengaluru on 15 December. "
              "Fast fibre Wi-Fi, quiet zones, phone booths and bottomless masala chai. Day pass ₹499, "
              "monthly membership ₹6,999. Open 8 am to 10 pm, seven days a week."),
        audience="Freelancers, remote workers and student developers in Bengaluru", tone="Warm and playful",
        cta="Book your first day pass"),
    "🥤 Product launch": dict(
        brand="EcoSip",
        text=("EcoSip is a 750 ml double-walled stainless steel bottle that keeps drinks cold for 24 hours and hot "
              "for 12. Leak-proof lid, fits car cup holders, comes in sage, sand and charcoal. Launch price ₹899."),
        audience="Office commuters and gym-goers who want to quit plastic bottles", tone="Clean, upbeat and confident",
        cta="Order yours today"),
    "🎤 Webinar": dict(
        brand="AI for Small Business",
        text=("A free 60-minute online webinar on 12 December at 6 pm IST: how small businesses can use free AI "
              "tools for marketing, customer support and bookkeeping. Live demos and Q&A. Hosted by Arpit Kumar."),
        audience="Small business owners and shopkeepers with no technical background", tone="Helpful and reassuring",
        cta="Register free"),
}
TONES = ["Friendly and confident", "Warm and playful", "Clean, upbeat and confident", "Helpful and reassuring",
         "Professional and authoritative", "Bold and witty"]
VOICES = ["troy", "autumn", "diana", "hannah", "austin", "daniel"]
PLATFORM_LABELS = {"blog": "Blog post", "linkedin": "LinkedIn", "x": "X thread", "instagram": "Instagram",
                   "voiceover": "Voiceover"}
STEP_ICONS = {"Transcribing": "🎙️", "Reading": "🔍", "Writing": "✍️", "Image": "🖼️", "Recording": "🔊"}

st.markdown("""
<style>
.card{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:16px 18px;margin-bottom:12px;background:rgba(127,127,127,.04)}
.card .who{font-weight:600;margin-bottom:6px}.card .meta{font-size:.8rem;opacity:.65;margin-top:8px}
.card .body{white-space:pre-wrap;line-height:1.5}.fold{border-top:1px dashed #e0a800;margin:6px 0;font-size:.72rem;color:#c58b00}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.75rem;font-weight:600;margin-right:6px}
.ok{background:#dcfce7;color:#166534}.warn{background:#fef3c7;color:#92400e}.bad{background:#fee2e2;color:#991b1b}
.tags{color:#2563eb}
</style>""", unsafe_allow_html=True)


def esc(s: str) -> str:
    return html.escape(s or "")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Campaign settings")
    tone = st.selectbox("Tone", TONES, key="tone")
    audience = st.text_input("Target audience", key="audience", placeholder="e.g. College students in Pune")
    cta = st.text_input("Call to action", key="cta", placeholder="e.g. Book a free demo")
    platforms = st.multiselect("Copy to write", ALL_PLATFORMS, default=ALL_PLATFORMS,
                               format_func=PLATFORM_LABELS.get)
    kinds = st.multiselect("Images", list(FORMATS), default=list(FORMATS), format_func=lambda k: FORMATS[k][2])
    voice = st.selectbox("Voice", VOICES, help="Groq Orpheus TTS voices")
    image_qa = st.toggle("Vision QA on images", value=True,
                         help="A vision model scores each image, writes alt text, and regenerates it once if it's off.")
    st.divider()
    st.caption(f"Text: `{settings.text_model}`  \nVision: `{settings.vision_model}`  \nSpeech: `{settings.stt_model}` / "
               f"`{settings.tts_model}`  \nImages: Pollinations `{settings.image_model}`")
    if not settings.pollinations_token:
        st.caption("Images use Pollinations' free anonymous tier (about one every 15 s).")

# ------------------------------------------------------------------ inputs
st.title("🎨 Multi-Modal Content Generator")
st.caption("One brief in → blog, LinkedIn, X, Instagram, on-brand images and a voiceover out. "
           "Code checks every platform limit and every number against your inputs.")

def _load_example(ex: dict) -> None:
    for k, v in ex.items():
        st.session_state[k] = v


cols = st.columns(len(EXAMPLES))
for col, (label, ex) in zip(cols, EXAMPLES.items()):
    col.button(label, width="stretch", on_click=_load_example, args=(ex,))

c1, c2 = st.columns([3, 2])
with c1:
    brand = st.text_input("Brand / product name", key="brand")
    text = st.text_area("📝 Brief", key="text", height=150,
                        placeholder="What are you promoting? Include the real facts: prices, dates, features…")
with c2:
    photo = st.file_uploader("📷 Reference photo (optional)", type=["png", "jpg", "jpeg", "webp"])
    if photo:
        st.image(photo, width=180)
    audio_up = st.file_uploader("🎧 Voice note (optional)", type=["wav", "mp3", "m4a", "ogg", "webm"])
    mic = st.audio_input("…or record one")

if not settings.groq_api_key:
    st.error("Add `GROQ_API_KEY` to `.env` (local) or the app's Secrets (Streamlit Cloud).")
    st.stop()


@st.cache_resource
def _run_lock():
    """One campaign at a time per server: the free API quotas and the image rate limit are shared."""
    return threading.Lock()


def _classify(exc: Exception) -> str:
    if isinstance(exc, DailyQuotaError):
        return f"Groq's free **daily** limit was reached. It resets within 24 h.\n\n{exc}"
    if isinstance(exc, (GroqError, ValueError)):
        return str(exc)
    return f"Something went wrong: {type(exc).__name__}: {exc}"


go = st.button("🚀 Generate campaign", type="primary",
               disabled=not (text.strip() or photo or audio_up or mic) or not platforms)

if go:
    lock = _run_lock()
    if not lock.acquire(blocking=False):
        st.warning("Another campaign is being generated on this server. Please try again in a minute.")
        st.stop()
    audio = audio_up or mic
    brief = Brief(text=text, brand=brand, tone=tone, audience=audience or "General audience", cta=cta,
                  platforms=platforms, image_kinds=kinds, photo=photo.getvalue() if photo else None,
                  audio=audio.getvalue() if audio else None,
                  audio_name=getattr(audio, "name", None) or "recording.wav", voice=voice, image_qa=image_qa)
    events: queue.Queue = queue.Queue()
    box: dict = {}

    def worker():
        try:
            box["result"] = run(brief, on_event=lambda k, d: events.put((k, d)))
        except Exception as exc:  # shown below
            box["error"] = exc
        finally:
            lock.release()

    t_start = time.monotonic()
    th = threading.Thread(target=worker, daemon=True)
    th.start()
    with st.status("Generating your campaign…", expanded=True) as status:
        while th.is_alive() or not events.empty():
            try:
                kind, d = events.get(timeout=0.5)
            except queue.Empty:
                status.update(label=f"Generating your campaign… {time.monotonic() - t_start:.0f} s")
                continue
            if kind == "step" and d["status"] == "start":
                icon = next((v for k, v in STEP_ICONS.items() if d["name"].startswith(k)), "▶️")
                status.write(f"{icon} **{d['name']}**…")
            elif kind == "step" and d["status"] == "done":
                extra = ""
                if "issues_found" in d:
                    extra = (f" · checks: {d['issues_found']} issue(s) found, {d['issues_found'] - d['issues_left']} fixed"
                             if d["issues_found"] else " · checks: all passed first time")
                if d.get("score") is not None:
                    extra = f" · vision QA {d['score']}/10" + (f" after {d['tries']} tries" if d.get("tries", 1) > 1 else "")
                status.write(f"✅ {d['name']} ({d['seconds']} s){extra}")
            elif kind == "check" and d["issues"]:
                lines = "; ".join(i["message"] for i in d["issues"][:3])
                label = "🛡️ Checker found" if d["stage"] == "draft" else "🛡️ Still flagged after revision"
                status.write(f"{label}: {lines}" + (" …" if len(d["issues"]) > 3 else ""))
            elif kind == "image" and d["status"] == "reviewed" and d.get("score") is not None:
                if d.get("garbled_text") or (d["score"] or 0) < settings.qa_min_score:
                    why = "has text/marks" if d.get("garbled_text") else (", ".join(d.get("issues") or []) or "low score")
                    status.write(f"🔁 Vision QA gave {d['score']}/10 ({why}), regenerating…")
            elif kind == "image" and d["status"] == "failed":
                status.write(f"⚠️ Image attempt failed: {d.get('error', '')}")
            elif kind == "wait":
                status.write(f"⏳ Waiting {d['seconds']} s for {d['model']}'s free-tier rate limit…")
            elif kind == "voice":
                status.update(label=f"Recording voiceover… part {d['part']} of {d['of']}")
        if "error" in box:
            status.update(label="Failed", state="error")
        else:
            status.update(label=f"Done ✅ in {time.monotonic() - t_start:.0f} s", state="complete", expanded=False)
    if "error" in box:
        st.error(_classify(box["error"]))
        st.stop()
    res = box["result"]
    try:
        res.saved_to = save(res)
    except Exception:
        res.saved_to = None
    st.session_state["result"] = res

# ------------------------------------------------------------------ results
res = st.session_state.get("result")
if not res:
    st.stop()

c = res.copy
st.divider()
st.subheader(f"📦 {res.name}")
st.markdown(f"**Key message:** {c.get('key_message', '')}")
fixed = len(res.first_issues) - len(res.issues)
qa_scores = [g.qa.get("score") for g in res.images if g.qa.get("score")]
m = st.columns(5)
m[0].metric("Assets", sum(1 for p in res.brief.platforms if p in PLATFORM_LABELS) + sum(1 for g in res.images if g.image))
m[1].metric("Checks fixed", f"{fixed}/{len(res.first_issues)}" if res.first_issues else "0 needed")
m[2].metric("Image QA (avg)", f"{sum(qa_scores) / len(qa_scores):.1f}/10" if qa_scores else "–")
m[3].metric("Voiceover", f"{res.voiceover_seconds:.0f} s" if res.voiceover else "–")
m[4].metric("Tokens", f"{res.usage.get('total_tokens', 0):,}")
for w in res.warnings:
    st.warning(w)
if res.issues:
    st.warning("Still flagged (review before posting):\n\n" + "\n".join(f"- **{i.asset}**: {i.message}" for i in res.issues))

img = {g.kind: g for g in res.images if g.image}
tabs = st.tabs(["📣 Social", "📝 Blog", "🖼️ Visuals", "🔊 Voiceover", "🛡️ Checks", "⬇️ Export"])

with tabs[0]:
    left, right = st.columns(2)
    with left:
        if "linkedin" in c:
            li = c["linkedin"]
            h = hook(li)
            rest = li[len(h):] if li.startswith(h) else li
            st.markdown(f"""<div class="card"><div class="who">in · {esc(res.brief.brand or 'Your brand')}</div>
<div class="body"><b>{esc(h)}</b><div class="fold">— “…see more” cut-off (~{LINKEDIN_FOLD} chars) —</div>{esc(rest)}</div>
<div class="meta">{len(li)} / 3,000 characters · hook {len(h)} chars</div></div>""", unsafe_allow_html=True)
            if "hero" in img:
                st.image(img["hero"].image, caption="Suggested image: hero 16:9")
        if "x_thread" in c:
            for i, t in enumerate(c["x_thread"], 1):
                cls = "ok" if len(t) <= X_LIMIT else "bad"
                st.markdown(f"""<div class="card"><div class="who">𝕏 · post {i}/{len(c['x_thread'])}</div>
<div class="body">{esc(t)}</div><div class="meta"><span class="badge {cls}">{len(t)}/{X_LIMIT}</span></div></div>""",
                            unsafe_allow_html=True)
    with right:
        if "instagram" in c:
            ig = c["instagram"]
            if "square" in img:
                st.image(img["square"].image)
            st.markdown(f"""<div class="card"><div class="who">📸 {esc(slug(res.brief.brand or 'yourbrand'))}</div>
<div class="body">{esc(ig.get('caption', ''))}</div><div class="body tags">{esc(' '.join(ig.get('hashtags', [])))}</div>
<div class="meta">{len(ig.get('hashtags', []))} hashtags · {len(ig.get('caption', ''))} characters</div></div>""",
                        unsafe_allow_html=True)
        if "story" in img:
            st.image(img["story"].image, width=260, caption="Story / Reel 9:16")

with tabs[1]:
    if "blog" in c:
        if "hero" in img:
            st.image(img["hero"].image, width="stretch")
        st.markdown(f"# {c['blog'].get('title', '')}")
        st.markdown(c["blog"].get("body_markdown", ""))
    else:
        st.info("Blog post not requested.")

with tabs[2]:
    if not res.images:
        st.info("No images requested.")
    cols = st.columns(max(1, len(res.images)))
    for col, g in zip(cols, res.images):
        with col:
            st.markdown(f"**{g.label}**")
            if g.image:
                st.image(g.image, width="stretch")
                s = g.qa.get("score")
                if s is not None:
                    cls = "ok" if g.passed else ("warn" if s >= 5 else "bad")
                    st.markdown(f'<span class="badge {cls}">Vision QA {s}/10</span>'
                                + (f'<span class="badge warn">{len(g.attempts)} tries</span>' if len(g.attempts) > 1 else ""),
                                unsafe_allow_html=True)
                if g.qa.get("alt_text"):
                    st.caption(f"Alt text: {g.qa['alt_text']}")
                if g.qa.get("issues"):
                    st.caption("Reviewer notes: " + "; ".join(g.qa["issues"]))
                with st.expander("Prompt and attempts"):
                    st.code(g.prompt, language=None)
                    for a in g.attempts:
                        st.caption(f"seed {a['seed']} → {a['score']}/10 {('· ' + '; '.join(a['issues'])) if a['issues'] else ''}")
                st.download_button("Download", g.image, file_name=f"{g.kind}.jpg", mime="image/jpeg", key=f"dl_{g.kind}")
            else:
                st.error(g.error or "No image")

with tabs[3]:
    if res.voiceover:
        st.audio(res.voiceover, format="audio/wav")
        st.caption(f"{res.voiceover_seconds:.1f} s · voice: {res.brief.voice}")
    elif "voiceover" in res.brief.platforms:
        st.info("No audio was recorded (see the warning above). The script is below.")
    if c.get("voiceover_script"):
        st.markdown(f"> {c['voiceover_script']}")

with tabs[4]:
    st.markdown("**What the generator understood from your inputs**")
    if res.transcript:
        st.markdown(f"🎙️ *Voice note:* “{res.transcript}”")
    if res.image_facts:
        st.json(res.image_facts, expanded=False)
    st.markdown("**Checks run by code**")
    if res.first_issues:
        for i in res.first_issues:
            still = any(j.rule == i.rule and j.asset == i.asset for j in res.issues)
            st.markdown(f"{'⚠️ still flagged' if still else '✅ fixed'} · **{i.asset}** · {i.message}")
    else:
        st.markdown("✅ The first draft passed every platform limit and the invented-number check.")
    for f in res.fixes:
        st.markdown(f"🔧 {f}")

with tabs[5]:
    name = slug(res.name)
    st.download_button("⬇️ Download everything (.zip)", to_zip(res), file_name=f"{name}.zip", mime="application/zip",
                       type="primary")
    st.download_button("Download campaign.md", to_markdown(res), file_name=f"{name}.md", mime="text/markdown")
    if getattr(res, "saved_to", None):
        st.caption(f"Also saved to `{res.saved_to}`")
    st.caption(f"Tokens: {res.usage.get('total_tokens', 0):,} · speech-to-text: {res.usage.get('audio_seconds', 0)} s · "
               f"text-to-speech: {res.usage.get('tts_chars', 0)} characters · "
               + " · ".join(f"{k}: {v} s" for k, v in res.timings.items()))
