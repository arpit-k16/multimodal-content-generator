"""Run the whole campaign: understand inputs -> write copy -> check it -> images + QA -> voiceover -> export."""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime

from .config import settings
from .copywriter import write_campaign
from .groq_client import DailyQuotaError, GroqClient, TermsRequiredError
from .images import FORMATS, GeneratedImage, make_image
from .inputs import describe_image, prepare_image, transcribe
from .rules import Issue
from .voice import synthesize

ALL_PLATFORMS = ["blog", "linkedin", "x", "instagram", "voiceover"]


@dataclass
class Brief:
    text: str = ""
    brand: str = ""
    tone: str = "Friendly and confident"
    audience: str = "General audience"
    cta: str = ""
    platforms: list[str] = field(default_factory=lambda: list(ALL_PLATFORMS))
    image_kinds: list[str] = field(default_factory=lambda: list(FORMATS))
    photo: bytes | None = None
    audio: bytes | None = None
    audio_name: str = "voice-note.wav"
    voice: str | None = None
    image_qa: bool = True


@dataclass
class CampaignResult:
    brief: Brief
    transcript: str = ""
    image_facts: dict | None = None
    copy: dict = field(default_factory=dict)
    first_issues: list[Issue] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    images: list[GeneratedImage] = field(default_factory=list)
    voiceover: bytes | None = None
    voiceover_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    @property
    def name(self) -> str:
        return self.copy.get("campaign_name") or self.brief.brand or "Campaign"


def run(brief: Brief, client: GroqClient | None = None, on_event=lambda k, d: None) -> CampaignResult:
    client = client or GroqClient(on_event=on_event)
    if client.on_event is not on_event and on_event:
        client.on_event = on_event
    res = CampaignResult(brief)
    if not (brief.text.strip() or brief.photo or brief.audio):
        raise ValueError("Give the generator something to work with: a brief, a photo or a voice note.")

    def step(name: str):
        on_event("step", {"name": name, "status": "start"})
        return time.monotonic()

    def done(name: str, t0: float, **extra):
        res.timings[name] = round(time.monotonic() - t0, 1)
        on_event("step", {"name": name, "status": "done", "seconds": res.timings[name], **extra})

    # 1. understand the inputs --------------------------------------------------
    if brief.audio:
        t0 = step("Transcribing voice note")
        res.transcript = transcribe(client, brief.audio, brief.audio_name)
        done("Transcribing voice note", t0, words=len(res.transcript.split()))
    if brief.photo:
        t0 = step("Reading reference photo")
        res.image_facts = describe_image(client, prepare_image(brief.photo))
        done("Reading reference photo", t0)

    # 2. copy + checks ---------------------------------------------------------
    t0 = step("Writing the campaign")
    res.copy, res.first_issues, res.issues, res.fixes = write_campaign(
        client, brief=brief.text, transcript=res.transcript, image_facts=res.image_facts, tone=brief.tone,
        audience=brief.audience, cta=brief.cta, platforms=brief.platforms, brand=brief.brand, emit=on_event)
    done("Writing the campaign", t0, issues_found=len(res.first_issues), issues_left=len(res.issues))

    # 3. images + vision QA ----------------------------------------------------
    prompts = res.copy.get("image_prompts") or {}
    key_message = res.copy.get("key_message") or brief.text[:200]
    for kind in brief.image_kinds:
        prompt = prompts.get(kind) or prompts.get("hero") or key_message
        t0 = step(f"Image: {FORMATS[kind][2]}")
        try:
            gi = make_image(client, kind, prompt, key_message, qa=brief.image_qa, emit=on_event)
        except DailyQuotaError as exc:      # vision quota gone: keep going without QA
            res.warnings.append(str(exc))
            gi = make_image(None, kind, prompt, key_message, qa=False, emit=on_event)
        res.images.append(gi)
        if gi.error and gi.image is None:
            res.warnings.append(f"{FORMATS[kind][2]}: {gi.error}")
        done(f"Image: {FORMATS[kind][2]}", t0, score=gi.qa.get("score"), tries=len(gi.attempts))

    # 4. voiceover -------------------------------------------------------------
    script = res.copy.get("voiceover_script") or ""
    if "voiceover" in brief.platforms and script:
        t0 = step("Recording voiceover")
        try:
            res.voiceover, res.voiceover_seconds = synthesize(client, script, voice=brief.voice, emit=on_event)
        except (TermsRequiredError, DailyQuotaError) as exc:
            res.warnings.append(str(exc))
        except Exception as exc:
            res.warnings.append(f"Voiceover failed: {exc}"[:300])
        done("Recording voiceover", t0, seconds_of_audio=round(res.voiceover_seconds, 1))

    res.usage = {"prompt_tokens": client.usage.prompt_tokens, "completion_tokens": client.usage.completion_tokens,
                 "total_tokens": client.usage.total_tokens, "audio_seconds": round(client.usage.audio_seconds, 1),
                 "tts_chars": client.usage.tts_chars}
    return res


# ------------------------------------------------------------------ export
def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "campaign").lower()).strip("-")[:50] or "campaign"


def to_markdown(res: CampaignResult) -> str:
    c, b = res.copy, res.brief
    md = [f"# {res.name}", "", f"_Generated {res.created} · tone: {b.tone} · audience: {b.audience}_", "",
          f"**Key message:** {c.get('key_message', '')}", ""]
    if b.text.strip():
        md += ["## Brief", "", b.text.strip(), ""]
    if res.transcript:
        md += ["## Voice note transcript", "", res.transcript, ""]
    if res.image_facts:
        md += ["## Reference photo (vision model)", "", "```json", json.dumps(res.image_facts, indent=2, ensure_ascii=False), "```", ""]
    if "blog" in c:
        md += [f"## Blog post: {c['blog'].get('title', '')}", "", c["blog"].get("body_markdown", ""), ""]
    if "linkedin" in c:
        md += ["## LinkedIn", "", c["linkedin"], ""]
    if "x_thread" in c:
        md += ["## X thread", ""] + [f"{i}. {t}" for i, t in enumerate(c["x_thread"], 1)] + [""]
    if "instagram" in c:
        ig = c["instagram"]
        md += ["## Instagram", "", ig.get("caption", ""), "", " ".join(ig.get("hashtags", [])), ""]
    if c.get("voiceover_script"):
        md += ["## Voiceover script", "", c["voiceover_script"], ""]
    if res.images:
        md += ["## Images", ""]
        for gi in res.images:
            if gi.image:
                md += [f"![{gi.qa.get('alt_text') or gi.label}](images/{gi.kind}.jpg)", "",
                       f"- **{gi.label}** · QA score {gi.qa.get('score', '–')}/10 · seed {gi.seed}",
                       f"- Alt text: {gi.qa.get('alt_text', '')}", f"- Prompt: {gi.prompt}", ""]
    checks = ["## Checks", ""]
    checks += [f"- Fixed in revision: {len(res.first_issues) - len(res.issues)} of {len(res.first_issues)} issues"] if res.first_issues else ["- No issues in the first draft"]
    checks += [f"- Still flagged: [{i.asset}] {i.message}" for i in res.issues]
    checks += [f"- Mechanical fix: {f}" for f in res.fixes]
    md += checks + [""]
    return "\n".join(md)


def to_zip(res: CampaignResult) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("campaign.md", to_markdown(res))
        z.writestr("copy.json", json.dumps(res.copy, indent=2, ensure_ascii=False))
        for gi in res.images:
            if gi.image:
                z.writestr(f"images/{gi.kind}.jpg", gi.image)
        if res.voiceover:
            z.writestr("voiceover.wav", res.voiceover)
    return buf.getvalue()


def save(res: CampaignResult) -> str:
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    path = settings.output_dir / f"{datetime.now():%Y%m%d-%H%M}-{slug(res.name)}.zip"
    path.write_bytes(to_zip(res))
    return str(path)
