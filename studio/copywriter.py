"""Write the whole campaign in one JSON call, then let code check it and ask for one targeted revision."""
from __future__ import annotations

import json

from .groq_client import GroqClient
from .rules import Issue, check_copy, enforce_limits

PLATFORM_SPECS = {
    "blog": '"blog": {"title": str, "body_markdown": str}  // 450-800 words, at least two "## " headings, ends with a call to action',
    "linkedin": '"linkedin": str  // up to 1,300 characters; the first line is a hook under 150 characters; short paragraphs; 3-5 hashtags at the end',
    "x": '"x_thread": [str, ...]  // 3-5 posts, each under 260 characters, the first one a hook; no hashtags except at most one in the last post',
    "instagram": '"instagram": {"caption": str, "hashtags": [str]}  // caption under 1,500 characters with line breaks and a few emoji; 8-15 hashtags, each one word starting with #',
    "voiceover": '"voiceover_script": str  // 45-80 words (about 20-30 seconds) written to be spoken; no hashtags, URLs or emoji',
}

SYSTEM = """You are a senior content strategist and copywriter. You turn a brief into a consistent multi-platform
campaign: same core message, adapted to each platform's format and audience.

Hard rules:
- Use ONLY facts from the inputs (brief, voice note transcript, photo description). Never invent prices,
  discounts, percentages, dates, statistics, awards, addresses or customer quotes. If a detail is missing,
  write around it.
- Every asset must reflect the requested tone and audience and end with the requested call to action.
- Image prompts describe a single striking photo or illustration for the campaign: subject, setting, lighting,
  composition, colour palette and style. They must NOT ask for any text, words, letters, logos or watermarks.
- Reply with one JSON object and nothing else."""


def build_prompt(brief: str, transcript: str, image_facts: dict | None, tone: str, audience: str, cta: str,
                 platforms: list[str], brand: str) -> str:
    keys = [PLATFORM_SPECS[p] for p in ("blog", "linkedin", "x", "instagram", "voiceover") if p in platforms]
    parts = [f"BRAND / PRODUCT NAME: {brand or '(not given)'}", f"BRIEF:\n{brief.strip() or '(none)'}"]
    if transcript:
        parts.append(f"VOICE NOTE TRANSCRIPT:\n{transcript.strip()}")
    if image_facts:
        parts.append("REFERENCE PHOTO (as described by a vision model):\n" + json.dumps(image_facts, ensure_ascii=False))
    parts.append(f"TONE: {tone}\nTARGET AUDIENCE: {audience}\nCALL TO ACTION: {cta or 'pick a fitting one'}")
    schema = ",\n  ".join(
        ['"campaign_name": str  // 2-5 words', '"key_message": str  // one sentence every asset is built around']
        + keys
        + ['"image_prompts": {"hero": str, "square": str, "story": str}  // hero 16:9 banner, square 1:1 post, story 9:16 vertical; consistent look across all three']
    )
    return "\n\n".join(parts) + "\n\nReturn JSON with exactly these keys:\n{\n  " + schema + "\n}"


def sources_text(brief: str, transcript: str, image_facts: dict | None, brand: str, cta: str) -> str:
    """Everything the user supplied: the only place numbers in the copy may come from."""
    return "\n".join([brand or "", brief or "", transcript or "", json.dumps(image_facts or {}, ensure_ascii=False),
                      cta or ""])


def revision_prompt(issues: list[Issue]) -> str:
    lines = "\n".join(f"- [{i.asset}] {i.message}" for i in issues)
    return ("A checker found these problems in your JSON:\n" + lines +
            "\n\nFix ONLY these problems and keep everything else the same. Do not add any number that is not in "
            "the inputs. Reply with the complete corrected JSON object.")


def write_campaign(client: GroqClient, *, brief: str, transcript: str = "", image_facts: dict | None = None,
                   tone: str, audience: str, cta: str, platforms: list[str], brand: str = "",
                   emit=lambda k, d: None) -> tuple[dict, list[Issue], list[Issue], list[str]]:
    """Returns (copy, first_issues, remaining_issues, mechanical_fixes)."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(brief, transcript, image_facts, tone, audience, cta,
                                                        platforms, brand)}]
    copy = client.chat_json(messages, temperature=0.7, max_tokens=5000)
    src = sources_text(brief, transcript, image_facts, brand, cta)
    first = check_copy(copy, src, platforms)
    emit("check", {"stage": "draft", "issues": [i.as_dict() for i in first]})
    remaining = first
    if first:
        messages += [{"role": "assistant", "content": json.dumps(copy, ensure_ascii=False)},
                     {"role": "user", "content": revision_prompt(first)}]
        try:
            revised = client.chat_json(messages, temperature=0.4, max_tokens=5000)
            rev_issues = check_copy(revised, src, platforms)
            if len(rev_issues) <= len(first):        # never accept a revision that made things worse
                copy, remaining = revised, rev_issues
        except Exception as exc:                     # keep the draft; the issues stay flagged
            emit("retry", {"reason": f"revision failed: {exc}"[:200], "seconds": 0})
        emit("check", {"stage": "revision", "issues": [i.as_dict() for i in remaining]})
    copy, fixes = enforce_limits(copy)
    remaining = check_copy(copy, src, platforms)
    return copy, first, remaining, fixes
