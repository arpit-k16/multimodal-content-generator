"""Checks done by code, not by the model: platform limits and invented numbers.

Each check returns Issue objects. The copywriter gets one chance to fix them; whatever is left is
fixed deterministically where that is safe (trimming a tweet, capping hashtags) or flagged in the UI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

X_LIMIT = 280
LINKEDIN_LIMIT = 3000
LINKEDIN_FOLD = 210          # LinkedIn shows about this many characters before "…see more"
INSTAGRAM_LIMIT = 2200
INSTAGRAM_MAX_TAGS = 30
BLOG_WORDS = (350, 1000)
VOICE_WORDS = (30, 95)       # about 15-40 seconds at a natural pace
THREAD_LEN = (2, 6)


@dataclass
class Issue:
    asset: str          # "x_thread", "linkedin", ...
    rule: str           # short id, e.g. "x_length"
    message: str        # human-readable
    severity: str = "fix"   # "fix" (must change) or "warn"

    def as_dict(self) -> dict:
        return {"asset": self.asset, "rule": self.rule, "message": self.message, "severity": self.severity}


def words(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text or ""))


def hook(text: str) -> str:
    """The part of a LinkedIn post visible before '…see more': the first line or first sentence."""
    first = (text or "").strip().split("\n", 1)[0]
    m = re.match(r"(.+?[.!?])(\s|$)", first)
    return (m.group(1) if m else first).strip()


# ------------------------------------------------------------------ invented numbers
_FIG_RE = re.compile(
    r"(?P<cur>₹|\brs\.?\s?|\binr\s?|\$|\busd\s?|€|£)?(?P<num>\d[\d,]*(?:\.\d+)?)\s?(?P<unit>%|percent|per\s?cent|x\b|k\b|"
    r"lakh|crore|cr\b|million|mn\b|billion|bn\b|hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?|kg|g\b|ml|l\b|"
    r"km|m\b|gb|tb|mah|w\b|kw|am\b|pm\b)?", re.I)
_THREAD_MARK_RE = re.compile(r"(?<!\S)\d{1,2}\s?/\s?\d{1,2}(?!\S)")   # "1/5" tweet numbering
_LIST_RE = re.compile(r"(?m)^\s*\d+[.)]\s")


def _canon(num: str) -> str:
    n = num.replace(",", "")
    try:
        f = float(n)
    except ValueError:
        return n
    return str(int(f)) if f == int(f) else str(f)


def figures(text: str) -> list[tuple[str, str]]:
    """(figure as written, canonical number) for every number that makes a factual claim.

    Small bare numbers ("3 ways", "top 5") and tweet/list numbering are ignored, as are this year and next
    year. Anything with a currency or unit, and any bare number of 11 or more, counts as a claim.
    """
    scan = _THREAD_MARK_RE.sub(" ", text or "")
    scan = _LIST_RE.sub(" ", scan)
    scan = re.sub(r"#\w+", " ", scan)                 # hashtags like #Web3
    yr = date.today().year
    out = []
    for m in _FIG_RE.finditer(scan):
        num = _canon(m.group("num"))
        has_ctx = bool(m.group("cur") or m.group("unit"))
        try:
            val = float(num)
        except ValueError:
            continue
        if not has_ctx and (val <= 10 or (val in (yr, yr + 1))):
            continue
        out.append((m.group(0).strip(), num))
    return out


def unsupported_figures(text: str, sources: str) -> list[str]:
    """Figures in `text` whose number does not appear anywhere in the user's own inputs."""
    known = {_canon(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", sources or "")}
    seen, bad = set(), []
    for shown, num in figures(text):
        if num not in known and shown not in seen:
            seen.add(shown)
            bad.append(shown)
    return bad


# ------------------------------------------------------------------ platform checks
def check_copy(copy: dict, sources: str, platforms: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    if "x" in platforms:
        thread = copy.get("x_thread") or []
        if not (THREAD_LEN[0] <= len(thread) <= THREAD_LEN[1]):
            issues.append(Issue("x_thread", "x_thread_length", f"The X thread has {len(thread)} posts; use "
                                f"{THREAD_LEN[0]}-{THREAD_LEN[1]}."))
        for i, t in enumerate(thread, 1):
            if len(t) > X_LIMIT:
                issues.append(Issue("x_thread", "x_length", f"Post {i} of the X thread is {len(t)} characters; "
                                    f"the limit is {X_LIMIT}."))
    if "linkedin" in platforms:
        li = copy.get("linkedin") or ""
        if len(li) > LINKEDIN_LIMIT:
            issues.append(Issue("linkedin", "linkedin_length", f"The LinkedIn post is {len(li)} characters; the "
                                f"limit is {LINKEDIN_LIMIT}."))
        if len(hook(li)) > LINKEDIN_FOLD:
            issues.append(Issue("linkedin", "linkedin_hook", f"The LinkedIn opening line is {len(hook(li))} "
                                f"characters, so it gets cut at '…see more' (~{LINKEDIN_FOLD}). Make the hook shorter."))
    if "instagram" in platforms:
        ig = copy.get("instagram") or {}
        cap, tags = ig.get("caption") or "", ig.get("hashtags") or []
        full = cap + " " + " ".join(tags)
        if len(full) > INSTAGRAM_LIMIT:
            issues.append(Issue("instagram", "ig_length", f"The Instagram caption with hashtags is {len(full)} "
                                f"characters; the limit is {INSTAGRAM_LIMIT}."))
        if len(tags) > INSTAGRAM_MAX_TAGS:
            issues.append(Issue("instagram", "ig_tags", f"{len(tags)} hashtags; Instagram allows {INSTAGRAM_MAX_TAGS}."))
        bad_tags = [t for t in tags if not re.fullmatch(r"#\w+", t)]
        if bad_tags:
            issues.append(Issue("instagram", "ig_tag_format", f"Hashtags must be one word starting with #: "
                                f"{', '.join(bad_tags[:5])}."))
    if "blog" in platforms:
        body = (copy.get("blog") or {}).get("body_markdown") or ""
        n = words(body)
        if not (BLOG_WORDS[0] <= n <= BLOG_WORDS[1]):
            issues.append(Issue("blog", "blog_length", f"The blog post is {n} words; aim for {BLOG_WORDS[0]}-"
                                f"{BLOG_WORDS[1]}."))
        if len(re.findall(r"(?m)^##\s", body)) < 2:
            issues.append(Issue("blog", "blog_structure", "The blog post needs at least two '## ' section headings."))
    if "voiceover" in platforms:
        n = words(copy.get("voiceover_script") or "")
        if not (VOICE_WORDS[0] <= n <= VOICE_WORDS[1]):
            issues.append(Issue("voiceover", "voice_length", f"The voiceover script is {n} words; aim for "
                                f"{VOICE_WORDS[0]}-{VOICE_WORDS[1]} (about 15-40 seconds)."))

    for asset, text in text_assets(copy, platforms).items():
        bad = unsupported_figures(text, sources)
        if bad:
            issues.append(Issue(asset, "invented_number", f"Numbers not found in your brief, photo or voice note: "
                                f"{', '.join(bad[:8])}. Remove them or use only numbers from the inputs."))
    return issues


def text_assets(copy: dict, platforms: list[str]) -> dict[str, str]:
    out = {}
    if "blog" in platforms:
        b = copy.get("blog") or {}
        out["blog"] = f"{b.get('title', '')}\n{b.get('body_markdown', '')}"
    if "linkedin" in platforms:
        out["linkedin"] = copy.get("linkedin") or ""
    if "x" in platforms:
        out["x_thread"] = "\n".join(copy.get("x_thread") or [])
    if "instagram" in platforms:
        out["instagram"] = (copy.get("instagram") or {}).get("caption") or ""
    if "voiceover" in platforms:
        out["voiceover"] = copy.get("voiceover_script") or ""
    return out


# ------------------------------------------------------------------ deterministic last resort
def trim_to(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > limit * 0.6 else cut).rstrip(" ,;:-") + "…"


def enforce_limits(copy: dict) -> tuple[dict, list[str]]:
    """Safe mechanical fixes after the model's revision: trim over-long tweets, clean and cap hashtags."""
    notes = []
    thread = copy.get("x_thread") or []
    fixed = []
    for i, t in enumerate(thread, 1):
        if len(t) > X_LIMIT:
            notes.append(f"X post {i} trimmed from {len(t)} to {X_LIMIT} characters")
            t = trim_to(t, X_LIMIT)
        fixed.append(t)
    if thread:
        copy["x_thread"] = fixed
    ig = copy.get("instagram") or {}
    tags = ig.get("hashtags") or []
    clean, seen = [], set()
    for t in tags:
        t = "#" + re.sub(r"[^\w]", "", str(t).lstrip("#"))
        if len(t) > 1 and t.lower() not in seen:
            seen.add(t.lower())
            clean.append(t)
    if len(clean) > INSTAGRAM_MAX_TAGS:
        notes.append(f"Hashtags capped at {INSTAGRAM_MAX_TAGS} (had {len(clean)})")
        clean = clean[:INSTAGRAM_MAX_TAGS]
    if tags and clean != tags:
        if not any("Hashtags capped" in n for n in notes):
            notes.append("Hashtags cleaned (one word each, no duplicates)")
        ig["hashtags"] = clean
        copy["instagram"] = ig
    return copy, notes
