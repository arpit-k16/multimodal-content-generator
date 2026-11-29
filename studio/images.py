"""Image generation with Pollinations (free; works without a key) and a vision-model QA loop.

The anonymous tier allows about one request every 15 seconds, so calls are spaced by a process-wide lock.
A free Pollinations token (POLLINATIONS_TOKEN) raises the limit and removes the watermark.
"""
from __future__ import annotations

import io
import random
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import requests
from PIL import Image

from .config import settings
from .groq_client import GroqClient, data_url

BASE = "https://image.pollinations.ai/prompt/"
FORMATS = {  # name: (width, height, label)
    "hero": (1280, 720, "Hero banner 16:9"),
    "square": (1080, 1080, "Feed post 1:1"),
    "story": (720, 1280, "Story / Reel 9:16"),
}
NO_TEXT = "no text, no letters, no words, no logos, no watermark"

_LOCK = threading.Lock()
_LAST = [0.0]


class ImageError(RuntimeError):
    pass


def image_url(prompt: str, width: int, height: int, seed: int, model: str | None = None, token: str | None = None) -> str:
    params = f"width={width}&height={height}&seed={seed}&model={model or settings.image_model}&private=true"
    if token:
        params += "&nologo=true"
    return f"{BASE}{quote(prompt, safe='')}?{params}"


def fetch_image(prompt: str, width: int, height: int, seed: int, *, http=None, sleep=time.sleep, now=time.monotonic,
                emit=lambda k, d: None, attempts: int = 3) -> bytes:
    http = http or requests
    token = settings.pollinations_token
    gap = 3.0 if token else settings.image_gap_s
    url = image_url(prompt, width, height, seed, token=token)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    last = ""
    for attempt in range(attempts):
        with _LOCK:                                       # one request at a time, spaced for the free tier
            wait = _LAST[0] + gap - now()
            if wait > 0:
                emit("wait", {"model": "pollinations", "seconds": round(wait, 1)})
                sleep(wait)
            try:
                r = http.get(url, headers=headers, timeout=150)
            except requests.RequestException as exc:
                r, last = None, f"{type(exc).__name__}: {exc}"
            _LAST[0] = now()
        if r is not None and r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
            return to_jpeg(r.content)
        if r is not None:
            last = f"HTTP {r.status_code}: {r.text[:200] if 'text' in r.headers.get('content-type', '') else ''}"
        if attempt < attempts - 1:
            pause = 20 if (r is not None and r.status_code == 429) else 5
            emit("retry", {"model": "pollinations", "reason": last[:120], "seconds": pause})
            sleep(pause)
    raise ImageError(f"Pollinations did not return an image ({last}).")


def to_jpeg(raw: bytes, quality: int = 90) -> bytes:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


QA_PROMPT = """You are an art director reviewing an AI-generated image for a marketing campaign.

Campaign key message: {message}
Intended image: {prompt}
Format: {label}

Return JSON with:
- "score": integer 1-10, how well the image fits the intended image and campaign (7+ means publishable)
- "matches": true if the main subject is what was intended
- "garbled_text": true if the image contains any text, letters, fake logos or watermark-like marks
- "issues": list of short problems (empty if none)
- "alt_text": one accessible alt-text sentence describing what is actually in the image (max 25 words)"""


def review_image(client: GroqClient, image: bytes, prompt: str, message: str, label: str) -> dict:
    thumb = Image.open(io.BytesIO(image))
    thumb.thumbnail((768, 768))
    buf = io.BytesIO()
    thumb.convert("RGB").save(buf, "JPEG", quality=85)
    msg = [{"role": "user", "content": [
        {"type": "text", "text": QA_PROMPT.format(message=message, prompt=prompt, label=label)},
        {"type": "image_url", "image_url": {"url": data_url(buf.getvalue())}},
    ]}]
    qa = client.chat_json(msg, model=settings.vision_model, temperature=0.1, max_tokens=600)
    try:
        score = max(1, min(10, int(round(float(qa.get("score", 0))))))
    except (TypeError, ValueError):
        score = 0
    return {"score": score, "matches": bool(qa.get("matches", False)), "garbled_text": bool(qa.get("garbled_text", False)),
            "issues": [str(x) for x in (qa.get("issues") or [])][:5], "alt_text": str(qa.get("alt_text") or "").strip()}


@dataclass
class GeneratedImage:
    kind: str
    label: str
    prompt: str
    image: bytes | None = None
    seed: int = 0
    qa: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)   # [{"seed", "score", "issues"}] for every try
    error: str | None = None

    @property
    def passed(self) -> bool:
        return bool(self.qa) and self.qa.get("score", 0) >= settings.qa_min_score and not self.qa.get("garbled_text")


def needs_retry(qa: dict, min_score: int) -> bool:
    return qa.get("score", 0) < min_score or qa.get("garbled_text") or not qa.get("matches", True)


def make_image(client: GroqClient | None, kind: str, prompt: str, key_message: str, *, qa: bool = True,
               max_tries: int = 2, emit=lambda k, d: None, fetch=fetch_image, rng=random) -> GeneratedImage:
    w, h, label = FORMATS[kind]
    full = f"{prompt.strip().rstrip('.')}. {NO_TEXT}"
    out = GeneratedImage(kind, label, full)
    best = None
    for attempt in range(max_tries):
        seed = rng.randint(1, 2_000_000_000)
        emit("image", {"kind": kind, "attempt": attempt + 1, "status": "generating"})
        try:
            img = fetch(full, w, h, seed, emit=emit)
        except Exception as exc:
            out.error = str(exc)
            emit("image", {"kind": kind, "attempt": attempt + 1, "status": "failed", "error": str(exc)[:200]})
            continue
        review = {}
        if qa and client is not None:
            try:
                review = review_image(client, img, prompt, key_message, label)
            except Exception as exc:   # QA is a bonus: keep the image if the reviewer fails
                review = {"score": 0, "matches": True, "garbled_text": False, "issues": [f"review failed: {exc}"[:150]],
                          "alt_text": ""}
        out.attempts.append({"seed": seed, "score": review.get("score"), "issues": review.get("issues", [])})
        emit("image", {"kind": kind, "attempt": attempt + 1, "status": "reviewed", "score": review.get("score"),
                       "garbled_text": review.get("garbled_text"), "issues": review.get("issues", [])})
        if best is None or (review.get("score", 0), not review.get("garbled_text")) > \
                (best[2].get("score", 0), not best[2].get("garbled_text")):
            best = (img, seed, review)
        if not qa or not needs_retry(review, settings.qa_min_score):
            break
    if best:
        out.image, out.seed, out.qa = best
        out.error = None
    return out
