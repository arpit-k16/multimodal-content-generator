"""Turn the user's inputs (photo, voice note) into text the copywriter can use."""
from __future__ import annotations

import io

from PIL import Image, ImageOps

from .config import settings
from .groq_client import GroqClient, data_url

MAX_SIDE = 1024          # vision models don't need more; keeps the base64 payload small
MAX_AUDIO_MB = 25        # Groq's free-tier upload limit for speech-to-text


def prepare_image(raw: bytes, max_side: int = MAX_SIDE, quality: int = 88) -> bytes:
    """Fix rotation, drop alpha, shrink to max_side and re-encode as JPEG."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    if img.mode != "RGB":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.convert("RGBA").split()[-1]) if img.mode in ("RGBA", "LA", "P") else bg.paste(img)
        img = bg
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


IMAGE_FACTS_PROMPT = """You are helping a marketer. Look at this reference photo and describe only what is visible.
Return JSON with these keys:
- "subject": what the product or scene is, in one sentence
- "visible_text": any brand names, labels or words printed in the image, exactly as written (empty list if none)
- "colors": the 3-5 dominant colours, as plain names
- "style": the visual style in a few words (e.g. "bright flat-lay product photo")
- "mood": the mood in a few words
- "details": up to 5 notable visible details a copywriter could mention
Do not guess prices, specifications or anything that is not visible."""


def describe_image(client: GroqClient, image: bytes) -> dict:
    msg = [{"role": "user", "content": [
        {"type": "text", "text": IMAGE_FACTS_PROMPT},
        {"type": "image_url", "image_url": {"url": data_url(image)}},
    ]}]
    facts = client.chat_json(msg, model=settings.vision_model, temperature=0.2, max_tokens=900)
    return {k: facts.get(k) for k in ("subject", "visible_text", "colors", "style", "mood", "details")}


def transcribe(client: GroqClient, audio: bytes, filename: str) -> str:
    if len(audio) > MAX_AUDIO_MB * 1024 * 1024:
        raise ValueError(f"The audio file is larger than {MAX_AUDIO_MB} MB; please upload a shorter clip.")
    return client.transcribe(audio, filename)
