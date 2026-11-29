"""Voiceover: Groq's Orpheus TTS takes about 200 characters per request, so long scripts are split at
sentence or clause boundaries and the WAV pieces are joined with short pauses."""
from __future__ import annotations

import io
import re
import wave

from .groq_client import GroqClient

CHUNK_CHARS = 190
PAUSE_S = 0.22


def chunk_script(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    pieces: list[str] = []
    for s in sentences:
        while len(s) > limit:                       # split long sentences at a comma or space
            cut = max(s.rfind(", ", 0, limit), s.rfind("; ", 0, limit))
            cut = cut + 1 if cut > limit * 0.4 else s.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            pieces.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            pieces.append(s)
    chunks, cur = [], ""
    for p in pieces:                                 # pack sentences back together up to the limit
        if cur and len(cur) + 1 + len(p) > limit:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def join_wavs(parts: list[bytes], pause_s: float = PAUSE_S) -> tuple[bytes, float]:
    """Concatenate WAV files that share a format, with silence in between. Returns (wav, seconds)."""
    if not parts:
        raise ValueError("no audio to join")
    params, frames = None, []
    for i, p in enumerate(parts):
        with wave.open(io.BytesIO(p)) as w:
            prm = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            if params is None:
                params = prm
            elif prm != params:
                raise ValueError(f"audio part {i + 1} has a different format {prm} vs {params}")
            frames.append(w.readframes(w.getnframes()))
    ch, sw, rate = params
    silence = b"\x00" * int(rate * pause_s) * ch * sw
    data = silence.join(frames)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(rate)
        w.writeframes(data)
    return out.getvalue(), len(data) / (rate * ch * sw)


def synthesize(client: GroqClient, script: str, voice: str | None = None, emit=lambda k, d: None) -> tuple[bytes, float]:
    chunks = chunk_script(script)
    parts = []
    for i, c in enumerate(chunks, 1):
        emit("voice", {"part": i, "of": len(chunks)})
        parts.append(client.speech(c, voice=voice))
    return join_wavs(parts)
