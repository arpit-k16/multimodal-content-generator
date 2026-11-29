"""Generate a campaign from the terminal.

    python main.py "Chai & Code is a co-working café opening in Indiranagar on 15 December. Day pass ₹499."
    python main.py brief.txt --photo product.jpg --audio note.m4a --tone "Bold and witty"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from studio import Brief, run, save
from studio.config import settings


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Modal Content Generator")
    ap.add_argument("brief", nargs="?", default="", help="brief text, or a path to a .txt file")
    ap.add_argument("--brand", default="")
    ap.add_argument("--tone", default="Friendly and confident")
    ap.add_argument("--audience", default="General audience")
    ap.add_argument("--cta", default="")
    ap.add_argument("--photo", type=Path)
    ap.add_argument("--audio", type=Path)
    ap.add_argument("--voice", default=settings.tts_voice)
    ap.add_argument("--no-qa", action="store_true", help="skip the vision QA of generated images")
    a = ap.parse_args()
    if not settings.groq_api_key:
        sys.exit("Set GROQ_API_KEY in .env first (see .env.example).")
    text = Path(a.brief).read_text(encoding="utf-8") if a.brief.endswith(".txt") and Path(a.brief).exists() else a.brief
    brief = Brief(text=text, brand=a.brand, tone=a.tone, audience=a.audience, cta=a.cta, voice=a.voice,
                  photo=a.photo.read_bytes() if a.photo else None, audio=a.audio.read_bytes() if a.audio else None,
                  audio_name=a.audio.name if a.audio else "voice-note.wav", image_qa=not a.no_qa)

    def on_event(kind: str, d: dict) -> None:
        if kind == "step":
            print(("▶ " if d["status"] == "start" else "  ✓ ") + d["name"] + (f" ({d['seconds']} s)" if "seconds" in d else ""))
        elif kind == "wait":
            print(f"    ⏳ waiting {d['seconds']} s for {d['model']}")
        elif kind == "check" and d["issues"]:
            print(f"    🛡 {d['stage']}: {len(d['issues'])} issue(s)")

    res = run(brief, on_event=on_event)
    print(f"\n{res.name}: {res.copy.get('key_message', '')}")
    for w in res.warnings:
        print("⚠", w)
    print("Saved:", save(res))


if __name__ == "__main__":
    main()
