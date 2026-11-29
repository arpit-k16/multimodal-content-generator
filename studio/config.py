"""Settings, read from .env locally or from Streamlit secrets in the cloud."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)  # the project .env wins over system-wide variables


def _env(name: str, default: str | None = None) -> str | None:
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_base_url: str = field(default_factory=lambda: _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))

    text_model: str = field(default_factory=lambda: _env("TEXT_MODEL", "openai/gpt-oss-120b"))
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL", "qwen/qwen3.8-27b"))
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "whisper-large-v3-turbo"))
    tts_model: str = field(default_factory=lambda: _env("TTS_MODEL", "canopylabs/orpheus-v1-english"))
    tts_voice: str = field(default_factory=lambda: _env("TTS_VOICE", "troy"))

    image_model: str = field(default_factory=lambda: _env("IMAGE_MODEL", "flux"))
    pollinations_token: str | None = field(default_factory=lambda: _env("POLLINATIONS_TOKEN"))
    image_gap_s: float = field(default_factory=lambda: float(_env("IMAGE_GAP_S", "16")))  # anonymous tier: 1 req / 15 s

    reasoning_effort: str = field(default_factory=lambda: _env("REASONING_EFFORT", "low"))
    max_retries: int = field(default_factory=lambda: int(_env("MAX_RETRIES", "6")))
    qa_min_score: int = field(default_factory=lambda: int(_env("QA_MIN_SCORE", "7")))

    output_dir: Path = field(default_factory=lambda: Path(_env("OUTPUT_DIR", str(ROOT / "outputs"))))


settings = Settings()
