"""A small Groq client (OpenAI-compatible REST) with the retry rules learned in Project 2.

- Per-minute rate limits (HTTP 429): wait for the delay Groq states ("try again in 7.5s"), then retry.
- Daily quota errors ("tokens per day"): raise DailyQuotaError at once, so the app never sleeps for hours.
- Timeouts and 5xx: retried with a short backoff.

Plain `requests` instead of the SDK keeps dependencies small and makes the client easy to fake in tests.
"""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

from .config import settings

EventHandler = Callable[[str, dict], None]


class GroqError(RuntimeError):
    """Any API failure that retrying will not fix."""


class DailyQuotaError(GroqError):
    """The free daily allowance for a model is used up; it resets within 24 h."""


class TermsRequiredError(GroqError):
    """Some preview models (e.g. Orpheus TTS) must have their terms accepted once in the Groq console."""


_WAIT_RE = re.compile(r"try again in\s+(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?\s*(?:([\d.]+)ms)?", re.I)


def retry_after(message: str, header: str | None = None) -> float:
    """Seconds to wait, from Groq's message ("try again in 1m2.5s", "in 850ms") or the Retry-After header."""
    m = _WAIT_RE.search(message or "")
    if m and any(m.groups()):
        mins, secs, ms = m.groups()
        return int(mins or 0) * 60 + float(secs or 0) + float(ms or 0) / 1000
    try:
        return float(header) if header else 5.0
    except ValueError:
        return 5.0


def is_daily_quota(message: str) -> bool:
    t = (message or "").lower()
    return any(k in t for k in ("per day", "(tpd)", "(rpd)", "(ash)", "daily"))


def data_url(image: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(image).decode()}"


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating code fences or text around it."""
    text = strip_thinking(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    audio_seconds: float = 0.0
    tts_chars: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class GroqClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, on_event: EventHandler | None = None,
                 max_retries: int | None = None, session: requests.Session | None = None, sleep=time.sleep):
        self.api_key = api_key or settings.groq_api_key
        self.base_url = (base_url or settings.groq_base_url).rstrip("/")
        self.on_event = on_event or (lambda kind, data: None)
        self.max_retries = settings.max_retries if max_retries is None else max_retries
        self.http = session or requests.Session()
        self.sleep = sleep
        self.usage = Usage()

    # ------------------------------------------------------------------ transport
    def _post(self, path: str, *, json_body: dict | None = None, files=None, data=None, timeout: float = 120,
              model: str = "") -> requests.Response:
        if not self.api_key:
            raise GroqError("GROQ_API_KEY is not set. Add it to .env (local) or the app's Secrets (cloud).")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last = ""
        for attempt in range(self.max_retries + 1):
            try:
                r = self.http.post(f"{self.base_url}{path}", headers=headers, json=json_body, files=files,
                                   data=data, timeout=timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last = f"{type(exc).__name__}: {exc}"
                if attempt == self.max_retries:
                    break
                self.on_event("retry", {"model": model, "reason": "network", "seconds": 2 + 2 * attempt})
                self.sleep(2 + 2 * attempt)
                continue
            if r.status_code < 400:
                return r
            msg = _error_message(r)
            if r.status_code == 429 or "rate_limit" in msg:
                if is_daily_quota(msg):
                    raise DailyQuotaError(f"Groq's free daily allowance for {model} is used up (it resets within "
                                          f"24 h). Details: {msg[:300]}")
                wait = min(retry_after(msg, r.headers.get("retry-after")) + 0.5, 65)
                if attempt == self.max_retries:
                    last = msg
                    break
                self.on_event("wait", {"model": model, "seconds": round(wait, 1)})
                self.sleep(wait)
                continue
            if "terms" in msg.lower() and ("accept" in msg.lower() or "model_terms_required" in msg):
                raise TermsRequiredError(
                    f"{model} needs its terms accepted once: open https://console.groq.com/playground?model={model}, "
                    f"accept the terms, then try again.")
            if r.status_code >= 500:
                last = msg
                if attempt < self.max_retries:
                    self.on_event("retry", {"model": model, "reason": f"HTTP {r.status_code}", "seconds": 3})
                    self.sleep(3)
                    continue
            raise GroqError(f"Groq API error {r.status_code} for {model}: {msg[:500]}")
        raise GroqError(f"Groq API kept failing for {model}: {last[:500]}")

    # ------------------------------------------------------------------ endpoints
    def chat(self, messages: list[dict], *, model: str | None = None, json_mode: bool = False,
             temperature: float = 0.7, max_tokens: int = 4096, extra: dict | None = None) -> str:
        model = model or settings.text_model
        body: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature,
                                "max_completion_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = settings.reasoning_effort
        body.update(extra or {})
        r = self._post("/chat/completions", json_body=body, model=model)
        data = r.json()
        u = data.get("usage") or {}
        self.usage.prompt_tokens += int(u.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(u.get("completion_tokens") or 0)
        return strip_thinking(data["choices"][0]["message"].get("content") or "")

    def chat_json(self, messages: list[dict], **kw) -> dict:
        """JSON-mode chat with one repair attempt if the reply is not valid JSON."""
        text = self.chat(messages, json_mode=True, **kw)
        try:
            return parse_json(text)
        except (json.JSONDecodeError, ValueError):
            self.on_event("retry", {"model": kw.get("model") or settings.text_model, "reason": "invalid JSON", "seconds": 0})
            fix = messages + [{"role": "assistant", "content": text[:6000]},
                              {"role": "user", "content": "That was not valid JSON. Reply again with only the JSON object."}]
            return parse_json(self.chat(fix, json_mode=True, **kw))

    def transcribe(self, audio: bytes, filename: str = "audio.wav", model: str | None = None) -> str:
        model = model or settings.stt_model
        r = self._post("/audio/transcriptions", files={"file": (filename, audio)},
                       data={"model": model, "response_format": "verbose_json", "temperature": "0"}, model=model)
        data = r.json()
        self.usage.audio_seconds += float(data.get("duration") or 0)
        return (data.get("text") or "").strip()

    def speech(self, text: str, voice: str | None = None, model: str | None = None) -> bytes:
        model = model or settings.tts_model
        r = self._post("/audio/speech", json_body={"model": model, "voice": voice or settings.tts_voice,
                                                   "input": text, "response_format": "wav"}, model=model)
        self.usage.tts_chars += len(text)
        return r.content


def _error_message(r: requests.Response) -> str:
    try:
        err = r.json().get("error") or {}
        if isinstance(err, dict):
            return " ".join(str(err.get(k, "")) for k in ("message", "code", "type")).strip()
        return str(err)
    except ValueError:
        return r.text[:500]
