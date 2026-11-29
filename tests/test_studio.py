"""Offline tests: no API key or internet. A fake Groq client and fake image fetcher stand in for the services."""
from __future__ import annotations

import io
import json
import wave
import zipfile

import pytest
from PIL import Image

from studio import images as IM
from studio import rules as R
from studio.copywriter import build_prompt, write_campaign
from studio.groq_client import DailyQuotaError, GroqClient, GroqError, parse_json, retry_after, strip_thinking
from studio.inputs import prepare_image
from studio.pipeline import Brief, run, to_markdown, to_zip
from studio.voice import chunk_script, join_wavs


# ------------------------------------------------------------------ helpers
def wav(seconds=0.5, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(rate * seconds))
    return buf.getvalue()


def jpeg(w=64, h=64, color=(200, 80, 40)):
    out = io.BytesIO()
    Image.new("RGB", (w, h), color).save(out, "JPEG")
    return out.getvalue()


GOOD_COPY = {
    "campaign_name": "Chai and Code",
    "key_message": "A calm café in Indiranagar where developers can work all day.",
    "blog": {"title": "Work better at Chai and Code",
             "body_markdown": "## Why\n" + "word " * 250 + "\n## Visit\n" + "word " * 200 + "Come by."},
    "linkedin": "Your laptop deserves better than a noisy café.\n\nChai and Code opens in Indiranagar.\n\n#Bengaluru",
    "x_thread": ["Meet Chai and Code.", "Fast Wi-Fi and quiet desks.", "Opening soon in Indiranagar. Come say hi."],
    "instagram": {"caption": "Chai, code and calm ☕", "hashtags": ["#Bengaluru", "#CoWorking", "#Chai"]},
    "voiceover_script": " ".join(["Chai and Code is a calm place to work with great chai and fast Wi-Fi."] * 4),
    "image_prompts": {"hero": "a cosy cafe with laptops", "square": "a cup of chai beside a laptop",
                      "story": "a developer smiling at a cafe desk"},
}
ALL = ["blog", "linkedin", "x", "instagram", "voiceover"]
BRIEF = "Chai and Code is a co-working café opening in Indiranagar, Bengaluru. Day pass ₹499. Opens 15 December."


class FakeClient(GroqClient):
    """Replays queued JSON replies for chat calls; records calls."""

    def __init__(self, replies, speech_fn=None):
        super().__init__(api_key="test", sleep=lambda s: None)
        self.replies = list(replies)
        self.calls = []
        self.speech_fn = speech_fn or (lambda text: wav(0.2))

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)

    def transcribe(self, audio, filename="a.wav", model=None):
        return "Launch is on 15 December and the day pass is ₹499."

    def speech(self, text, voice=None, model=None):
        assert len(text) <= 200
        return self.speech_fn(text)


# ------------------------------------------------------------------ client utilities
def test_retry_after_parses_groq_messages():
    assert retry_after("Please try again in 7.5s.") == 7.5
    assert retry_after("try again in 1m2.5s") == 62.5
    assert retry_after("try again in 850ms") == 0.85
    assert retry_after("no hint", "12") == 12.0


def test_parse_json_tolerates_fences_and_thinking():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>hmm</think>Sure: {"b": 2} done') == {"b": 2}
    assert strip_thinking("<think>x</think> hi") == "hi"


class _Resp:
    def __init__(self, status, body=None, headers=None, content=b""):
        self.status_code, self._body, self.headers, self.content = status, body or {}, headers or {}, content
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.posts = 0

    def post(self, *a, **k):
        self.posts += 1
        return self.responses.pop(0)


def test_client_waits_on_rate_limit_then_succeeds():
    waits = []
    ok = _Resp(200, {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    s = _Session([_Resp(429, {"error": {"message": "Rate limit reached on tokens per minute (TPM). Please try again in 2.5s.",
                                        "code": "rate_limit_exceeded"}}), ok])
    c = GroqClient(api_key="k", session=s, sleep=waits.append)
    assert c.chat([{"role": "user", "content": "x"}], model="m") == "hi"
    assert waits == [3.0] and c.usage.total_tokens == 5


def test_daily_quota_fails_fast():
    s = _Session([_Resp(429, {"error": {"message": "Rate limit reached on tokens per day (TPD): Limit 200000",
                                        "code": "rate_limit_exceeded"}})])
    c = GroqClient(api_key="k", session=s, sleep=lambda x: pytest.fail("should not sleep"))
    with pytest.raises(DailyQuotaError):
        c.chat([{"role": "user", "content": "x"}], model="m")
    assert s.posts == 1


def test_missing_key_is_a_clear_error():
    c = GroqClient(api_key="", sleep=lambda s: None)
    c.api_key = None
    with pytest.raises(GroqError, match="GROQ_API_KEY"):
        c.chat([{"role": "user", "content": "x"}])


# ------------------------------------------------------------------ rules
def test_good_copy_passes_all_checks():
    assert R.check_copy(GOOD_COPY, BRIEF, ALL) == []


def test_invented_numbers_are_caught_but_brief_numbers_pass():
    assert R.unsupported_figures("Day pass ₹499, opens 15 December", BRIEF) == []
    bad = R.unsupported_figures("Get 20% off! Over 5,000 happy coders. 3 reasons to visit. Thread 1/3", BRIEF)
    assert bad == ["20%", "5,000"]                 # small counts and thread numbering are not claims


def test_platform_limits():
    copy = json.loads(json.dumps(GOOD_COPY))
    copy["x_thread"] = ["a" * 300]
    copy["linkedin"] = "x" * 250 + ". rest"
    copy["instagram"]["hashtags"] = [f"#t{i}" for i in range(35)] + ["#two words"]
    copy["blog"]["body_markdown"] = "short"
    rules = {i.rule for i in R.check_copy(copy, BRIEF, ALL)}
    assert {"x_thread_length", "x_length", "linkedin_hook", "ig_tags", "ig_tag_format", "blog_length",
            "blog_structure"} <= rules


def test_enforce_limits_trims_and_cleans():
    copy = {"x_thread": ["word " * 70], "instagram": {"caption": "c", "hashtags": ["#a", "b c", "#a"] + [f"#t{i}" for i in range(40)]}}
    out, notes = R.enforce_limits(copy)
    assert len(out["x_thread"][0]) <= 280 and out["x_thread"][0].endswith("…")
    tags = out["instagram"]["hashtags"]
    assert len(tags) == 30 and "#bc" in tags and tags.count("#a") == 1
    assert any("trimmed" in n for n in notes)


def test_linkedin_hook_is_first_sentence():
    assert R.hook("Short hook. Then more.\nNext line") == "Short hook."


# ------------------------------------------------------------------ copywriter
def test_prompt_contains_inputs_and_only_requested_platforms():
    p = build_prompt(BRIEF, "transcript here", {"subject": "a mug"}, "Playful", "Developers", "Book a desk",
                     ["linkedin", "x"], "Chai and Code")
    assert "transcript here" in p and "a mug" in p and '"linkedin"' in p and '"x_thread"' in p
    assert '"blog"' not in p and '"instagram"' not in p


def test_revision_fixes_invented_number():
    draft = json.loads(json.dumps(GOOD_COPY))
    draft["linkedin"] = "Join 10,000 developers at Chai and Code.\n\n#Bengaluru"
    client = FakeClient([draft, GOOD_COPY])
    copy, first, remaining, fixes = write_campaign(client, brief=BRIEF, tone="t", audience="a", cta="c", platforms=ALL)
    assert [i.rule for i in first] == ["invented_number"] and remaining == []
    assert "10,000" in client.calls[1][0][-1]["content"]         # the revision request names the bad number
    assert copy["linkedin"] == GOOD_COPY["linkedin"]


def test_worse_revision_is_rejected():
    draft = json.loads(json.dumps(GOOD_COPY))
    draft["linkedin"] = "Join 10,000 developers.\n#x"
    worse = json.loads(json.dumps(draft))
    worse["x_thread"] = ["Save 50% today", "and 99 more"]
    copy, first, remaining, _ = write_campaign(FakeClient([draft, worse]), brief=BRIEF, tone="t", audience="a",
                                               cta="c", platforms=ALL)
    assert copy["x_thread"] == GOOD_COPY["x_thread"] and len(remaining) == 1


# ------------------------------------------------------------------ images
def test_image_url_has_size_seed_and_no_text_prompt_is_encoded():
    u = IM.image_url("a cafe, no text", 1280, 720, 42, model="flux")
    assert u.startswith(IM.BASE) and "a%20cafe%2C%20no%20text" in u and "width=1280" in u and "seed=42" in u
    assert "nologo" not in u


def test_fetch_retries_then_returns_jpeg(monkeypatch):
    class H:
        def __init__(self):
            self.n = 0

        def get(self, url, headers=None, timeout=None):
            self.n += 1
            if self.n == 1:
                return _Resp(429, {"error": "slow down"}, {"content-type": "application/json"})
            png = io.BytesIO()
            Image.new("RGB", (8, 8)).save(png, "PNG")
            return _Resp(200, headers={"content-type": "image/png"}, content=png.getvalue())

    clock = [1000.0]
    out = IM.fetch_image("p", 8, 8, 1, http=H(), sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                         now=lambda: clock[0])
    assert out[:2] == b"\xff\xd8"                  # re-encoded as JPEG


def test_qa_loop_regenerates_bad_image_and_keeps_best():
    reviews = [{"score": 4, "matches": True, "garbled_text": True, "issues": ["fake text"], "alt_text": "bad"},
               {"score": 8, "matches": True, "garbled_text": False, "issues": [], "alt_text": "A cosy café."}]
    client = FakeClient(reviews)
    seeds = iter([11, 22])

    class Rng:
        def randint(self, a, b):
            return next(seeds)

    gi = IM.make_image(client, "hero", "a cafe", "msg", fetch=lambda *a, **k: jpeg(), rng=Rng())
    assert gi.seed == 22 and gi.qa["score"] == 8 and len(gi.attempts) == 2 and gi.passed
    assert "no text" in gi.prompt


def test_qa_stops_after_a_good_first_image():
    client = FakeClient([{"score": 9, "matches": True, "garbled_text": False, "issues": [], "alt_text": "ok"}])
    gi = IM.make_image(client, "square", "p", "m", fetch=lambda *a, **k: jpeg())
    assert len(gi.attempts) == 1 and len(client.calls) == 1


# ------------------------------------------------------------------ voice
def test_chunks_respect_the_tts_limit():
    text = "Hello there. " + ("This is a long clause, with commas, that keeps going " * 8) + "End."
    chunks = chunk_script(text)
    assert chunks and all(len(c) <= 190 for c in chunks)
    assert " ".join(chunks).replace("  ", " ").startswith("Hello there.")


def test_join_wavs_adds_pauses():
    audio, secs = join_wavs([wav(0.5), wav(0.5)], pause_s=0.25)
    assert abs(secs - 1.25) < 0.01
    with pytest.raises(ValueError):
        join_wavs([wav(0.1, 24000), wav(0.1, 16000)])


# ------------------------------------------------------------------ inputs
def test_prepare_image_shrinks_and_flattens_alpha():
    big = io.BytesIO()
    Image.new("RGBA", (3000, 1500), (0, 0, 0, 0)).save(big, "PNG")
    out = Image.open(io.BytesIO(prepare_image(big.getvalue())))
    assert out.format == "JPEG" and max(out.size) == 1024 and out.mode == "RGB"


# ------------------------------------------------------------------ end to end with fakes
def test_pipeline_end_to_end(monkeypatch):
    monkeypatch.setattr(IM, "fetch_image", lambda *a, **k: jpeg())
    import studio.pipeline as P
    monkeypatch.setattr(P, "make_image", lambda client, kind, prompt, msg, **k: IM.make_image(
        client, kind, prompt, msg, fetch=lambda *a, **kk: jpeg(), **k))
    review = {"score": 8, "matches": True, "garbled_text": False, "issues": [], "alt_text": "alt"}
    facts = {"subject": "a cup of chai", "visible_text": [], "colors": ["amber"], "style": "photo", "mood": "warm", "details": []}
    client = FakeClient([facts, GOOD_COPY, review, review, review])
    events = []
    res = run(Brief(text=BRIEF, brand="Chai and Code", photo=jpeg(), audio=wav(), audience="Developers"),
              client=client, on_event=lambda k, d: events.append(k))
    assert res.transcript and res.image_facts["subject"] == "a cup of chai"
    assert [g.kind for g in res.images] == ["hero", "square", "story"] and all(g.image for g in res.images)
    assert res.voiceover and res.voiceover_seconds > 0 and not res.issues
    z = zipfile.ZipFile(io.BytesIO(to_zip(res)))
    assert {"campaign.md", "copy.json", "images/hero.jpg", "voiceover.wav"} <= set(z.namelist())
    assert "Chai and Code" in to_markdown(res) and "step" in events


def test_pipeline_needs_some_input():
    with pytest.raises(ValueError):
        run(Brief(text="  "), client=FakeClient([]))
