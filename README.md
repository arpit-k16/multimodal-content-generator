<div align="center">

# 🎨 Multi-Modal Content Generator

**One brief in, a full campaign out: blog post, LinkedIn post, X thread, Instagram caption, on-brand images and a voiceover. Every platform limit and every number is checked by code, and every image is reviewed by a vision model.**

### [🚀 Try the live demo →](https://multimodal-content-generator-arpit.streamlit.app)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Groq](https://img.shields.io/badge/Groq-text%20·%20vision%20·%20speech-F55036)](https://console.groq.com/)
[![Pollinations](https://img.shields.io/badge/Images-Pollinations-7C3AED)](https://pollinations.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/test_studio.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 📌 Overview

A small team launching something (a café, a product, a webinar) needs the same message in five formats, each with
its own rules. This app takes a brief in any mix of **text, a reference photo and a voice note**, and returns a
consistent campaign:

| Input | Model | What happens |
|---|---|---|
| 📝 Brief | — | The facts: what, where, when, prices |
| 📷 Reference photo | Qwen 3.8 (vision) on Groq | Describes only what is visible: product, label text, colours, style, mood |
| 🎙️ Voice note or mic recording | Whisper large-v3-turbo on Groq | Transcribed and added to the brief |

| Output | Model |
|---|---|
| Blog post, LinkedIn post, X thread, Instagram caption + hashtags, voiceover script | gpt-oss-120b on Groq (one JSON call) |
| Hero 16:9, square 1:1 and story 9:16 images | FLUX via Pollinations (free, no key) |
| Image review and alt text | Qwen 3.8 (vision) |
| Voiceover audio | Orpheus TTS on Groq (6 voices) |

Everything runs on free tiers with **one Groq key**.

## 🧭 How it works

```mermaid
flowchart TB
    A[Brief + photo + voice note] --> B[Vision: describe photo]
    A --> C[Whisper: transcribe]
    B --> D[Copywriter: one JSON campaign]
    C --> D
    D --> E{Code checks: limits + invented numbers}
    E -- issues --> F[One targeted revision]
    F --> G[Mechanical fixes: trim, clean hashtags]
    E -- ok --> G
    G --> H[Images: Pollinations FLUX]
    H --> I{Vision QA: score, text, alt text}
    I -- below 7 or garbled text --> H
    I -- ok --> J[Voiceover: Orpheus TTS]
    J --> K[Preview + ZIP export]
```

## 🛡️ Checks done by code, not by the model

| Check | Rule | What happens |
|---|---|---|
| X thread | 2–6 posts, each ≤ 280 characters | Revision; then over-long posts are trimmed at a word boundary |
| LinkedIn | ≤ 3,000 characters, hook fits before “…see more” (~210 chars) | Revision |
| Instagram | Caption ≤ 2,200 characters, ≤ 30 one-word hashtags | Revision; then hashtags are cleaned, de-duplicated and capped |
| Blog | 350–1,000 words, at least two `##` sections | Revision |
| Voiceover | 30–95 words (about 15–40 seconds) | Revision |
| **No invented numbers** | Every price, %, date, count or unit in the copy must appear in the brief, transcript or photo description | Revision; anything left is flagged in the UI |
| **Image QA** | A vision model scores each image 1–10, flags text or fake logos, writes alt text | Regenerated once with a new seed if below 7 or garbled; the better image is kept |

A revision that makes things worse is never accepted. The "Checks" tab shows what was found, what was fixed and
what is still flagged.

## 🗂 Project structure

```text
├── app.py                 Streamlit UI: inputs, live progress, platform previews, ZIP export
├── main.py                CLI: python main.py "brief" --photo p.jpg --audio note.m4a
├── studio/
│   ├── groq_client.py     REST client: chat/JSON, Whisper, TTS; rate-limit waits, daily-quota errors
│   ├── inputs.py          Photo → facts (vision), voice note → text (Whisper)
│   ├── copywriter.py      Prompt, one JSON call, check → revise → enforce
│   ├── rules.py           Platform limits and the invented-number check
│   ├── images.py          Pollinations client (rate-limited) and the vision QA loop
│   ├── voice.py           Script chunking for Orpheus and WAV joining
│   ├── pipeline.py        Orchestration, Markdown and ZIP export
│   └── config.py          Settings from .env / Streamlit secrets
└── tests/test_studio.py   Offline tests with a fake Groq client (no key, no internet)
```

## 🚀 Quick start

```powershell
git clone https://github.com/arpit-k16/multimodal-content-generator.git
cd multimodal-content-generator
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # paste your free GROQ_API_KEY
pytest -q
streamlit run app.py
```

The Orpheus voice model is in preview: accept its terms once at
`https://console.groq.com/playground?model=canopylabs/orpheus-v1-english`, or the voiceover is skipped with a
clear message (everything else still works).

## ⚙️ Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required; free at console.groq.com |
| `TEXT_MODEL` | `openai/gpt-oss-120b` | Copywriting |
| `VISION_MODEL` | `qwen/qwen3.8-27b` | Photo understanding and image QA |
| `STT_MODEL` | `whisper-large-v3-turbo` | Voice notes |
| `TTS_MODEL`, `TTS_VOICE` | `canopylabs/orpheus-v1-english`, `troy` | Voiceover |
| `IMAGE_MODEL` | `flux` | Pollinations model |
| `POLLINATIONS_TOKEN` | — | Optional free token: no watermark, faster |
| `QA_MIN_SCORE` | `7` | Below this, an image is regenerated once |

## ☁️ Deployment

Deployed on Streamlit Community Cloud (Python 3.12) with `GROQ_API_KEY` in Secrets. One campaign runs at a time per
server, because the free API limits and the image rate limit are shared.

## ⚠️ Limitations

- The number check catches invented figures, not wrong wording around correct ones.
- Pollinations' anonymous tier allows about one image every 15 seconds and may add a small watermark.
- The vision and TTS models are Groq preview models and may change; both are one setting away.
- Image QA is a model's opinion; it catches obvious misses and stray text, not taste.

## 📄 License

[MIT](LICENSE) © Arpit Kumar
