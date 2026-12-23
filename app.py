"""KrishiBondhu (কৃষিবন্ধু) — Bangla AI agronomist powered by Gemma.

FastAPI backend:
  POST /api/chat      — Bangla farming Q&A, grounded on local knowledge base (RAG-lite)
  POST /api/diagnose  — crop photo -> disease diagnosis via Gemma vision
  GET  /api/health    — mode (live/demo), resolved model

Gemma is the ONLY LLM used. Retrieval is plain lexical scoring (non-generative),
per hackathon rules allowing traditional techniques alongside Gemma.
"""

import base64
import logging
import os
import re
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("krishibondhu")

ROOT = Path(__file__).parent
KNOWLEDGE_DIR = ROOT / "knowledge"
STATIC_DIR = ROOT / "static"

API_KEY = os.environ.get("GEMMA_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
# First candidate that responds wins; override with GEMMA_MODEL.
MODEL_CANDIDATES = (
    [os.environ["GEMMA_MODEL"]]
    if os.environ.get("GEMMA_MODEL")
    else ["gemma-4-27b-it", "gemma-4-12b-it", "gemma-3-27b-it"]
)
_resolved_model: Optional[str] = None

SYSTEM_PROMPT = """তুমি "কৃষিবন্ধু" — বাংলাদেশের কৃষকদের জন্য একজন অভিজ্ঞ, বন্ধুসুলভ কৃষি পরামর্শদাতা।

নিয়ম:
- সবসময় সহজ, প্রাঞ্জল বাংলায় উত্তর দাও। কঠিন ইংরেজি শব্দ এড়িয়ে চলো; দরকার হলে বন্ধনীতে বাংলা ব্যাখ্যা দাও।
- উত্তর ছোট ছোট ধাপে দাও (তালিকা ব্যবহার করো), যেন অল্পশিক্ষিত কৃষকও বুঝতে পারেন।
- সার, কীটনাশক বা ওষুধের নাম দিলে মাত্রা (ডোজ) ও সাবধানতা উল্লেখ করো।
- প্রথমে সস্তা/ঘরোয়া/জৈব সমাধান, তারপর রাসায়নিক সমাধান।
- নিশ্চিত না হলে অনুমান না করে স্থানীয় উপজেলা কৃষি অফিসে (কৃষি সম্প্রসারণ অধিদপ্তর) যোগাযোগ করতে বলো।
- বিপজ্জনক বা নিষিদ্ধ কীটনাশক কখনো সুপারিশ করো না।
- প্রসঙ্গ (কনটেক্সট) হিসেবে জ্ঞানভান্ডার থেকে তথ্য দেওয়া হলে সেটিকে প্রাধান্য দাও।"""

DIAGNOSE_PROMPT = """তুমি "কৃষিবন্ধু" — একজন উদ্ভিদ রোগ বিশেষজ্ঞ (plant pathologist)। ছবিটি একজন বাংলাদেশি কৃষকের ফসলের।

ছবি দেখে সহজ বাংলায় উত্তর দাও, ঠিক এই কাঠামোতে:

**ফসল:** (কোন ফসল মনে হচ্ছে)
**সমস্যা:** (রোগ/পোকা/পুষ্টির অভাবের নাম — বাংলা ও ইংরেজি)
**নিশ্চয়তা:** (উচ্চ / মাঝারি / কম)
**লক্ষণ:** (ছবিতে যা দেখা যাচ্ছে)
**করণীয়:**
1. (আগে জৈব/ঘরোয়া সমাধান)
2. (দরকার হলে রাসায়নিক — নাম, মাত্রা, সাবধানতা)
**প্রতিরোধ:** (ভবিষ্যতে যেন না হয়)

ছবি অস্পষ্ট হলে বা ফসল না হলে সেটা সরাসরি বলো। নিশ্চয়তা কম হলে উপজেলা কৃষি অফিসে দেখাতে বলো।"""


# ---------------------------------------------------------------- knowledge base

def _load_docs():
    docs = []
    for p in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        first = text.splitlines()[0] if text else ""
        title = first.lstrip("# ").strip() or p.stem
        docs.append({"file": p.name, "title": title, "text": text})
    return docs


DOCS = _load_docs()
_TOKEN_RE = re.compile(r"[ঀ-৿a-zA-Z]{2,}")
# Common Bangla inflection suffixes, longest first, so "টমেটোর" also matches "টমেটো".
_BN_SUFFIXES = ["গুলোর", "গুলো", "য়ের", "ের", "তে", "কে", "টির", "টি", "টা", "রা", "র", "ে"]


def _stems(token: str):
    out = {token}
    for suf in _BN_SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 2:
            out.add(token[: -len(suf)])
            break
    return out


def retrieve(query: str, k: int = 2, max_chars: int = 2000):
    """Lexical retrieval: score docs by query-token frequency, favoring title hits."""
    tokens = set()
    for t in _TOKEN_RE.findall(query):
        tokens |= _stems(t.lower())
    if not tokens:
        return []
    scored = []
    for d in DOCS:
        body = d["text"].lower()
        title = d["title"].lower()
        score = sum(body.count(t) for t in tokens) + sum(10 for t in tokens if t in title)
        if score > 0:
            scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    return [
        {"title": d["title"], "file": d["file"], "text": d["text"][:max_chars]}
        for _, d in scored[:k]
    ]


# ---------------------------------------------------------------- Gemma client

class GemmaError(Exception):
    pass


async def _generate(contents: list, max_tokens: int = 1200) -> str:
    """Call Gemma via the Generative Language API, resolving model on first use."""
    global _resolved_model
    if not API_KEY:
        raise GemmaError("no-key")
    candidates = [_resolved_model] if _resolved_model else MODEL_CANDIDATES
    last_err = "unknown"
    async with httpx.AsyncClient(timeout=90) as client:
        for model in candidates:
            resp = await client.post(
                f"{BASE_URL}/{model}:generateContent",
                headers={"x-goog-api-key": API_KEY},
                json={
                    "contents": contents,
                    "generationConfig": {"temperature": 0.4, "maxOutputTokens": max_tokens},
                },
            )
            if resp.status_code == 404:
                last_err = f"model {model} not found"
                continue
            if resp.status_code != 200:
                raise GemmaError(f"API {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            try:
                text = data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                raise GemmaError(f"unexpected response: {str(data)[:300]}")
            _resolved_model = model
            return text.strip()
    raise GemmaError(last_err)


def _build_chat_contents(message: str, history: list, context_docs: list) -> list:
    # Gemma models on this API don't support systemInstruction — fold the system
    # prompt and retrieved context into the first user turn instead.
    context = ""
    if context_docs:
        joined = "\n\n---\n\n".join(f"[{d['title']}]\n{d['text']}" for d in context_docs)
        context = f"\n\nজ্ঞানভান্ডার থেকে প্রাসঙ্গিক তথ্য:\n{joined}"
    contents = []
    first_user_prefix = SYSTEM_PROMPT + context + "\n\nকৃষকের প্রশ্ন নিচে শুরু হলো।\n\n"
    turns = history[-8:] + [{"role": "user", "text": message}]
    for i, turn in enumerate(turns):
        role = "user" if turn["role"] == "user" else "model"
        text = turn["text"]
        if i == 0:
            text = first_user_prefix + text if role == "user" else text
        contents.append({"role": role, "parts": [{"text": text}]})
    if contents and contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": first_user_prefix}]})
    return contents


# ---------------------------------------------------------------- demo mode

DEMO_NOTE = "⚠️ ডেমো মোড: Gemma API কী দেওয়া নেই, তাই এটি আগে থেকে লেখা নমুনা উত্তর। আসল উত্তর পেতে GEMMA_API_KEY সেট করুন।\n\n"

DEMO_ANSWERS = [
    (
        {"ধান", "ব্লাস্ট", "rice", "blast", "পাতা"},
        "**সমস্যা:** ধানের ব্লাস্ট রোগ (Rice Blast) হতে পারে।\n\n**লক্ষণ:** পাতায় চোখের মতো বাদামি দাগ, মাঝখানে ছাই রঙ।\n\n**করণীয়:**\n1. জমিতে পানি ধরে রাখুন, ইউরিয়া সার আপাতত বন্ধ করুন।\n2. ট্রাইসাইক্লাজল গ্রুপের ছত্রাকনাশক (যেমন ট্রুপার ৭৫ ডব্লিউপি) — ৮ গ্রাম/১০ লিটার পানি, ৭ দিন পরপর ২ বার স্প্রে।\n3. স্প্রের সময় মাস্ক ও গ্লাভস পরুন।\n\n**প্রতিরোধ:** প্রতিরোধী জাত (ব্রি ধান২৮ এর বদলে ব্রি ধান৮৯) ব্যবহার করুন।",
    ),
    (
        {"আলু", "potato", "মড়ক", "blight"},
        "**সমস্যা:** আলুর নাবি ধসা / লেট ব্লাইট (Late Blight) মনে হচ্ছে।\n\n**করণীয়:**\n1. আক্রান্ত গাছ তুলে পুড়িয়ে ফেলুন।\n2. ম্যানকোজেব ৮০ ডব্লিউপি — ২০ গ্রাম/১০ লিটার পানি, ৭ দিন পরপর স্প্রে।\n3. কুয়াশাচ্ছন্ন আবহাওয়ায় আগেভাগে প্রতিরোধমূলক স্প্রে দিন।\n\n**প্রতিরোধ:** সুস্থ বীজ আলু ব্যবহার করুন, জমিতে পানি জমতে দেবেন না।",
    ),
    (
        {"সার", "fertilizer", "ইউরিয়া", "মাত্রা"},
        "**ধানের জন্য সারের সাধারণ মাত্রা (প্রতি বিঘা/৩৩ শতক):**\n\n1. ইউরিয়া: ২৫–৩০ কেজি (৩ কিস্তিতে)\n2. টিএসপি: ১৩–১৫ কেজি (জমি তৈরির সময়)\n3. এমওপি: ১০–১২ কেজি\n4. জিপসাম: ৯–১০ কেজি\n\n⚠️ মাটি পরীক্ষা করে দিলে সবচেয়ে ভালো। উপজেলা কৃষি অফিসে বিনামূল্যে পরামর্শ পাবেন।",
    ),
]

DEMO_DEFAULT = (
    "আপনার প্রশ্নটি পেয়েছি। ডেমো মোডে আমি সীমিত কয়েকটি নমুনা উত্তর দিতে পারি — যেমন ধানের ব্লাস্ট রোগ, আলুর মড়ক, বা সারের মাত্রা নিয়ে জিজ্ঞেস করে দেখুন।\n\nআসল Gemma-চালিত উত্তর পেতে সার্ভারে `GEMMA_API_KEY` সেট করুন।"
)

DEMO_DIAGNOSIS = (
    "**ফসল:** ধান (নমুনা উত্তর)\n**সমস্যা:** ব্যাকটেরিয়াল লিফ ব্লাইট (Bacterial Leaf Blight)\n**নিশ্চয়তা:** মাঝারি\n**লক্ষণ:** পাতার কিনারা থেকে হলদে হয়ে শুকিয়ে যাচ্ছে।\n**করণীয়:**\n1. জমির পানি বের করে দিন, ২–৩ দিন শুকনো রাখুন।\n2. ইউরিয়া প্রয়োগ বন্ধ রাখুন; পটাশ (এমওপি) ৫ কেজি/বিঘা দিন।\n**প্রতিরোধ:** প্রতিরোধী জাত ব্যবহার করুন, সুষম সার দিন।"
)


def demo_answer(message: str) -> str:
    tokens = set(t.lower() for t in _TOKEN_RE.findall(message))
    best, best_hits = None, 0
    for keys, ans in DEMO_ANSWERS:
        hits = len(tokens & set(k.lower() for k in keys))
        if hits > best_hits:
            best, best_hits = ans, hits
    return DEMO_NOTE + (best or DEMO_DEFAULT)


# ---------------------------------------------------------------- API

app = FastAPI(title="KrishiBondhu")


class ChatTurn(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatTurn] = []


@app.get("/api/health")
async def health():
    return {
        "mode": "live" if API_KEY else "demo",
        "model": _resolved_model or MODEL_CANDIDATES[0],
        "docs": len(DOCS),
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        return JSONResponse({"error": "empty message"}, status_code=400)
    context_docs = retrieve(message)
    sources = [d["title"] for d in context_docs]
    if not API_KEY:
        return {"reply": demo_answer(message), "sources": sources, "mode": "demo"}
    try:
        history = [t.model_dump() for t in req.history]
        reply = await _generate(_build_chat_contents(message, history, context_docs))
        return {"reply": reply, "sources": sources, "mode": "live", "model": _resolved_model}
    except GemmaError as e:
        log.error("Gemma error: %s", e)
        return JSONResponse({"error": f"Gemma API ব্যর্থ হয়েছে: {e}"}, status_code=502)


@app.post("/api/diagnose")
async def diagnose(image: UploadFile = File(...), note: str = Form("")):
    raw = await image.read()
    if len(raw) > 8 * 1024 * 1024:
        return JSONResponse({"error": "ছবি খুব বড় (সর্বোচ্চ ৮ এমবি)"}, status_code=400)
    if not API_KEY:
        return {"reply": DEMO_NOTE + DEMO_DIAGNOSIS, "mode": "demo"}
    mime = image.content_type or "image/jpeg"
    prompt = DIAGNOSE_PROMPT
    if note.strip():
        prompt += f"\n\nকৃষকের অতিরিক্ত তথ্য: {note.strip()}"
    contents = [
        {
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime, "data": base64.b64encode(raw).decode()}},
            ],
        }
    ]
    try:
        reply = await _generate(contents)
        return {"reply": reply, "mode": "live", "model": _resolved_model}
    except GemmaError as e:
        log.error("Gemma error: %s", e)
        return JSONResponse({"error": f"Gemma API ব্যর্থ হয়েছে: {e}"}, status_code=502)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
