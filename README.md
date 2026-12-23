# 🌾 KrishiBondhu (কৃষিবন্ধু)

**A Bangla AI agronomist for Bangladeshi farmers, powered by Gemma 4.**

Farmers photograph a sick crop or ask a question in plain Bangla; KrishiBondhu diagnoses the disease and gives step-by-step, dosage-level treatment advice — organic remedies first, chemicals with safety warnings second. Chat answers are grounded on a small Bangla agricultural knowledge base; photo diagnosis is not, so its doses come from the model.

Built for the **Build with Gemma: ML, AI, Deep Learning & NLP Community Hackathon** (Kaggle).

## Why

- ~40% of Bangladesh's workforce farms, but there is roughly **one government agricultural extension officer per ~1,000+ farm families**.
- Crop-disease outbreaks (rice blast, potato late blight) can wipe out a season in days; correct treatment in the first 48 hours is decisive.
- Existing chatbots answer in English or bookish Bangla and hallucinate pesticide dosages. KrishiBondhu answers in **plain farmer's Bangla**, gives the model a small written knowledge base for chat questions, and tells it to refer uncertain cases to the local Upazila agriculture office. No agronomist has certified the knowledge base yet.

## Features

| Feature | How |
|---|---|
| 📷 Photo diagnosis | Crop photo → Gemma 4 vision → structured Bangla diagnosis (crop, disease, confidence, symptoms, treatment, prevention) |
| 💬 Bangla Q&A chat | Multi-turn chat with Gemma 4, farming-advisor persona |
| 📚 Grounded answers (RAG-lite) | Lexical retrieval over curated Bangla crop docs (rice, potato, jute, tomato, mango, soil/fertilizer) injected into the prompt; sources shown in UI |
| 🧑‍🌾 Farmer-first UX | Mobile-first, quick-question chips, big camera button, works on low-end phones |
| 🟡 Honest demo mode | Without an API key the app serves clearly-labeled canned samples — it never fakes live AI |

## Gemma 4 integration

- Gemma 4 is the **only LLM** in the system (hackathon rule #2). Retrieval is plain lexical scoring — non-generative, allowed as a supporting technique.
- Called via the Google Generative Language API (`gemma-4-31b-it`, falls back to `gemma-4-26b-a4b-it` if unavailable on your key).
- System persona + retrieved context are folded into the first user turn.
- Vision: photos sent as `inline_data` parts for multimodal diagnosis.

## Architecture

```
Browser (static/index.html — vanilla JS, mobile-first Bangla UI)
   │  /api/chat  /api/diagnose  /api/health
   ▼
FastAPI (app.py)
   ├── retrieve()  — lexical RAG over knowledge/*.md (6 curated Bangla crop docs)
   └── _generate() — Gemma 4 via Generative Language API (httpx, model fallback chain)
```

## Run it

```bash
pip install -r requirements.txt

# Get a free key at https://aistudio.google.com/apikey
export GEMMA_API_KEY=your-key        # PowerShell: $env:GEMMA_API_KEY="your-key"

python app.py                        # serves http://127.0.0.1:8765
```

No key? It still runs in **demo mode** (labeled sample answers) so the UI can be explored offline.

## Project layout

```
app.py               FastAPI backend + Gemma client + retrieval
static/index.html    single-file frontend (no build step)
knowledge/*.md       curated Bangla agronomy docs (BRRI/DAE-style guidance)
docs/                Kaggle writeup + demo video script
evaluation/          compares models on labelled crop photos (separate from the app)
test_app.py          tests with a stand-in for Gemma: python -m unittest test_app
requirements.txt     fastapi, uvicorn, httpx, python-multipart
```

## Safety

- Cheap/organic remedies suggested before chemicals; dosages and protective-gear warnings included.
- Model instructed to never recommend banned pesticides and to refer low-confidence cases to the Upazila agriculture office (DAE).
- Demo mode is always clearly labeled — no fake AI output.

## Team

Built by Tanvir Hasan (American International University-Bangladesh) for the Build with Gemma Community Hackathon, 2026.
