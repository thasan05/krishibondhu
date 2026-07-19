# Demo Video Script (max 3 minutes)

Record screen (phone-sized browser window) + voiceover. OBS Studio or any screen recorder.
Set `GEMMA_API_KEY` first so the app runs LIVE, not demo mode.

## 0:00–0:25 — The problem (slide or B-roll)
> "Forty percent of Bangladesh works in agriculture, but there's roughly one extension officer per thousand farm families. When rice blast hits, a farmer has 48 hours to act — and nobody to ask. Meet KrishiBondhu: a Bangla AI agronomist powered by Gemma 4."

## 0:25–1:10 — Photo diagnosis (the wow moment)
- Open app on phone-sized window. Point out the one-screen UI.
- Tap 📷, upload a diseased rice-leaf photo (grab a rice blast / late blight image beforehand).
- While it thinks: "The photo goes straight to Gemma 4's vision model."
- Read out the structured result: crop, disease, confidence, organic remedy first, then chemical with exact dosage and safety warning.
> "Notice: confidence level, organic option first, exact dosage, and a safety warning. If Gemma isn't sure, it says go to the agriculture office — it never guesses."

## 1:10–1:55 — Grounded chat
- Tap chip "বিঘা প্রতি ধানে কত সার লাগে?"
- Show answer + the 📚 sources line.
> "This answer isn't from the model's imagination. A Bangla-aware retriever grounds Gemma on a curated agronomy knowledge base — see the sources right under the answer. That kills the hallucinated-dosage problem that makes generic chatbots dangerous for farmers."
- Ask a follow-up in Bangla to show multi-turn memory.

## 1:55–2:30 — Under the hood (architecture slide)
> "The stack is deliberately simple: a single FastAPI backend, a static HTML frontend, and Gemma 4 as the ONLY LLM — called directly over REST. Bangla persona and retrieved context are folded into the prompt. A fallback chain keeps it running across model tiers. The knowledge base is plain Markdown — agronomists can extend it without writing code."

## 2:30–3:00 — Impact + close
> "KrishiBondhu puts a patient, honest agronomist in every farmer's pocket — in their own language. Next: voice for non-literate farmers and on-device Gemma for offline villages. Built with Gemma 4, for the people who feed Bangladesh. ধন্যবাদ।"

## Checklist before recording
- [ ] GEMMA_API_KEY set (pill shows 🟢 লাইভ)
- [ ] 1–2 diseased crop photos downloaded (rice blast, potato late blight)
- [ ] Browser window at phone aspect ratio (~390×844)
- [ ] Mic test; keep under 3:00
