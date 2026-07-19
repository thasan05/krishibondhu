# KrishiBondhu (কৃষিবন্ধু) — A Bangla AI Agronomist in Every Farmer's Pocket

**Subtitle:** Gemma 4-powered crop-disease diagnosis and farming advice in plain Bangla, grounded on a curated agronomy knowledge base.

*(Paste into the Kaggle Writeup editor. ~1,050 words — under the 1,500 limit. Attach the GitHub repo under Attachments → Project Links, and the demo video/hosted link under Attachments.)*

---

## The problem

Agriculture employs around 40% of Bangladesh's workforce, yet expert advice is scarce at the moment it matters most. The Department of Agricultural Extension fields roughly one officer per thousand-plus farm families, and outbreaks like rice blast or potato late blight can destroy a season in days — the correct treatment in the first 48 hours is often the difference between a harvest and a loss.

When a farmer sees brown spots on a rice leaf today, their realistic options are: ask a neighbor (folklore), ask the pesticide shop (conflict of interest — they sell the cure), or travel to the Upazila agriculture office (often a day's round trip). Generic chatbots fail this user: they answer in English or bookish Bangla, and — dangerously — they hallucinate pesticide names and dosages.

## Why it matters

A wrong dosage doesn't just waste money a smallholder doesn't have; over-spraying poisons soil and water, and under-spraying breeds resistant pests. Wrong advice at scale is a public-health problem. The bar for an agricultural assistant is therefore higher than for a general chatbot: it must speak the farmer's language, ground its dosages in vetted guidance, admit uncertainty, and know when to say "take this to the agriculture office."

## Our solution

**KrishiBondhu ("Farmer's Friend")** is a mobile-first web app with two interactions, both in plain, spoken-register Bangla:

1. **📷 Photo diagnosis.** The farmer photographs the sick crop with the in-app camera button. Gemma 4's vision capability returns a structured Bangla diagnosis: crop, disease (Bangla + English name), an explicit **confidence level**, visible symptoms, step-by-step treatment (organic/household remedies first, then chemicals with exact dosage and safety precautions), and prevention tips. Low confidence → the app tells the farmer to visit the Upazila agriculture office instead of guessing.

2. **💬 Grounded Q&A chat.** Multi-turn Bangla conversation ("বিঘা প্রতি ধানে কত সার লাগে?" — *how much fertilizer per bigha of rice?*). Before each call, a lightweight lexical retriever selects the most relevant documents from a curated Bangla knowledge base (rice, potato, jute, tomato, mango, soil & fertilizer — distilled from BRRI/DAE-style guidance) and injects them into the prompt. The UI shows which sources grounded each answer.

The UX is deliberately minimal for low-end phones and low digital literacy: one screen, big camera button, tap-to-ask quick-question chips, no login.

## How Gemma 4 is integrated

Gemma 4 is the **only LLM in the system** and does all the intelligence:

- **Multimodal diagnosis:** crop photos are sent as `inline_data` image parts to `gemma-4-27b-it` via the Google Generative Language API, with a structured Bangla output template enforced by the prompt.
- **Bangla instruction following:** a carefully engineered Bangla system persona ("কৃষিবন্ধু") sets rules — simple spoken Bangla, numbered steps, organic-before-chemical ordering, mandatory dosage + safety warnings, no banned pesticides, refer-to-DAE when unsure. Because Gemma endpoints don't accept `systemInstruction`, the persona and retrieved context are folded into the first user turn.
- **Grounded generation (RAG):** retrieval is plain lexical scoring (non-generative, permitted as a supporting technique), so Gemma answers dosage questions from vetted text rather than parametric memory — directly attacking the hallucinated-dosage failure mode.
- **Robustness:** a model-fallback chain (`gemma-4-27b-it` → `gemma-4-12b-it` → `gemma-3-27b-it`) resolves at first call, so the app degrades gracefully across API-key tiers.

## Technical implementation

- **Backend:** Python / FastAPI (~300 lines). Three endpoints: `/api/chat`, `/api/diagnose` (multipart image upload, 8 MB cap), `/api/health`. Gemma is called directly over REST with `httpx` — no LLM frameworks, so every token in and out is auditable.
- **Retrieval:** Unicode-aware tokenizer for Bangla script; documents scored by term frequency with title boosting; top-2 docs (trimmed) injected as context. Zero external services — works offline except for the Gemma call itself.
- **Frontend:** a single static HTML file, vanilla JS, no build step. Mobile-first layout, Noto Sans Bengali, chat bubbles with a lightweight Markdown renderer, camera capture via `<input capture="environment">`.
- **Honest demo mode:** with no API key the app serves clearly labeled (⚠️ ডেমো মোড) canned samples, so judges can explore the UX even without credentials — it never pretends canned text is live AI.

## Challenges

1. **Hallucinated dosages** were the deal-breaker risk. Solution: RAG over a curated corpus plus prompt rules that force dosage + precaution formatting and an explicit confidence field. In testing, grounded answers quote knowledge-base dosages instead of inventing them.
2. **No `systemInstruction` on Gemma endpoints.** We fold persona + context into the first user turn and carefully reconstruct it on every request while keeping multi-turn history intact.
3. **Bangla retrieval** — off-the-shelf tokenizers mangle Bangla script and inflections ("ধান" vs "ধানের"). A Unicode-range tokenizer with frequency scoring proved simple and effective at this corpus size, and adds zero latency.
4. **Farmer-grade UX** — every extra tap loses users. We cut the interface to one screen: chips for the five most common questions, one camera button, answers in short numbered steps.

## Real-world impact

- **Immediate:** 24/7 first-line diagnosis in the farmer's own language, referring hard cases to DAE — augmenting, not replacing, extension officers.
- **Economic:** correct early treatment of blast/late blight protects smallholder income; organic-first advice cuts unnecessary pesticide spend.
- **Scalable:** the knowledge base is plain Markdown — DAE or BRRI agronomists could expand it to 50+ crops without touching code. On-device Gemma variants could later remove the network dependency entirely for offline village use.

## Future work

Voice input/output for non-literate farmers (Bangla ASR/TTS around Gemma), offline on-device inference with quantized Gemma, weather-API integration for spray-timing advice, and a DAE partnership to certify the knowledge base.

## Links

- **Public code repository:** (attach GitHub link)
- **Demo:** (attach hosted link or video)
