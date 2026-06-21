# Chat with your documents — AI RAG Assistant

Upload a PDF, ask questions in plain language, and get accurate answers **with a
citation to the exact source page**. Built on a Retrieval-Augmented Generation
(RAG) pipeline with a Claude LLM.

The same core powers **two front-ends**:
- 🤖 a **Telegram bot**
- 💬 an **embeddable web chat widget** ("AI chatbot for your website")

> Ask in any language — the assistant detects your question's language and
> replies in it, even when the document is written in another language.

---

## Demo

<!-- TODO: add a short demo video / GIF here -->
`docs/demo.mp4`

**Web widget** — a chat bubble you drop onto any website with one line:

```html
<script src="https://your-server.com/static/widget.js"></script>
```

---

## Features

- 📄 **PDF Q&A** — upload a document, ask anything about it
- 🔎 **Semantic search** — finds answers by *meaning*, not keywords (local embeddings)
- 📌 **Source citations** — every answer points to the page it came from
- 🌍 **Multilingual** — answers in the language of your question
- 🔌 **Two front-ends, one core** — Telegram bot + web widget share the same engine
- 💸 **Cheap to run** — embeddings run locally (free); only the final answer uses the LLM API

---

## How it works (RAG)

```
PDF ──▶ parse & split ──▶ embed chunks ──▶ store vectors (chromadb)
into chunks   (pypdf)     (local model)         │
(page-aware)                                     │
                                                 ▼
question ──▶ embed ──▶ find nearest chunks ──▶ Claude answers
                       (semantic search)        using only those
                                                chunks + page numbers
```

1. **Parse** the PDF into page-aware text chunks (`pypdf`).
2. **Embed** each chunk into a "meaning vector" with a local
   `sentence-transformers` model — no API cost.
3. **Store** vectors in a local `chromadb` database.
4. On a question: embed it, **retrieve** the most similar chunks, and pass only
   those to **Claude**, which writes the answer and cites the page.

The LLM never searches — it only composes the final answer from the retrieved
context. That keeps it accurate and cheap.

---

## Architecture

The RAG engine lives in `core/` and is **independent of any front-end**, so the
Telegram bot and the web widget are thin wrappers over the same logic.

```
core/                 ← shared RAG engine (no UI dependencies)
  pdf.py              ← PDF parsing + page-aware chunking
  rag.py              ← embeddings + chromadb vector search
  llm.py              ← Claude wrapper (answers + language detection)

bot/                  ← Telegram front-end (aiogram)
  main.py

web/                  ← Web front-end (FastAPI)
  server.py           ← REST API + session handling
  static/             ← embeddable widget (widget.js / widget.css) + demo page
```

Per-user isolation: each Telegram chat and each web visitor gets its own vector
collection, so documents never leak between users.

---

## Tech stack

| Layer            | Tool                                              |
|------------------|---------------------------------------------------|
| LLM              | Claude (Haiku 4.5 by default — swap in `core/llm.py`) |
| Embeddings       | `sentence-transformers` (multilingual, local)     |
| Vector store     | `chromadb` (local, on disk)                       |
| PDF parsing      | `pypdf`                                            |
| Telegram         | `aiogram`                                          |
| Web              | `FastAPI` + `uvicorn` + vanilla JS widget         |
| Language detect  | `langdetect`                                       |

---

## Setup

Requires Python 3.11+.

```bash
# 1. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure secrets
copy .env.example .env        # Windows  (cp on macOS/Linux)
# then edit .env and fill in:
#   TELEGRAM_BOT_TOKEN  — from @BotFather
#   ANTHROPIC_API_KEY   — from console.anthropic.com
```

On first run, the multilingual embedding model (~470 MB) is downloaded
automatically and cached locally.

## Run

**Telegram bot:**
```bash
python -m bot.main
```
Then message your bot on Telegram: send a PDF, then ask questions.

**Web widget:**
```bash
python -m web.server
```
Open <http://127.0.0.1:8000> — a demo page with the chat widget in the corner.

---

## Project status

A portfolio project demonstrating a production-shaped RAG pipeline. Built in
stages: Telegram echo bot → Claude integration → PDF parsing → full RAG with
citations → embeddable web widget.

**Possible next steps:** multi-document search, more file formats (DOCX, TXT),
cloud-hosted deployment, authentication & billing.
