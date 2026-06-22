"""Ядро: обёртка над Claude API.

Это отдельный модуль (не зависит от Telegram) — потом ту же функцию
переиспользуем в веб-виджете. На этапе 4 сюда добавим контекст из RAG:
ask() начнёт принимать найденные куски документа и отвечать по ним.
"""

import json

from anthropic import AsyncAnthropic
from langdetect import DetectorFactory, detect

from core.pdf import Chunk

# Детерминированное определение языка (иначе результат «прыгает»).
DetectorFactory.seed = 0

# Коды langdetect → название языка для инструкции Claude.
_LANG_NAMES = {
    "en": "English", "ru": "Russian", "uk": "Ukrainian", "de": "German",
    "fr": "French", "es": "Spanish", "it": "Italian", "pl": "Polish",
    "pt": "Portuguese", "nl": "Dutch", "tr": "Turkish", "zh-cn": "Chinese",
    "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
}


def _language_instruction(question: str) -> str:
    """Явная инструкция отвечать на языке вопроса (определяем его сами).

    Haiku плохо слушает абстрактное «на языке вопроса», когда документ на
    другом языке — поэтому называем конкретный язык.
    """
    try:
        name = _LANG_NAMES.get(detect(question))
    except Exception:
        name = None
    return f"\n\nWrite your entire answer in {name}." if name else ""

# Haiku 4.5 — дёшево ($1/$5 за млн токенов) и быстро для Q&A.
# Если ответы окажутся слабоваты — поменяй на "claude-sonnet-4-6".
MODEL = "claude-haiku-4-5"

_LANGUAGE_RULE = (
    "IMPORTANT: Always write your answer in the SAME language as the user's "
    "question. Detect the language of the question itself and reply in that "
    "language, regardless of what language any other text is in."
)

SYSTEM_PROMPT = (
    "You are a helpful assistant for a document Q&A bot. "
    "Answer clearly and concisely. If you don't know, say so honestly. "
    + _LANGUAGE_RULE
)

_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic:
    """Ленивая инициализация — чтобы .env успел загрузиться до создания клиента.

    Без api_key SDK сам берёт ANTHROPIC_API_KEY из окружения.
    """
    global _client
    if _client is None:
        _client = AsyncAnthropic()
    return _client


RAG_SYSTEM_PROMPT = (
    "You are a document Q&A assistant. Answer the user's question using ONLY the "
    "provided document fragments. Each fragment is labelled with its page number. "
    "Cite the page(s) you used, e.g. '(page 3)'. If the answer is not in the "
    "fragments, say you couldn't find it in the document. "
    "The document fragments may be in a different language than the question — "
    "that does not matter for your output language. " + _LANGUAGE_RULE
)


async def _complete(system: str, user: str) -> str:
    response = await _get_client().messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    # Собираем текст из всех текстовых блоков ответа.
    return "".join(block.text for block in response.content if block.type == "text")


async def ask(question: str) -> str:
    """Задать вопрос Claude напрямую (без документа)."""
    return await _complete(SYSTEM_PROMPT, question + _language_instruction(question))


async def ask_about_document(question: str, chunks: list[Chunk]) -> str:
    """Ответить на вопрос по найденным фрагментам документа, со ссылкой на страницы.

    Текстовый ответ — используется Telegram-ботом.
    """
    fragments = "\n\n".join(
        f"[page {c.page}]\n{c.text}" for c in chunks
    )
    # Инструкцию по языку кладём в самый конец — там модель слушает её сильнее.
    user = (
        f"Document fragments:\n\n{fragments}\n\n---\n"
        f"Question: {question}{_language_instruction(question)}"
    )
    return await _complete(RAG_SYSTEM_PROMPT, user)


# --- Структурированный ответ (для веб-виджета: ответ + цитаты для подсветки) ---

RAG_STRUCT_SYSTEM_PROMPT = (
    "You are a document Q&A assistant. Answer the user's question using ONLY the "
    "provided document fragments. Each fragment is labelled with its page number.\n"
    "Return a JSON object with two fields:\n"
    "- 'answer': the answer text. Cite page(s) inline, e.g. '(page 3)'. When you "
    "quote wording directly from the document, wrap that exact phrase in double "
    "quotation marks «» so it is clearly separated from your own words.\n"
    "- 'citations': a list of the exact VERBATIM quotes from the fragments that "
    "support your answer, each with its page number. Copy each quote character-for-"
    "character exactly as it appears in the fragment (same language as the document, "
    "do NOT translate or paraphrase it). Keep each quote short (one sentence or less).\n"
    "If the answer is not in the fragments, say so in 'answer' and return an empty "
    "'citations' list.\n"
    "The fragments may be in a different language than the question. " + _LANGUAGE_RULE
)

_CITATIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote": {"type": "string"},
                    "page": {"type": "integer"},
                },
                "required": ["quote", "page"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}


async def ask_about_document_structured(question: str, chunks: list[Chunk]) -> dict:
    """Ответ по документу со структурой: {answer: str, citations: [{quote, page}]}.

    Используется веб-виджетом: цитаты позволяют подсветить место в PDF.
    """
    fragments = "\n\n".join(f"[page {c.page}]\n{c.text}" for c in chunks)
    user = (
        f"Document fragments:\n\n{fragments}\n\n---\n"
        f"Question: {question}{_language_instruction(question)}"
    )
    response = await _get_client().messages.create(
        model=MODEL,
        max_tokens=1024,
        system=RAG_STRUCT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": _CITATIONS_SCHEMA}},
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    return {"answer": data.get("answer", ""), "citations": data.get("citations", [])}
