"""Этап 4 — RAG: ответ по смыслу со ссылкой на страницу.

Бот принимает PDF, режет на куски (core/pdf.py), индексирует в chromadb через
эмбеддинги (core/rag.py). На вопрос ищет ближайшие по смыслу куски и отдаёт их
Claude (core/llm.py), который отвечает по документу и указывает страницы.

База и кэш модели — на диске D (см. core/rag.py).
"""

import asyncio
import io
import logging
import os

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

# .env грузим до импорта core.llm, чтобы ключ был в окружении.
load_dotenv()

from core import llm, pdf, rag  # noqa: E402

logging.basicConfig(level=logging.INFO)

# Лимит Telegram на скачивание файла ботом — 20 МБ.
MAX_PDF_BYTES = 20 * 1024 * 1024

dp = Dispatcher()


@dp.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот-портфолио для работы с документами.\n\n"
        "📄 Пришли мне PDF — я его разберу и проиндексирую.\n"
        "❓ Потом задай вопрос — отвечу по смыслу и укажу страницу-источник.\n\n"
        "Без загруженного документа отвечаю как обычный чат через Claude."
    )


@dp.message(F.document)
async def on_document(message: Message) -> None:
    doc = message.document
    is_pdf = (doc.mime_type == "application/pdf") or (
        doc.file_name or ""
    ).lower().endswith(".pdf")
    if not is_pdf:
        await message.answer("Это не PDF. Пришли файл в формате PDF.")
        return

    if doc.file_size and doc.file_size > MAX_PDF_BYTES:
        await message.answer("Файл больше 20 МБ — Telegram не даёт боту его скачать.")
        return

    await message.bot.send_chat_action(message.chat.id, "typing")
    try:
        buf = io.BytesIO()
        await message.bot.download(doc, destination=buf)
        chunks = pdf.extract_chunks(buf.getvalue())
    except Exception as e:
        logging.exception("Ошибка при разборе PDF")
        await message.answer(f"Не смог разобрать PDF: {e}")
        return

    if not chunks:
        await message.answer(
            "В PDF не нашлось текста. Возможно, это скан (картинки) — "
            "распознавание текста пока не поддерживается."
        )
        return

    # Индексация (эмбеддинги) — блокирующая CPU-операция, уводим в поток.
    await message.answer("Индексирую документ, это займёт несколько секунд…")
    try:
        await asyncio.to_thread(rag.index_document, message.chat.id, chunks)
    except Exception as e:
        logging.exception("Ошибка при индексации")
        await message.answer(f"Не смог проиндексировать документ: {e}")
        return

    pages = chunks[-1].page
    await message.answer(
        f"Готово! «{doc.file_name}»: {pages} стр., {len(chunks)} кусков.\n"
        "Теперь задай вопрос — отвечу по документу со ссылкой на страницу."
    )


@dp.message()
async def answer(message: Message) -> None:
    if not message.text:
        await message.answer("Пока я понимаю только текст.")
        return

    await message.bot.send_chat_action(message.chat.id, "typing")
    try:
        if rag.has_document(message.chat.id):
            # Есть документ — отвечаем по смыслу с привязкой к страницам.
            chunks = await asyncio.to_thread(rag.search, message.chat.id, message.text)
            reply = await llm.ask_about_document(message.text, chunks)
        else:
            # Документа нет — обычный чат через Claude.
            reply = await llm.ask(message.text)
        await message.answer(reply or "Claude вернул пустой ответ.")
    except Exception as e:
        logging.exception("Ошибка при ответе")
        await message.answer(f"Упс, ошибка: {e}")


async def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN не задан. "
            "Скопируй .env.example в .env и вставь токен от @BotFather."
        )

    bot = Bot(token=token)

    # Описание бота показывается в пустом чате (до /start) и видно ДАЖЕ когда
    # бот офлайн — Telegram хранит его у себя. Предупреждаем, что бот не 24/7.
    await bot.set_my_description(
        "📄 Send a PDF and ask questions about it — answers cite the source page.\n\n"
        "⚠️ Demo bot: runs only while the author has it switched on. "
        "If it doesn't reply, it's currently offline — try again later."
    )
    await bot.set_my_short_description(
        "AI document assistant (demo). May be offline outside demo hours."
    )

    logging.info("Бот запущен. Останови через Ctrl+C.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logging.info("Бот остановлен.")
