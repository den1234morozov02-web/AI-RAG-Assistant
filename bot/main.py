"""Этап 1 — бот-«эхо».

Цель этапа: убедиться, что окружение и Telegram-токен работают.
Бот повторяет любое присланное текстовое сообщение. На /start — приветствие.

Дальше (этап 2+) сюда подключим Claude и RAG-ядро из core/.
"""

import asyncio
import logging
import os

from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)

dp = Dispatcher()


@dp.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот-портфолио для работы с документами.\n"
        "Пока я умею только повторять твои сообщения (этап 1).\n"
        "Скоро научусь отвечать по смыслу на вопросы по PDF."
    )


@dp.message()
async def echo(message: Message) -> None:
    if message.text:
        await message.answer(message.text)
    else:
        await message.answer("Пока я понимаю только текст.")


async def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN не задан. "
            "Скопируй .env.example в .env и вставь токен от @BotFather."
        )

    bot = Bot(token=token)
    logging.info("Бот запущен. Останови через Ctrl+C.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logging.info("Бот остановлен.")
