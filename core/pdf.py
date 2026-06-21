"""Ядро: парсинг PDF и нарезка на куски (chunks).

Режем текст на куски с привязкой к номеру страницы — это нужно, чтобы на
этапе 4 давать ссылку на источник («ответ со страницы 5»).

Пока без эмбеддингов и векторного поиска — только разбор. Поиск по смыслу
добавим на этапе 4 (sentence-transformers + chromadb).
"""

import io
from dataclasses import dataclass

from pypdf import PdfReader

# Размер куска и нахлёст в символах. Нахлёст нужен, чтобы мысль на стыке
# кусков не терялась. Значения подберём точнее на этапе 4 по качеству ответов.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    """Кусок текста с номером страницы-источника (страницы с 1)."""

    text: str
    page: int


def _split_page(text: str, page: int) -> list[Chunk]:
    """Режет текст одной страницы на куски с нахлёстом."""
    text = " ".join(text.split())  # схлопываем пробелы/переносы
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    step = CHUNK_SIZE - CHUNK_OVERLAP
    while start < len(text):
        chunks.append(Chunk(text=text[start : start + CHUNK_SIZE], page=page))
        start += step
    return chunks


def extract_chunks(data: bytes) -> list[Chunk]:
    """Разобрать PDF (байты) на куски с привязкой к страницам."""
    reader = PdfReader(io.BytesIO(data))
    chunks: list[Chunk] = []
    for i, page in enumerate(reader.pages, start=1):
        chunks.extend(_split_page(page.extract_text() or "", page=i))
    return chunks
