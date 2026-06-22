"""Ядро RAG: эмбеддинги + векторный поиск по смыслу.

Куски документа превращаем в «векторы смысла» (sentence-transformers, локально)
и храним в chromadb на диске. При вопросе ищем ближайшие по смыслу куски —
их потом отдаём Claude как контекст для ответа со ссылкой на страницу.

Все кэши и база — на диске D (в папке проекта), чтобы не засорять C.
"""

import os
from pathlib import Path

# Корень проекта (лежит на D). Кэш моделей HuggingFace кладём сюда — до импорта
# sentence-transformers, иначе модель скачается в C:\Users\...\.cache.
_BASE = Path(__file__).resolve().parent.parent
_MODELS_DIR = _BASE / "models"
_CHROMA_DIR = _BASE / "chroma_db"
os.environ.setdefault("HF_HOME", str(_BASE / ".hf_cache"))

import chromadb  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from core.pdf import Chunk  # noqa: E402

# Мультиязычная модель (вкл. русский). ~470 МБ, скачается один раз в _MODELS_DIR.
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# Сколько ближайших кусков отдаём Claude как контекст.
# Берём с запасом, чтобы нужная информация надёжнее попадала в контекст.
TOP_K = 6

_model: SentenceTransformer | None = None
_client: chromadb.ClientAPI | None = None


def _get_model() -> SentenceTransformer:
    """Ленивая загрузка модели эмбеддингов (один раз за процесс)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, cache_folder=str(_MODELS_DIR))
    return _model


def _get_client() -> chromadb.ClientAPI:
    """Ленивый постоянный клиент chromadb (база на диске D)."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(_CHROMA_DIR))
    return _client


def _collection_name(chat_id: int) -> str:
    # Имя коллекции: только буквы/цифры/._- ; минус у id групп заменяем.
    return f"chat_{str(chat_id).replace('-', 'm')}"


def _embed(texts: list[str]) -> list[list[float]]:
    """Превратить тексты в векторы. Блокирующая CPU-операция."""
    return _get_model().encode(texts, normalize_embeddings=True).tolist()


def index_document(chat_id: int, chunks: list[Chunk]) -> None:
    """Проиндексировать документ: эмбеддинги кусков → chromadb.

    Заменяет предыдущий документ этого чата (один чат — один документ).
    Блокирующая — вызывать через asyncio.to_thread.
    """
    client = _get_client()
    name = _collection_name(chat_id)

    # Сносим старый документ чата, если был.
    try:
        client.delete_collection(name)
    except Exception:
        pass

    collection = client.create_collection(name)
    embeddings = _embed([c.text for c in chunks])
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[{"page": c.page} for c in chunks],
    )


def has_document(chat_id: int) -> bool:
    """Есть ли проиндексированный документ для этого чата."""
    try:
        _get_client().get_collection(_collection_name(chat_id))
        return True
    except Exception:
        return False


def search(chat_id: int, question: str) -> list[Chunk]:
    """Найти куски, ближайшие по смыслу к вопросу.

    Блокирующая (эмбеддит вопрос) — вызывать через asyncio.to_thread.
    """
    collection = _get_client().get_collection(_collection_name(chat_id))
    q_emb = _embed([question])[0]
    res = collection.query(query_embeddings=[q_emb], n_results=TOP_K)

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    return [Chunk(text=d, page=int(m["page"])) for d, m in zip(docs, metas)]
