"""Этап 6 (stretch) — веб-виджет.

FastAPI-бэкенд для чат-виджета «AI chatbot for your website». Использует то же
ядро core/ (pdf → rag → llm), что и Telegram-бот. Обёртка другая — логика общая.

Сессия посетителя хранится в cookie (uuid) и играет роль chat_id: документы
разных посетителей изолированы, как и в боте.

Запуск:  .venv\\Scripts\\python.exe -m web.server
Открыть: http://127.0.0.1:8000
"""

import asyncio
import uuid
from pathlib import Path

from dotenv import load_dotenv

# .env до импорта ядра, чтобы ANTHROPIC_API_KEY был в окружении.
load_dotenv()

from fastapi import FastAPI, Request, Response, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from core import llm, pdf, rag  # noqa: E402

MAX_PDF_BYTES = 20 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Загруженные PDF храним на диске (нужно для вьюера с подсветкой цитат).
UPLOADS_DIR = Path(__file__).resolve().parent / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)


def _pdf_path(sid: str) -> Path:
    # sid — hex из uuid (без спецсимволов), безопасно как имя файла.
    return UPLOADS_DIR / f"{sid}.pdf"

app = FastAPI(title="RAG document chatbot")

# CORS — чтобы виджет можно было встроить на чужой сайт (другой домен).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _read_sid(request: Request) -> tuple[str, bool]:
    """ID сессии из cookie. Возвращает (sid, нужно_ли_ставить_cookie)."""
    sid = request.cookies.get("sid")
    if sid:
        return sid, False
    return uuid.uuid4().hex, True


def _set_sid(response: Response, sid: str) -> None:
    response.set_cookie("sid", sid, httponly=True, samesite="lax", max_age=30 * 86400)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> Response:
    sid, is_new = _read_sid(request)
    response = HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    if is_new:
        _set_sid(response, sid)
    return response


@app.post("/api/upload")
async def upload(request: Request, file: UploadFile) -> Response:
    sid, is_new = _read_sid(request)

    name = (file.filename or "").lower()
    if file.content_type != "application/pdf" and not name.endswith(".pdf"):
        return JSONResponse({"ok": False, "error": "Нужен PDF-файл."}, status_code=400)

    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        return JSONResponse({"ok": False, "error": "Файл больше 20 МБ."}, status_code=400)

    chunks = pdf.extract_chunks(data)
    if not chunks:
        return JSONResponse(
            {"ok": False, "error": "В PDF не нашлось текста (возможно, это скан)."},
            status_code=400,
        )

    await asyncio.to_thread(rag.index_document, sid, chunks)
    # Сохраняем сам PDF — вьюер откроет его и подсветит цитату.
    _pdf_path(sid).write_bytes(data)

    response = JSONResponse(
        {"ok": True, "filename": file.filename, "pages": chunks[-1].page, "chunks": len(chunks)}
    )
    if is_new:
        _set_sid(response, sid)
    return response


@app.post("/api/ask")
async def ask(request: Request) -> Response:
    sid, is_new = _read_sid(request)

    body = await request.json()
    question = (body.get("question") or "").strip()
    if not question:
        return JSONResponse({"ok": False, "error": "Пустой вопрос."}, status_code=400)

    if rag.has_document(sid):
        chunks = await asyncio.to_thread(rag.search, sid, question)
        result = await llm.ask_about_document_structured(question, chunks)
        payload = {"ok": True, "answer": result["answer"], "citations": result["citations"]}
    else:
        answer = await llm.ask(question)
        payload = {"ok": True, "answer": answer, "citations": []}

    response = JSONResponse(payload)
    if is_new:
        _set_sid(response, sid)
    return response


@app.get("/api/pdf")
async def get_pdf(request: Request) -> Response:
    """Отдать PDF текущей сессии.

    content_disposition_type="inline" — чтобы браузер ОТКРЫЛ файл во встроенном
    PDF-вьюере (и применил #page=N), а не скачал его.
    """
    sid, _ = _read_sid(request)
    path = _pdf_path(sid)
    if not path.exists():
        return JSONResponse({"error": "No document for this session."}, status_code=404)
    return FileResponse(
        path,
        media_type="application/pdf",
        filename="document.pdf",
        content_disposition_type="inline",
    )


# Статика виджета (widget.js, widget.css).

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
