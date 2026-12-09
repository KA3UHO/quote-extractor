"""HTTP-интерфейс для демонстрации на GitHub Pages."""

import argparse
import base64
import io
import tempfile
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src import pipeline
from src.config import load_config
from src.render import render_highlight

MAX_BYTES = 20 * 1024 * 1024


def _page_previews(path, blocks, items):
    page_sizes = {block.page: block.page_size for block in blocks if block.page_size}
    boxes_by_page = {}
    for item in items:
        for page, box in item.bboxes:
            boxes_by_page.setdefault(page, set()).add(tuple(box))

    previews = []
    for page, boxes in sorted(boxes_by_page.items()):
        image = render_highlight(path, page, sorted(boxes), page_sizes.get(page))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82)
        previews.append({"page": page, "jpeg": base64.b64encode(buffer.getvalue()).decode("ascii")})
    return previews


def _suffix(data: bytes) -> str:
    types = {b"%PDF-": ".pdf", b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg"}
    for signature, suffix in types.items():
        if data.startswith(signature):
            return suffix
    raise HTTPException(415, "Загрузите PDF, PNG или JPEG.")


def create_app(cache_dir: Path, page: Path | None = None) -> FastAPI:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(overrides={
        "cache_dir": str(cache_dir),
        "retrieval": {"dense_model": "none", "use_dense": False},
        "llm": {"host": "http://127.0.0.1:11434", "num_predict": 512, "keep_alive": "30m"},
    })
    busy = Lock()
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["https://ka3uho.github.io"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @api.get("/")
    def home():
        return FileResponse(page) if page and page.is_file() else {"status": "ok"}

    @api.get("/health")
    def health():
        return {"status": "ok"}

    def run(path: Path, prompt: str):
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "Модель обрабатывает другой запрос. Попробуйте ещё раз через несколько секунд.")
        try:
            try:
                document = pipeline.index_document(path, cfg)
                items = pipeline.answer(document, prompt, cfg).results
                previews = _page_previews(path, document.blocks, items)
            except pipeline.BackendUnavailable as exc:
                raise HTTPException(503, "Модель временно недоступна.") from exc
            except (OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(422, "Не удалось обработать документ.") from exc
            return {"items": [item.model_dump() for item in items], "page_previews": previews}
        finally:
            busy.release()

    @api.post("/extract")
    def extract(file: UploadFile = File(...), prompt: str = Form(...)):
        prompt = prompt.strip()
        if not prompt or len(prompt) > 2000:
            raise HTTPException(422, "Введите запрос длиной до 2000 символов.")
        try:
            data = file.file.read(MAX_BYTES + 1)
        finally:
            file.file.close()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Размер файла не должен превышать 20 МБ.")
        suffix = _suffix(data)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / f"document{suffix}"
            path.write_bytes(data)
            return run(path, prompt)

    @api.post("/example")
    def example():
        fixture = Path(__file__).resolve().parents[1] / "eval" / "gold" / "docs" / "lease.pdf"
        if not fixture.is_file():
            raise HTTPException(404, "Учебный документ недоступен.")
        return run(fixture, "Что сказано про залог?")

    return api


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/demo"))
    parser.add_argument("--page", type=Path)
    args = parser.parse_args()
    uvicorn.run(create_app(args.cache_dir.resolve(), args.page), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
