import argparse
from pathlib import Path

import gradio as gr

from src import pipeline
from src.config import load_config
from src.embeddings import get_embedder
from src.render import render_highlight
from src.schemas import NotFound, ResultItem

FILE_TYPES = [".pdf", ".png", ".jpg", ".jpeg", ".heic"]
NOT_FOUND = NotFound().message
DPI = 150
APP_TITLE = "Цитаты из документов"


def _noop(*a, **k):
    return None


def _page_size(doc, page: int):
    return next((b.page_size for b in doc.blocks if b.page == page and b.page_size), None)


def _label(i: int, r: ResultItem) -> str:
    s = r.summary if len(r.summary) <= 60 else r.summary[:57] + "..."
    return f"{i}. стр. {r.page}: {s}"


def cards_markdown(results: list[ResultItem]) -> str:
    if not results:
        return f"### {NOT_FOUND}"
    parts = []
    for i, r in enumerate(results, 1):
        mark = "" if r.verified else "\n\n_цитата не найдена в тексте дословно_"
        quote = r.quote.replace("```", "'''")
        parts.append(f"### {i}. {r.summary}\n\n```text\n{quote}\n```\n\nСтраница {r.page}{mark}")
    return "\n\n---\n\n".join(parts)


def highlight_for(path, doc, r: ResultItem):
    boxes = [bb for p, bb in r.bboxes if p == r.page]
    return render_highlight(path, r.page, boxes, _page_size(doc, r.page), dpi=DPI)


def run_query(file_path, query: str, cfg: dict, progress=_noop, llm=None, embedder=None) -> dict:
    if not file_path:
        return {"markdown": "Загрузите файл", "choices": [], "image": None, "quote": "", "state": None}
    if not (query or "").strip():
        return {"markdown": "Введите, что извлечь", "choices": [], "image": None, "quote": "", "state": None}
    path = str(file_path)
    progress(0.05, desc="Чтение и индексация документа")
    doc = pipeline.index_document(path, cfg, embedder=embedder)
    progress(0.55, desc="Поиск")
    progress(0.7, desc="Ответ модели")
    trace = pipeline.answer(doc, query, cfg, llm=llm)
    progress(1.0, desc="Готово")
    results = trace.results
    if trace.not_found or not results:
        img = render_highlight(path, 1, [], _page_size(doc, 1), dpi=DPI)
        return {"markdown": f"### {NOT_FOUND}", "choices": [], "image": img, "quote": "", "state": None}
    choices = [_label(i, r) for i, r in enumerate(results, 1)]
    state = {"path": path, "results": [r.model_dump() for r in results], "choices": choices}
    return {"markdown": cards_markdown(results), "choices": choices, "image": highlight_for(path, doc, results[0]),
            "quote": results[0].quote, "state": state}


def select_item(choice: str, state: dict | None, cfg: dict, embedder=None):
    if not state or choice not in state["choices"]:
        return None, ""
    r = ResultItem.model_validate(state["results"][state["choices"].index(choice)])
    doc = pipeline.index_document(state["path"], cfg, embedder=embedder)
    return highlight_for(state["path"], doc, r), r.quote


def build_ui(cfg: dict, embedder=None) -> gr.Blocks:
    if embedder is None:
        embedder = get_embedder(cfg)
    with gr.Blocks(title=APP_TITLE) as ui:
        gr.Markdown(f"## {APP_TITLE}\nЗагрузите документ и напишите, какую цитату найти.")
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                file = gr.File(label="Документ (pdf, png, jpg, heic)", file_types=FILE_TYPES, type="filepath")
                query = gr.Textbox(label="Что извлечь", lines=3, placeholder="Например: размер залога и срок оплаты")
                btn = gr.Button("Найти", variant="primary")
                cards = gr.Markdown()
            with gr.Column(scale=1):
                pick = gr.Radio(label="Пункт", choices=[], interactive=True)
                quote = gr.Code(label="Цитата", language=None, interactive=False, buttons=["copy"], wrap_lines=True)
                page = gr.Image(label="Страница с подсветкой", type="pil", interactive=False)

        def on_search(f, q, progress=gr.Progress()):  # noqa: B008
            try:
                out = run_query(f, q, cfg, progress=progress, embedder=embedder)
            except pipeline.BackendUnavailable as e:
                raise gr.Error(str(e)) from e
            value = out["choices"][0] if out["choices"] else None
            return (out["markdown"], gr.update(choices=out["choices"], value=value), out["quote"],
                    out["image"], out["state"])

        def on_pick(choice, st):
            return select_item(choice, st, cfg, embedder=embedder)

        btn.click(on_search, [file, query], [cards, pick, quote, page, state])
        query.submit(on_search, [file, query], [cards, pick, quote, page, state])
        pick.input(on_pick, [pick, state], [page, quote])
    return ui


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="UI извлечения цитат")
    ap.add_argument("--config")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", default="false", choices=["true", "false"])
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config) if a.config else None)
    build_ui(cfg).launch(server_name=a.host, server_port=a.port, share=a.share == "true")


if __name__ == "__main__":
    main()
