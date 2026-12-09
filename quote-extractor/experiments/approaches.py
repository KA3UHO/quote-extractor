import io
import time
from pathlib import Path

from src import resolver
from src.ingest import loader
from src.ingest import ocr as ocr_mod
from src.llm import OllamaVision, extract_json, get_llm, sentences, stems
from src.pipeline import Trace, _call_extract
from src.schemas import ModelItem, ModelOutput, ResultItem

VLM_ANSWER_PROMPT = """Это страница документа. Запрос пользователя: {query}
Если на странице есть ответ, верни JSON: {{"found": true, "summary": "краткий вывод", "quote": "дословная цитата со страницы, символ в символ", "page": {page}}}.
Если ответа нет, верни {{"found": false}}. Только JSON."""

VLM_TRANSCRIBE_PROMPT = "Перепиши весь текст страницы дословно, без пояснений и без форматирования."


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _bind(vision, path, page: int) -> None:
    if hasattr(vision, "bind"):
        vision.bind(path, page)


def get_vision(cfg: dict):
    v = cfg.get("vlm_fallback", {})
    return OllamaVision(v.get("model", "qwen2.5vl:3b"), cfg.get("llm", {}).get("host", "http://localhost:11434"),
                        timeout=cfg.get("llm", {}).get("timeout_s", 60) * 2)


class FakeVision:
    name = "fake-vision"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.text = ""

    def bind(self, path, page: int) -> None:
        path = Path(path)
        if path.suffix.lower() not in loader.IMAGE_EXT:
            import pymupdf

            with pymupdf.open(path) as doc:
                txt = doc[page - 1].get_text("text")
            if txt.strip():
                self.text = txt
                return
        import numpy as np

        img = np.asarray(loader.page_image(path, page, dpi=self.cfg.get("ocr", {}).get("dpi", 250)).convert("L"))
        self.text = "\n".join(b.text for b in ocr_mod.TesseractOCR(self.cfg).ocr_image(img))

    def transcribe(self, image_png: bytes, prompt: str) -> str:
        if not prompt.startswith("Это страница"):
            import numpy as np
            from PIL import Image

            img = np.asarray(Image.open(io.BytesIO(image_png)).convert("L"))
            return "\n".join(b.text for b in ocr_mod.TesseractOCR(self.cfg).ocr_image(img))
        query = prompt.split("Запрос пользователя:", 1)[1].split("\n", 1)[0]
        q = stems(query)
        best = None
        for s, e in sentences(self.text):
            sent = self.text[s:e].strip()
            score = len(q & stems(sent)) / len(q) if q else 0
            if score >= 0.5 and (best is None or score > best[0]):
                best = (score, sent)
        if best is None:
            return '{"found": false}'
        import json

        return json.dumps({"found": True, "summary": best[1][:200], "quote": best[1]}, ensure_ascii=False)


def _page_size(doc, page: int) -> tuple[float, float]:
    for b in doc.blocks:
        if b.page == page and b.page_size:
            return b.page_size
    img = loader.page_image(doc.path, page, dpi=72)
    return float(img.width), float(img.height)


def _locate(quote: str, page: int, doc) -> tuple[list, list[str]]:
    qn = resolver.normalize_ws(quote)
    q = stems(quote)
    hits = []
    for b in doc.blocks:
        if b.page != page:
            continue
        bn = resolver.normalize_ws(b.text)
        if bn and (bn in qn or qn in bn or (q and len(q & stems(b.text)) / len(q) >= 0.5)):
            hits.append(b)
    if not hits:
        w, h = _page_size(doc, page)
        return [(page, (0.0, 0.0, w, h))], []
    ids = {b.id for b in hits}
    cids = [c.id for c in doc.chunks if ids & set(c.block_ids)]
    return [(b.page, tuple(b.bbox)) for b in hits], cids


def vlm_direct_answer(doc, prompt: str, cfg: dict, vision=None) -> Trace:
    vision = vision or get_vision(cfg)
    t0 = time.perf_counter()
    doc_norm = resolver.normalize_ws(doc.doc_text)
    results, items = [], []
    for page in range(1, loader.page_count(doc.path) + 1):
        _bind(vision, doc.path, page)
        png = _png(loader.page_image(doc.path, page))
        raw = vision.transcribe(png, VLM_ANSWER_PROMPT.format(query=prompt, page=page))
        try:
            data = extract_json(raw)
        except ValueError:
            continue
        quote = str(data.get("quote") or "").strip()
        if not data.get("found") or not quote:
            continue
        bboxes, cids = _locate(quote, page, doc)
        summary = str(data.get("summary") or "")
        items.append(ModelItem(summary=summary, chunk_ids=cids, quote=quote))
        results.append(ResultItem(summary=summary, quote=quote, page=page, bboxes=bboxes, chunk_ids=cids,
                                  verified=bool(resolver.normalize_ws(quote)) and resolver.normalize_ws(quote) in doc_norm))
    dt = time.perf_counter() - t0
    return Trace(results=results, not_found=not results, retrieved=[], model_output=ModelOutput(items=items),
                 timings={"retrieval": 0.0, "llm": dt, "resolve": 0.0, "total": dt})


def full_context_answer(doc, prompt: str, cfg: dict, llm=None) -> Trace:
    llm = llm or get_llm(cfg)
    t0 = time.perf_counter()
    out = _call_extract(prompt, list(doc.chunks), llm, cfg)
    t1 = time.perf_counter()
    results = resolver.resolve_all(out, doc.chunks, doc.blocks, cfg, query=prompt)
    t2 = time.perf_counter()
    return Trace(results=results, not_found=not results, retrieved=list(doc.chunks), model_output=out,
                 timings={"retrieval": 0.0, "llm": t1 - t0, "resolve": t2 - t1, "total": t2 - t0})


class VlmOCR:
    def __init__(self, cfg: dict, vision, fallback_engine=None, threshold: float | None = None):
        self.cfg = cfg
        self.vision = vision
        self.fallback = fallback_engine
        self.threshold = threshold

    def ocr_image(self, img) -> list[ocr_mod.OcrBox]:
        if self.fallback is not None:
            boxes = self.fallback.ocr_image(img)
            conf = sum(b.conf for b in boxes) / len(boxes) if boxes else 0.0
            if boxes and conf >= (self.threshold or 0.0):
                return boxes
        from PIL import Image

        text = self.vision.transcribe(_png(Image.fromarray(img)), VLM_TRANSCRIBE_PROMPT).strip()
        if not text:
            return []
        h, w = img.shape[0], img.shape[1]
        return [ocr_mod.OcrBox(text=text, bbox=(0.0, 0.0, float(w), float(h)), conf=1.0)]


def vlm_ocr_factory(vision, fallback: bool):
    orig = ocr_mod.get_ocr_engine

    def factory(cfg: dict):
        if fallback:
            thr = cfg.get("vlm_fallback", {}).get("ocr_conf_threshold", 0.6)
            return VlmOCR(cfg, vision, orig(cfg), thr)
        return VlmOCR(cfg, vision)

    return factory

