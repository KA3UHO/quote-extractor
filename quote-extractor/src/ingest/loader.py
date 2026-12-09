import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from src.cache import config_key, doc_cache_dir
from src.ingest import ocr as ocr_mod
from src.ingest import pdf_text
from src.ingest.normalize import normalize_text, remove_running_headers
from src.ingest.preprocess import invert_bbox, preprocess
from src.schemas import Block

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}


def _open_image(path: Path) -> Image.Image:
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            import pillow_heif
        except ImportError as e:
            raise RuntimeError("для HEIC нужен pillow-heif: pip install pillow-heif") from e
        pillow_heif.register_heif_opener()
    img = Image.open(path)
    img.load()
    return img.convert("RGB")


def _ocr_blocks(img: np.ndarray, page_no: int, cfg: dict, scale: float, size) -> list[Block]:
    proc, m = preprocess(img, cfg)
    engine = ocr_mod.get_ocr_engine(cfg)
    out = []
    for box in engine.ocr_image(proc):
        x0, y0, x1, y1 = invert_bbox(box.bbox, m)
        w, h = img.shape[1], img.shape[0]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        out.append(Block(id="", page=page_no, text=box.text, bbox=(x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                         source="ocr", confidence=box.conf, page_size=size))
    return out


def _extract(path: Path, cfg: dict) -> list[Block]:
    ocfg = cfg.get("ocr", {})
    if path.suffix.lower() in IMAGE_EXT:
        img = _open_image(path)
        return _ocr_blocks(np.asarray(img), 1, cfg, 1.0, (float(img.width), float(img.height)))
    dpi = ocfg.get("dpi", 250)
    blocks = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, 1):
            if pdf_text.has_text_layer(page, ocfg.get("min_text_chars", 20)):
                blocks += pdf_text.extract_page_blocks(page, i)
                continue
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
            blocks += _ocr_blocks(arr, i, cfg, 72 / dpi, (page.rect.width, page.rect.height))
    return blocks


def _cache_file(path: Path, cfg: dict) -> Path:
    o = cfg.get("ocr", {})
    v = cfg.get("vlm_fallback", {})
    vlm = (v.get("model"), v.get("ocr_conf_threshold")) if v.get("enabled") else None
    key = config_key(o.get("engine"), o.get("langs"), o.get("dpi"), o.get("preprocess"), o.get("min_text_chars"), vlm)
    return doc_cache_dir(path, cfg) / f"blocks_{key}.json"


def load(path, cfg: dict, vision=None) -> list[Block]:
    path = Path(path)
    cache = _cache_file(path, cfg)
    if cache.exists():
        return [Block.model_validate(b) for b in json.loads(cache.read_text(encoding="utf-8"))]
    raw = _extract(path, cfg)
    if cfg.get("vlm_fallback", {}).get("enabled"):
        from src.ingest.vlm import apply_vlm_fallback

        raw = apply_vlm_fallback(path, raw, cfg, vision)
    blocks = []
    for b in raw:
        text = normalize_text(b.text)
        if text:
            blocks.append(b.model_copy(update={"text": text}))
    blocks = remove_running_headers(blocks)
    counters: dict[int, int] = {}
    for idx, b in enumerate(blocks):
        n = counters.get(b.page, 0)
        counters[b.page] = n + 1
        blocks[idx] = b.model_copy(update={"id": f"p{b.page}_b{n}"})
    cache.write_text(json.dumps([b.model_dump() for b in blocks], ensure_ascii=False), encoding="utf-8")
    return blocks


def page_count(path) -> int:
    path = Path(path)
    if path.suffix.lower() in IMAGE_EXT:
        return 1
    with pymupdf.open(path) as doc:
        return doc.page_count


def page_image(path, page_no: int, dpi: int = 150) -> Image.Image:
    path = Path(path)
    if path.suffix.lower() in IMAGE_EXT:
        return _open_image(path)
    with pymupdf.open(path) as doc:
        pix = doc[page_no - 1].get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def ocr_mean_confidence(blocks: list[Block], page: int) -> float | None:
    confs = [b.confidence for b in blocks if b.page == page and b.source == "ocr" and b.confidence is not None]
    return sum(confs) / len(confs) if confs else None
