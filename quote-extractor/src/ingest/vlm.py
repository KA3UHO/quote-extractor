import io
import logging
import re
from pathlib import Path

import pymupdf

from src.ingest.loader import IMAGE_EXT, page_count, page_image
from src.schemas import Block

log = logging.getLogger(__name__)

PROMPT = "Перепиши текст страницы дословно, без пояснений"
_OK = re.compile(r"[\w\s.,:;!?()\[\]«»\"'%№/+=*&@#$€₽<>|{}~^`\\-]|[–—…]", re.UNICODE)
GARBAGE_MAX = 0.4


def garbage_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 1.0
    bad = sum(1 for c in chars if c == "�" or not _OK.match(c) or c == "_")
    return bad / len(chars)


def needs_fallback(page_blocks: list[Block], cfg: dict) -> bool:
    if not page_blocks:
        return True
    if any(b.source == "text_layer" for b in page_blocks):
        return False
    threshold = cfg.get("vlm_fallback", {}).get("ocr_conf_threshold", 0.6)
    confs = [b.confidence for b in page_blocks if b.confidence is not None]
    if confs and sum(confs) / len(confs) < threshold:
        return True
    return garbage_ratio(" ".join(b.text for b in page_blocks)) > GARBAGE_MAX


def _page_size(path: Path, page_no: int, img) -> tuple[float, float]:
    if path.suffix.lower() in IMAGE_EXT:
        return float(img.width), float(img.height)
    with pymupdf.open(path) as doc:
        r = doc[page_no - 1].rect
        return float(r.width), float(r.height)


def vlm_page_blocks(path, page_no: int, vision, cfg: dict) -> list[Block]:
    path = Path(path)
    img = page_image(path, page_no, dpi=cfg.get("vlm_fallback", {}).get("dpi", 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    text = vision.transcribe(buf.getvalue(), PROMPT) or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    size = _page_size(path, page_no, img)
    bbox = (0.0, 0.0, size[0], size[1])
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [Block(id="", page=page_no, text=p, bbox=bbox, source="vlm", page_size=size) for p in paras]


def default_vision(cfg: dict):
    from src.llm import OllamaVision

    v = cfg.get("vlm_fallback", {})
    host = v.get("host") or cfg.get("llm", {}).get("host", "http://localhost:11434")
    return OllamaVision(v.get("model", "qwen2.5vl:3b"), host, v.get("timeout_s", 120))


def apply_vlm_fallback(path, blocks: list[Block], cfg: dict, vision=None) -> list[Block]:
    by_page: dict[int, list[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    out: list[Block] = []
    for p in range(1, page_count(path) + 1):
        page_blocks = by_page.get(p, [])
        if needs_fallback(page_blocks, cfg):
            vision = vision or default_vision(cfg)
            try:
                new = vlm_page_blocks(path, p, vision, cfg)
            except Exception as e:
                log.warning("vlm fallback failed on page %s: %s", p, e)
                new = []
            out.extend(new or page_blocks)
        else:
            out.extend(page_blocks)
    return out
