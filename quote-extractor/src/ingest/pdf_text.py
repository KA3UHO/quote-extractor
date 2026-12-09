import pymupdf

from src.schemas import Block


def has_text_layer(page: pymupdf.Page, min_chars: int = 20) -> bool:
    return sum(ch.isalnum() for ch in page.get_text("text")) >= min_chars


def extract_page_blocks(page: pymupdf.Page, page_no: int) -> list[Block]:
    size = (page.rect.width, page.rect.height)
    out = []
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        lines = ["".join(sp["text"] for sp in ln["spans"]) for ln in blk["lines"]]
        text = "\n".join(lines).strip()
        if not text:
            continue
        out.append(Block(id="", page=page_no, text=text, bbox=tuple(blk["bbox"]),
                         source="text_layer", page_size=size))
    return out
