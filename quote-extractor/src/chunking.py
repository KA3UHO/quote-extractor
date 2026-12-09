import re

from src.schemas import Block, Chunk

_SENT_END = re.compile(r"(?<=[.!?…;])\s+")


def _words(text: str) -> int:
    return len(text.split())


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def _split_block(block: Block, max_words: int) -> list[str]:
    text = block.text
    spans = _sentence_spans(text)
    pieces, cur = [], None
    for a, b in spans:
        if cur is None:
            cur = [a, b]
        elif _words(text[cur[0]:b]) <= max_words:
            cur[1] = b
        else:
            pieces.append(text[cur[0]:cur[1]])
            cur = [a, b]
    if cur is not None:
        pieces.append(text[cur[0]:cur[1]])
    return pieces


def _units(blocks: list[Block], cfg: dict) -> list[tuple[Block, str]]:
    target_words = cfg["chunking"]["target_words"]
    out = []
    for b in blocks:
        if not b.text.strip():
            continue
        if _words(b.text) > 2 * target_words:
            out.extend((b, p) for p in _split_block(b, target_words))
        else:
            out.append((b, b.text))
    return out


def _make_chunk(n: int, units: list[tuple[Block, str]]) -> Chunk:
    parts, offsets, pos = [], [], 0
    block_ids: list[str] = []
    for b, t in units:
        if parts:
            pos += 1
        offsets.append((b.id, pos, pos + len(t)))
        parts.append(t)
        pos += len(t)
        if b.id not in block_ids:
            block_ids.append(b.id)
    return Chunk(
        id=f"c{n}",
        text="\n".join(parts),
        page_start=min(b.page for b, _ in units),
        page_end=max(b.page for b, _ in units),
        block_ids=block_ids,
        block_offsets=offsets,
    )


def chunk(blocks: list[Block], cfg: dict) -> list[Chunk]:
    c = cfg["chunking"]
    tpw = c.get("tokens_per_word", 1.0)
    target_tokens = c["target_words"] * tpw
    overlap = max(0, int(c.get("overlap_blocks", 0)))
    units = _units(blocks, cfg)
    chunks: list[Chunk] = []
    i = 0
    while i < len(units):
        j, tokens = i, 0.0
        while j < len(units) and (j == i or tokens + _words(units[j][1]) * tpw <= target_tokens):
            tokens += _words(units[j][1]) * tpw
            j += 1
        chunks.append(_make_chunk(len(chunks) + 1, units[i:j]))
        if j >= len(units):
            break
        i = max(i + 1, j - overlap)
    return chunks
