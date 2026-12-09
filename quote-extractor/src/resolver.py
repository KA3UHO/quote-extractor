import re

from src.index import tokenize
from src.schemas import Block, Chunk, ModelItem, ModelOutput, ResultItem

_SENT_END = re.compile(r"[.!?…]+[\"»)]*(?=\s|$)")


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def doc_text_of(blocks: list[Block]) -> str:
    return "\n".join(b.text for b in blocks)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[:limit]
    ends = [m.end() for m in _SENT_END.finditer(head)]
    if ends:
        return head[:ends[-1]].rstrip()
    cut = max(head.rfind(" "), head.rfind("\n"))
    return (head[:cut] if cut > 0 else head).rstrip()


def _verified(quote: str, doc_norm: str) -> bool:
    parts = quote.split("\n\n")
    return bool(quote.strip()) and all(normalize_ws(p) in doc_norm for p in parts)


def _bboxes(block_ids: list[str], blocks_by_id: dict[str, Block]) -> list:
    out, seen = [], set()
    for bid in block_ids:
        b = blocks_by_id.get(bid)
        if b is None or bid in seen:
            continue
        seen.add(bid)
        out.append((b.page, tuple(b.bbox)))
    return out


def _from_span(item: ModelItem, first: Chunk) -> tuple[str, list[str]] | None:
    s, e = item.span_start, item.span_end
    if s is None or e is None or not (0 <= s < e <= len(first.text)):
        return None
    quote = first.text[s:e]
    if not quote.strip():
        return None
    ids = [bid for bid, bs, be in first.block_offsets if bs < e and be > s]
    return quote, ids


def _chunk_block_ids(chunks: list[Chunk], blocks_by_id: dict[str, Block], order: dict[str, int]) -> list[str]:
    ids = dict.fromkeys(bid for c in chunks for bid, _, _ in c.block_offsets if bid in blocks_by_id)
    return sorted(ids, key=lambda b: order.get(b, 0))


def _from_ids(ids: list[str], blocks_by_id: dict[str, Block], order: dict[str, int],
              limit: int) -> tuple[str, list[str]]:
    pieces, spans, pos, prev = [], [], 0, None
    for bid in ids:
        sep = "" if prev is None else ("\n" if order.get(bid) == order.get(prev, -2) + 1 else "\n\n")
        pos += len(sep)
        text = blocks_by_id[bid].text
        pieces.append(sep + text)
        spans.append((bid, pos, pos + len(text)))
        pos += len(text)
        prev = bid
    full = "".join(pieces)
    quote = truncate(full, limit)
    return quote, [bid for bid, s, _ in spans if s < len(quote)]


def _narrow_ids(ids: list[str], blocks_by_id: dict[str, Block], order: dict[str, int],
                limit: int, qterms: set[str], sterms: set[str]) -> list[str] | None:
    toks = [set(tokenize(blocks_by_id[b].text)) for b in ids]
    scores = [len(qterms & t) + len(sterms & t) / (len(sterms) + 1) for t in toks]
    if not ids or max(scores) == 0:
        return None
    best = scores.index(max(scores))
    thr = 0.6 * scores[best]
    lo = hi = best
    size = len(blocks_by_id[ids[best]].text)

    def ok(j: int, nb: int) -> bool:
        return (0 <= j < len(ids) and scores[j] >= thr and abs(order.get(ids[j], 0) - order.get(nb, 0)) == 1
                and size + 1 + len(blocks_by_id[ids[j]].text) <= limit)

    while hi - lo + 1 < 3:
        cand = [j for j, nb in ((lo - 1, ids[lo]), (hi + 1, ids[hi])) if ok(j, nb)]
        if not cand:
            break
        j = max(cand, key=lambda k: scores[k])
        size += 1 + len(blocks_by_id[ids[j]].text)
        lo, hi = min(lo, j), max(hi, j)
    return ids[lo:hi + 1]


def resolve(item: ModelItem, chunks_by_id: dict[str, Chunk], blocks_by_id: dict[str, Block],
            doc_text: str, cfg: dict, order: dict[str, int] | None = None,
            query: str | None = None) -> ResultItem | None:
    ids = list(dict.fromkeys(cid for cid in item.chunk_ids if cid in chunks_by_id))
    if not ids:
        return None
    chunks = [chunks_by_id[cid] for cid in ids]
    qcfg = cfg.get("quote", {})
    mode = qcfg.get("mode", "chunk_ids")
    limit = int(qcfg.get("max_chars", 1500))
    if order is None:
        order = {bid: i for i, bid in enumerate(blocks_by_id)}
    if mode == "generated":
        quote = (item.quote or "").strip()
        if not quote:
            return None
        block_ids = [bid for c in chunks for bid, _, _ in c.block_offsets]
    else:
        got = _from_span(item, chunks[0]) if mode == "span" else None
        if got is None:
            all_ids = _chunk_block_ids(chunks, blocks_by_id, order)
            if mode == "chunk_ids" and qcfg.get("narrow", True):
                qterms, sterms = set(tokenize(query or "")), set(tokenize(item.summary or ""))
                all_ids = _narrow_ids(all_ids, blocks_by_id, order, limit, qterms, sterms) or all_ids
            got = _from_ids(all_ids, blocks_by_id, order, limit)
        quote, block_ids = got
        if not quote.strip():
            return None
    bboxes = _bboxes(block_ids, blocks_by_id)
    if not bboxes:
        return None
    return ResultItem(summary=item.summary, quote=quote, page=bboxes[0][0], bboxes=bboxes,
                      chunk_ids=ids, verified=_verified(quote, normalize_ws(doc_text)))


def resolve_all(output: ModelOutput, chunks: list[Chunk], blocks: list[Block], cfg: dict,
                query: str | None = None) -> list[ResultItem]:
    chunks_by_id = {c.id: c for c in chunks}
    blocks_by_id = {b.id: b for b in blocks}
    order = {b.id: i for i, b in enumerate(blocks)}
    doc_text = doc_text_of(blocks)
    out, seen = [], set()
    for item in output.items:
        r = resolve(item, chunks_by_id, blocks_by_id, doc_text, cfg, order, query)
        if r is None:
            continue
        key = normalize_ws(r.quote)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out
