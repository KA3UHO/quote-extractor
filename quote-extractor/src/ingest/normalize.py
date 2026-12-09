import re
from collections import Counter

from src.schemas import Block

_HYPHEN_BREAK = re.compile(r"(\w)[-­]\s*\n\s*(\w)")
_SOFT_SPACED = re.compile(r"\s+­\s+")
_WS = re.compile(r"[ \t \r\f\v]+")
_DIGITS = re.compile(r"\d+")


def normalize_text(s: str) -> str:
    s = _HYPHEN_BREAK.sub(r"\1\2", s)
    s = _SOFT_SPACED.sub(" - ", s)
    s = s.replace("­", "")
    s = s.replace("\n", " ")
    return _WS.sub(" ", s).strip()


def _key(text: str) -> str:
    return _DIGITS.sub("#", text.lower()).strip()


def _edge(b: Block) -> bool:
    if not b.page_size:
        return False
    h = b.page_size[1]
    return b.bbox[3] <= 0.1 * h or b.bbox[1] >= 0.9 * h


def remove_running_headers(blocks: list[Block]) -> list[Block]:
    pages = {b.page for b in blocks}
    if len(pages) <= 1:
        return list(blocks)
    counts = Counter()
    for p in pages:
        counts.update({_key(b.text) for b in blocks if b.page == p and _edge(b)})
    bad = {k for k, c in counts.items() if c > len(pages) / 2}
    return [b for b in blocks if not (_edge(b) and _key(b.text) in bad)]


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp: str, ref: str) -> float:
    return levenshtein(hyp, ref) / max(len(ref), 1)
