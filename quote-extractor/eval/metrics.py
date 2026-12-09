import sys
import threading
import time
from difflib import SequenceMatcher

import numpy as np
import psutil

from src.ingest.normalize import cer as _cer
from src.resolver import normalize_ws

MIN_BLOCK = 4


def _parts(text: str) -> list[str]:
    return [p for p in (normalize_ws(x) for x in (text or "").split("\n\n")) if p]


def coverage(gold: str, text: str) -> float:
    g, t = normalize_ws(gold), normalize_ws(text)
    if not g or not t:
        return 0.0
    if g in t:
        return 1.0
    sm = SequenceMatcher(None, g, t, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks() if b.size >= MIN_BLOCK)
    return matched / len(g)


def _chunk_text(c) -> str:
    return c if isinstance(c, str) else c.text


def hit_at_k(retrieved_chunks, gold_quote: str, k: int | None = None, threshold: float = 0.5) -> bool:
    chunks = list(retrieved_chunks)[:k] if k else list(retrieved_chunks)
    return any(coverage(gold_quote, _chunk_text(c)) >= threshold for c in chunks)


def recall_at_k(retrieved_chunks, gold_quote: str, k: int | None = None) -> float:
    chunks = list(retrieved_chunks)[:k] if k else list(retrieved_chunks)
    g = normalize_ws(gold_quote)
    if not g or not chunks:
        return 0.0
    covered = np.zeros(len(g), dtype=bool)
    for c in chunks:
        t = normalize_ws(_chunk_text(c))
        pos = t.find(g)
        if pos >= 0:
            return 1.0
        sm = SequenceMatcher(None, g, t, autojunk=False)
        for b in sm.get_matching_blocks():
            if b.size >= MIN_BLOCK:
                covered[b.a:b.a + b.size] = True
    return float(covered.mean())


def locate(text: str, doc_text: str, fuzzy: bool = False) -> list[tuple[int, int]]:
    doc = normalize_ws(doc_text)
    out = []
    for p in _parts(text):
        pos = doc.find(p)
        if pos >= 0:
            out.append((pos, pos + len(p)))
        elif fuzzy:
            m = SequenceMatcher(None, doc, p, autojunk=False).find_longest_match(0, len(doc), 0, len(p))
            if m.size >= MIN_BLOCK:
                start = max(0, m.a - m.b)
                out.append((start, min(len(doc), start + len(p))))
    return out


def _merge(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def interval_iou(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> float:
    a, b = _merge(a), _merge(b)
    if not a or not b:
        return 0.0
    inter = 0
    for x0, x1 in a:
        for y0, y1 in b:
            inter += max(0, min(x1, y1) - max(x0, y0))
    union = sum(x1 - x0 for x0, x1 in a) + sum(y1 - y0 for y0, y1 in b) - inter
    return inter / union if union else 0.0


def char_iou(a: str, b: str, doc_text: str, fuzzy: bool = False) -> float:
    return interval_iou(locate(a, doc_text, fuzzy), locate(b, doc_text, fuzzy))


def quote_exact(results, doc_text: str) -> float | None:
    if not results:
        return None
    doc = normalize_ws(doc_text)
    ok = sum(1 for r in results if _parts(r.quote) and all(p in doc for p in _parts(r.quote)))
    return ok / len(results)


def answer_match(results, gold_quotes, doc_text: str, threshold: float = 0.5, fuzzy: bool = False) -> bool:
    golds = [gold_quotes] if isinstance(gold_quotes, str) else list(gold_quotes)
    return any(char_iou(r.quote, g, doc_text, fuzzy) >= threshold for r in results for g in golds)


def best_iou(results, gold_quotes, doc_text: str, fuzzy: bool = False) -> float:
    golds = [gold_quotes] if isinstance(gold_quotes, str) else list(gold_quotes)
    return max((char_iou(r.quote, g, doc_text, fuzzy) for r in results for g in golds), default=0.0)


def refusal_accuracy(not_found_flags: list[bool]) -> float | None:
    flags = list(not_found_flags)
    return sum(flags) / len(flags) if flags else None


def cer(hyp: str, ref: str) -> float:
    return _cer(normalize_ws(hyp), normalize_ws(ref))


def percentile(values, q: float) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.percentile(vals, q)) if vals else None


def ru_maxrss_bytes() -> int:
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset

    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


class PeakRSS:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak = 0
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread = None

    def _sample(self) -> None:
        try:
            rss = self._proc.memory_info().rss
            for ch in self._proc.children(recursive=True):
                try:
                    rss += ch.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            return
        self.peak = max(self.peak, rss)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval)

    def __enter__(self) -> "PeakRSS":
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()

    @property
    def peak_mb(self) -> float:
        return self.peak / 2**20
