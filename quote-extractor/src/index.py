import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Plus

from src.cache import config_key
from src.schemas import Chunk

_WORD = re.compile(r"\w+")
_CYR = re.compile(r"[а-яё]")
_RU = snowballstemmer.stemmer("russian")
_EN = snowballstemmer.stemmer("english")


@lru_cache(maxsize=100_000)
def _stem(word: str) -> str:
    return _RU.stemWord(word) if _CYR.search(word) else _EN.stemWord(word)


def tokenize(text: str, stem: bool = True) -> list[str]:
    words = _WORD.findall(text.lower())
    return [_stem(w) for w in words] if stem else words


_ITEM_PREFIX = re.compile(r"^\s*(?:\d+[.)]|[-•*–])\s*")


def split_subqueries(prompt: str) -> list[str]:
    parts: list[str] = []
    for line in re.split(r"\n+", prompt):
        line = _ITEM_PREFIX.sub("", line).strip()
        for seg in line.split(";"):
            seg = seg.strip()
            if not seg:
                continue
            commas = [s.strip() for s in seg.split(",")]
            if len(commas) > 1 and all(len(s.split()) >= 2 for s in commas):
                parts.extend(commas)
            else:
                parts.append(seg)
    out = list(dict.fromkeys(p for p in parts if tokenize(p, stem=False)))
    return out or [prompt]


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def _cache_key(embedder, cfg: dict) -> str:
    c = cfg.get("chunking", {})
    return config_key(
        embedder.name if embedder else "none",
        c.get("target_words"), c.get("overlap_blocks"), c.get("tokens_per_word"),
    )


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder, cfg: dict, embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.embedder = embedder
        self.cfg = cfg
        r = cfg.get("retrieval", {})
        self.rrf_k = r.get("rrf_k", 60)
        self.use_bm25 = r.get("use_bm25", True)
        self.use_dense = r.get("use_dense", True) and embedder is not None
        self.split = r.get("split_subqueries", True)
        self.bm25 = BM25Plus([tokenize(c.text) or [""] for c in chunks]) if self.use_bm25 and chunks else None
        self.emb = None
        if self.use_dense and chunks:
            self.emb = embeddings if embeddings is not None else embedder.encode_passages([c.text for c in chunks])

    def bm25_search(self, q: str, k: int) -> list[tuple[Chunk, float]]:
        if self.bm25 is None:
            return []
        toks = tokenize(q)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def dense_search(self, q: str, k: int) -> list[tuple[Chunk, float]]:
        if self.emb is None:
            return []
        qv = self.embedder.encode_queries([q])[0]
        sims = self.emb @ qv
        order = np.argsort(-sims, kind="stable")[:k]
        return [(self.chunks[i], float(sims[i])) for i in order]

    def search(self, q: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        k = k or self.cfg.get("retrieval", {}).get("top_k", 6)
        pool = max(k * 4, 20)
        lists = []
        if self.use_bm25:
            lists.append([c.id for c, _ in self.bm25_search(q, pool)])
        if self.use_dense:
            lists.append([c.id for c, _ in self.dense_search(q, pool)])
        return [(self.by_id[cid], s) for cid, s in rrf(lists, self.rrf_k)[:k]]

    def search_multi(self, prompt: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        queries = split_subqueries(prompt) if self.split else [prompt]
        if len(queries) == 1:
            return self.search(queries[0], k)
        best: dict[str, tuple[int, float]] = {}
        for q in queries:
            for rank, (c, s) in enumerate(self.search(q, k)):
                prev = best.get(c.id)
                if prev is None or (rank, -s) < (prev[0], -prev[1]):
                    best[c.id] = (rank, s)
        ordered = sorted(best.items(), key=lambda x: (x[1][0], -x[1][1]))
        return [(self.by_id[cid], s) for cid, (_, s) in ordered]

    def save(self, dir: str | Path) -> Path:
        d = Path(dir)
        d.mkdir(parents=True, exist_ok=True)
        key = _cache_key(self.embedder if self.use_dense else None, self.cfg)
        (d / f"chunks_{key}.json").write_text(
            json.dumps([c.model_dump() for c in self.chunks], ensure_ascii=False), encoding="utf-8"
        )
        if self.emb is not None:
            np.save(d / f"emb_{key}.npy", self.emb)
        return d

    @classmethod
    def load(cls, dir: str | Path, embedder, cfg: dict) -> "HybridIndex | None":
        d = Path(dir)
        dense = cfg.get("retrieval", {}).get("use_dense", True) and embedder is not None
        key = _cache_key(embedder if dense else None, cfg)
        cpath = d / f"chunks_{key}.json"
        if not cpath.exists():
            return None
        chunks = [Chunk.model_validate(x) for x in json.loads(cpath.read_text(encoding="utf-8"))]
        emb = None
        if dense:
            epath = d / f"emb_{key}.npy"
            if not epath.exists():
                return None
            emb = np.load(epath)
        return cls(chunks, embedder, cfg, embeddings=emb)
