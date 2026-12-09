import argparse
import json
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from src import chunking, extractor, resolver
from src.cache import config_key, doc_cache_dir, file_sha256
from src.config import DEFAULT_PATH, deep_merge, load_config
from src.embeddings import get_embedder
from src.index import HybridIndex
from src.ingest import loader
from src.llm import get_llm
from src.schemas import Block, Chunk, ModelOutput, NotFound, ResultItem

LRU_SIZE = 8
_LRU: "OrderedDict[tuple, IndexedDoc]" = OrderedDict()


class BackendUnavailable(RuntimeError):
    pass


@dataclass
class IndexedDoc:
    path: Path
    blocks: list[Block]
    chunks: list[Chunk]
    index: HybridIndex
    doc_text: str
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Trace:
    results: list[ResultItem]
    not_found: bool
    retrieved: list[Chunk]
    model_output: ModelOutput
    timings: dict[str, float]


def load_cfg(path=None) -> dict:
    base = load_config()
    if path is None or Path(path).resolve() == DEFAULT_PATH.resolve():
        return base
    return deep_merge(base, load_config(path))


def clear_cache() -> None:
    _LRU.clear()


def _lru_key(sha: str, cfg: dict, embedder) -> tuple:
    o, c, r = cfg.get("ocr", {}), cfg.get("chunking", {}), cfg.get("retrieval", {})
    v = cfg.get("vlm_fallback", {})
    return sha, config_key(
        sorted(o.items(), key=lambda x: x[0]),
        v.get("enabled"), v.get("model"), v.get("ocr_conf_threshold"),
        c.get("target_words"), c.get("overlap_blocks"), c.get("tokens_per_word"),
        r.get("use_bm25", True), r.get("use_dense", True), r.get("rrf_k"), r.get("split_subqueries", True),
        embedder.name if embedder is not None else "none", cfg.get("cache_dir"),
    )


def index_document(path, cfg: dict, embedder=None) -> IndexedDoc:
    path = Path(path)
    if embedder is None:
        embedder = get_embedder(cfg)
    key = _lru_key(file_sha256(path), cfg, embedder)
    if key in _LRU:
        _LRU.move_to_end(key)
        return _LRU[key]
    t0 = time.perf_counter()
    blocks = loader.load(path, cfg)
    t1 = time.perf_counter()
    cache = doc_cache_dir(path, cfg)
    index = HybridIndex.load(cache, embedder, cfg)
    if index is None:
        chunks = chunking.chunk(blocks, cfg)
        index = HybridIndex(chunks, embedder, cfg)
        index.save(cache)
    t2 = time.perf_counter()
    doc = IndexedDoc(path=path, blocks=blocks, chunks=index.chunks, index=index,
                     doc_text=resolver.doc_text_of(blocks),
                     timings={"load": t1 - t0, "index": t2 - t1, "total": t2 - t0})
    _LRU[key] = doc
    while len(_LRU) > LRU_SIZE:
        _LRU.popitem(last=False)
    return doc


def _call_extract(prompt: str, chunks: list[Chunk], llm, cfg: dict) -> ModelOutput:
    try:
        return extractor.extract(prompt, chunks, llm, cfg)
    except httpx.TransportError as e:
        host = cfg.get("llm", {}).get("host", "")
        raise BackendUnavailable(
            f"LLM-бэкенд недоступен ({host}): {e}. Запустите ollama (`ollama serve`) "
            f"и проверьте окружение: python doctor.py"
        ) from e
    except httpx.HTTPStatusError as e:
        model = cfg.get("llm", {}).get("model", "")
        raise BackendUnavailable(
            f"Ollama ответил ошибкой {e.response.status_code}. Возможно, модель не скачана: "
            f"ollama pull {model}. Проверка окружения: python doctor.py"
        ) from e


def answer(doc: IndexedDoc, prompt: str, cfg: dict, llm=None) -> Trace:
    llm = llm or get_llm(cfg)
    top_k = cfg.get("retrieval", {}).get("top_k", 6)
    t0 = time.perf_counter()
    retrieved = [c for c, _ in doc.index.search_multi(prompt, top_k)]
    t1 = time.perf_counter()
    out = _call_extract(prompt, retrieved, llm, cfg)
    t2 = time.perf_counter()
    results = resolver.resolve_all(out, doc.chunks, doc.blocks, cfg, query=prompt)
    t3 = time.perf_counter()
    return Trace(results=results, not_found=not results, retrieved=retrieved, model_output=out,
                 timings={"retrieval": t1 - t0, "llm": t2 - t1, "resolve": t3 - t2, "total": t3 - t0})


def run(path, prompt: str, cfg: dict | None = None) -> list[ResultItem] | NotFound:
    cfg = cfg or load_config()
    trace = answer(index_document(path, cfg), prompt, cfg)
    return NotFound() if trace.not_found else trace.results


def format_results(res: list[ResultItem] | NotFound) -> str:
    if isinstance(res, NotFound):
        return res.message
    cards = []
    for i, r in enumerate(res, 1):
        mark = "" if r.verified else " (не проверено)"
        cards.append(f"[{i}] {r.summary}\nЦитата{mark}: «{r.quote}»\nСтр. {r.page}")
    return "\n\n".join(cards)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Извлечь дословные цитаты из документа")
    ap.add_argument("path")
    ap.add_argument("prompt")
    ap.add_argument("--config")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.path).exists():
        print(f"Файл не найден: {a.path}", file=sys.stderr)
        return 2
    cfg = load_cfg(a.config)
    try:
        res = run(a.path, a.prompt, cfg)
    except BackendUnavailable as e:
        print(str(e), file=sys.stderr)
        return 3
    if a.json:
        data = res.model_dump() if isinstance(res, NotFound) else [r.model_dump() for r in res]
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(format_results(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
