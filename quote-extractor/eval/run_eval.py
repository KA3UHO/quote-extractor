import argparse
import json
import platform
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

from eval import metrics as M  # noqa: E402
from src import pipeline  # noqa: E402
from src.embeddings import get_embedder  # noqa: E402
from src.llm import get_llm  # noqa: E402

GOLD_DIR = ROOT / "eval" / "gold"
GOLD_PATH = GOLD_DIR / "gold.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
LIBS = ["pydantic", "numpy", "pymupdf", "rank-bm25", "snowballstemmer", "httpx", "opencv-python-headless",
        "pytesseract", "sentence-transformers", "torch", "llama-cpp-python", "psutil"]


def load_gold(path: Path | None = None, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in Path(path or GOLD_PATH).read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows[:limit] if limit else rows


def _ensure_docs(rows: list[dict], docs_dir: Path) -> None:
    if all((docs_dir / r["doc"]).exists() for r in rows):
        return
    from eval.gold.make_docs import make_docs

    make_docs(docs_dir, only_missing=True)


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for lib in LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            pass
    return out


def _hardware() -> dict:
    return {"platform": platform.platform(), "machine": platform.machine(),
            "cpu": platform.processor() or platform.machine(), "cpu_count": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}


def _meta(cfg: dict, stage: str, embedder, llm) -> dict:
    llm_cfg = cfg.get("llm", {})
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "versions": _versions(),
        "hardware": _hardware(),
        "model": getattr(llm, "name", llm_cfg.get("model")) if llm is not None else None,
        "embedder": getattr(embedder, "name", None),
        "seed": llm_cfg.get("seed"),
        "temperature": llm_cfg.get("temperature"),
        "config": cfg,
    }


def _mean(vals) -> float | None:
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def evaluate(cfg: dict, gold_path=None, stage: str = "full", llm=None, embedder=None, limit=None) -> dict:
    gold_path = Path(gold_path or GOLD_PATH)
    if not Path(cfg.get("cache_dir", ".cache")).is_absolute():
        cfg = {**cfg, "cache_dir": str(ROOT / cfg.get("cache_dir", ".cache"))}
    docs_dir = gold_path.parent / "docs"
    rows = load_gold(gold_path, limit)
    if gold_path.resolve() == GOLD_PATH.resolve():
        _ensure_docs(rows, docs_dir)
    embedder = embedder if embedder is not None else get_embedder(cfg)
    if stage == "full" and llm is None:
        llm = get_llm(cfg)
    k = cfg.get("retrieval", {}).get("top_k", 6)
    per_q, latencies, index_times = [], [], []
    with M.PeakRSS() as mem:
        for row in rows:
            t0 = time.perf_counter()
            doc = pipeline.index_document(docs_dir / row["doc"], cfg, embedder)
            index_times.append(time.perf_counter() - t0)
            golds = row.get("gold_quotes") or ([row["gold_quote"]] if row.get("gold_quote") else [])
            fuzzy = bool(row.get("ocr"))
            rec = {"doc": row["doc"], "question": row["question"], "type": row.get("type"),
                   "answerable": row["answerable"], "ocr": fuzzy}
            if stage == "retrieval":
                t1 = time.perf_counter()
                retrieved = [c for c, _ in doc.index.search_multi(row["question"], k)]
                latencies.append(time.perf_counter() - t1)
                rec["retrieved"] = [c.id for c in retrieved]
                if golds:
                    rec["hit_at_k"] = all(M.hit_at_k(retrieved, g, k) for g in golds)
                    rec["recall_at_k"] = _mean(M.recall_at_k(retrieved, g, k) for g in golds)
                per_q.append(rec)
                continue
            trace = pipeline.answer(doc, row["question"], cfg, llm)
            latencies.append(trace.timings["total"])
            rec.update({"retrieved": [c.id for c in trace.retrieved], "not_found": trace.not_found,
                        "timings": trace.timings,
                        "results": [{"quote": r.quote, "page": r.page, "verified": r.verified,
                                     "chunk_ids": r.chunk_ids} for r in trace.results],
                        "quote_exact": M.quote_exact(trace.results, doc.doc_text)})
            if golds:
                rec["hit_at_k"] = all(M.hit_at_k(trace.retrieved, g, k) for g in golds)
                rec["recall_at_k"] = _mean(M.recall_at_k(trace.retrieved, g, k) for g in golds)
                rec["iou"] = M.best_iou(trace.results, golds, doc.doc_text, fuzzy)
                rec["answer_match"] = M.answer_match(trace.results, golds, doc.doc_text, fuzzy=fuzzy)
                pages = row.get("gold_pages") or [row.get("gold_page")]
                rec["page_match"] = any(r.page in pages for r in trace.results)
            per_q.append(rec)
    answerable = [r for r in per_q if r["answerable"]]
    metrics = {
        "n_questions": len(per_q),
        "n_answerable": len(answerable),
        "k": k,
        "hit_at_k": _mean(r.get("hit_at_k") for r in answerable),
        "recall_at_k": _mean(r.get("recall_at_k") for r in answerable),
    }
    if stage == "full":
        negatives = [r for r in per_q if not r["answerable"]]
        metrics.update({
            "quote_exact": _mean(r["quote_exact"] for r in per_q),
            "answer_match": _mean(r.get("answer_match") for r in answerable),
            "mean_iou": _mean(r.get("iou") for r in answerable),
            "page_match": _mean(r.get("page_match") for r in answerable),
            "refusal_accuracy": M.refusal_accuracy([r["not_found"] for r in negatives]),
            "false_refusal": _mean(r["not_found"] for r in answerable),
        })
        by_type = {}
        for t in sorted({r["type"] for r in answerable if r.get("type")}):
            sub = [r for r in answerable if r.get("type") == t]
            by_type[t] = {"n": len(sub), "answer_match": _mean(r["answer_match"] for r in sub),
                          "hit_at_k": _mean(r["hit_at_k"] for r in sub)}
        metrics["by_type"] = by_type
    metrics.update({
        "latency_p50_s": M.percentile(latencies, 50),
        "latency_p95_s": M.percentile(latencies, 95),
        "index_time_max_s": max(index_times) if index_times else None,
        "peak_rss_mb": round(mem.peak_mb, 1),
        "ru_maxrss_mb": round(M.ru_maxrss_bytes() / 2**20, 1),
    })
    return {"meta": _meta(cfg, stage, embedder, llm), "metrics": metrics, "per_question": per_q}


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


LABELS = {
    "n_questions": "вопросов", "n_answerable": "с ответом", "k": "k",
    "hit_at_k": "hit@k", "recall_at_k": "recall@k", "quote_exact": "quote_exact",
    "answer_match": "answer_match (IoU>=0.5)", "mean_iou": "средний IoU", "page_match": "страница верна",
    "refusal_accuracy": "refusal_accuracy", "false_refusal": "ложные отказы",
    "latency_p50_s": "latency p50, с", "latency_p95_s": "latency p95, с",
    "index_time_max_s": "индексация max, с", "peak_rss_mb": "пик RSS, МБ", "ru_maxrss_mb": "ru_maxrss, МБ",
}


def to_markdown(report: dict) -> str:
    m, meta = report["metrics"], report["meta"]
    lines = [f"Оценка: stage={meta['stage']}, модель={meta['model']}, эмбеддер={meta['embedder']}, "
             f"{meta['timestamp']}", "", "| метрика | значение |", "|---|---|"]
    for key, label in LABELS.items():
        if key in m:
            lines.append(f"| {label} | {_fmt(m[key])} |")
    if m.get("by_type"):
        lines += ["", "| тип | n | answer_match | hit@k |", "|---|---|---|---|"]
        for t, v in m["by_type"].items():
            lines.append(f"| {t} | {v['n']} | {_fmt(v['answer_match'])} | {_fmt(v['hit_at_k'])} |")
    return "\n".join(lines) + "\n"


def write_report(report: dict, out: Path) -> tuple[Path, Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(to_markdown(report), encoding="utf-8")
    return out, md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Оценка на gold-наборе")
    ap.add_argument("--stage", choices=["full", "retrieval"], default="full")
    ap.add_argument("--config")
    ap.add_argument("--gold")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args(argv)
    cfg = pipeline.load_cfg(a.config)
    try:
        report = evaluate(cfg, a.gold, a.stage, limit=a.limit)
    except pipeline.BackendUnavailable as e:
        print(str(e), file=sys.stderr)
        return 3
    if a.out:
        out = Path(a.out)
    elif a.baseline:
        out = RESULTS_DIR / "baseline.json"
    else:
        out = RESULTS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    js, md = write_report(report, out)
    print(to_markdown(report))
    print(f"Сохранено: {js} и {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
