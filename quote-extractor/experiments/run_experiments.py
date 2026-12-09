import argparse
import contextlib
import csv
import importlib
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import psutil  # noqa: E402
import yaml  # noqa: E402

from src.config import deep_merge, load_config  # noqa: E402

CONFIG_DIR = ROOT / "experiments" / "configs"
RESULTS_DIR = ROOT / "experiments" / "results"
COLUMNS = ["id", "axis", "name", "status", "reason", "hit_at_k", "quote_exact", "answer_match",
           "refusal_accuracy", "cer", "latency_p50", "latency_p95", "peak_ram_mb", "model_size_mb", "notes"]
METRICS = COLUMNS[5:14]
APPROACHES = {"rag", "vlm_direct", "full_context", "vlm_ocr", "vlm_fallback"}
MOCK_REPLACED = ("ollama:", "pkg:sentence_transformers")
LIBS = ["pymupdf", "rank-bm25", "snowballstemmer", "numpy", "pydantic", "httpx", "pytesseract",
        "opencv-python-headless", "sentence-transformers", "torch", "paddleocr", "llama-cpp-python"]


def load_variant(path: Path) -> dict:
    v = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("id", "axis", "name", "overrides", "approach", "requires"):
        if key not in v:
            raise ValueError(f"{path.name}: нет поля {key}")
    if v["approach"] not in APPROACHES:
        raise ValueError(f"{path.name}: неизвестный approach {v['approach']}")
    if not isinstance(v["overrides"], dict) or not isinstance(v["requires"], list):
        raise ValueError(f"{path.name}: overrides должен быть dict, requires список")
    return v


def load_variants(config_dir: Path = CONFIG_DIR) -> list[dict]:
    return sorted((load_variant(p) for p in config_dir.glob("*.yaml")), key=lambda v: (v["axis"], v["id"]))


def select(variants: list[dict], only: str | None, axes: str | None) -> list[dict]:
    if only:
        ids = {x.strip() for x in only.split(",") if x.strip()}
        return [v for v in variants if v["id"] in ids]
    if axes:
        ax = {x.strip() for x in axes.split(",") if x.strip()}
        return [v for v in variants if v["axis"] in ax]
    return variants


class Env:
    def __init__(self, host: str):
        self.host = host.rstrip("/")
        self._tags = None
        self.tags_error = None

    def tags(self) -> dict[str, dict]:
        if self._tags is None:
            try:
                r = httpx.get(self.host + "/api/tags", timeout=3)
                r.raise_for_status()
                self._tags = {m["name"]: m for m in r.json().get("models", [])}
            except Exception as e:
                self.tags_error = f"ollama недоступен на {self.host}: {type(e).__name__}"
                self._tags = {}
        return self._tags

    def ollama_model(self, name: str) -> dict | None:
        t = self.tags()
        return t.get(name) or t.get(name + ":latest")

    def version(self) -> str | None:
        try:
            return httpx.get(self.host + "/api/version", timeout=3).json().get("version")
        except Exception:
            return None


def has_gpu() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def check_requires(requires: list[str], env: Env, mock: bool) -> str | None:
    for req in requires:
        if mock and req.startswith(MOCK_REPLACED):
            continue
        kind, _, arg = req.partition(":")
        if kind == "ollama":
            if env.ollama_model(arg) is None:
                if env.tags_error:
                    return env.tags_error
                return f"нет модели {arg} в ollama (/api/tags): ollama pull {arg}"
        elif kind == "pkg":
            if importlib.util.find_spec(arg) is None:
                return f"пакет {arg} не установлен"
        elif kind == "bin":
            if shutil.which(arg) is None:
                return f"нет программы {arg} в PATH"
        elif kind == "gguf":
            if not Path(arg).is_file():
                return f"нет gguf-файла {arg}"
        elif req == "nvidia_gpu":
            if not has_gpu():
                return "нет NVIDIA GPU (nvidia-smi)"
        else:
            return f"неизвестное требование {req}"
    return None


def model_size_mb(variant: dict, cfg: dict, env: Env, mock: bool) -> float | None:
    if mock:
        return None
    total, found = 0.0, False
    for req in variant["requires"]:
        kind, _, arg = req.partition(":")
        m = env.ollama_model(arg) if kind == "ollama" else None
        if m and m.get("size"):
            total += m["size"] / 2**20
            found = True
        elif kind == "gguf" and Path(arg).is_file():
            total += Path(arg).stat().st_size / 2**20
            found = True
    return round(total, 1) if found else None


def variant_cfg(variant: dict, base: dict, mock: bool, cache_root: Path) -> dict:
    cfg = deep_merge(base, variant["overrides"])
    if not Path(cfg.get("cache_dir", ".cache")).is_absolute():
        cfg["cache_dir"] = str(ROOT / cfg.get("cache_dir", ".cache"))
    if variant["approach"] in {"vlm_ocr", "vlm_fallback"} or variant["overrides"].get("vlm_fallback", {}).get("enabled"):
        cfg["cache_dir"] = str(cache_root / f"exp_{variant['id']}")
    if mock:
        cfg = deep_merge(cfg, {"llm": {"backend": "mock"}})
        r = cfg.get("retrieval", {})
        if r.get("use_dense", True) and str(r.get("dense_model", "none")).lower() != "none":
            cfg["retrieval"]["dense_model"] = "hash"
    return cfg


def make_vision(cfg: dict, mock: bool):
    from experiments import approaches

    return approaches.FakeVision(cfg) if mock else approaches.get_vision(cfg)


@contextlib.contextmanager
def patched(variant: dict, cfg: dict, mock: bool):
    from experiments import approaches
    from src import pipeline
    from src.ingest import ocr as ocr_mod

    approach = variant["approach"]
    if approach == "vlm_fallback" or cfg.get("vlm_fallback", {}).get("enabled"):
        approach = "vlm_fallback" if approach == "rag" else approach
    targets = [pipeline]
    run_eval = sys.modules.get("eval.run_eval")
    if run_eval is not None:
        targets.append(run_eval)
    saved = []

    def put(mod, name, value):
        if hasattr(mod, name):
            saved.append((mod, name, getattr(mod, name)))
            setattr(mod, name, value)

    if approach == "full_context":
        for m in targets:
            put(m, "answer", approaches.full_context_answer)
    elif approach == "vlm_direct":
        vision = make_vision(cfg, mock)

        def ans(doc, prompt, c, llm=None):
            return approaches.vlm_direct_answer(doc, prompt, c, vision=vision)

        for m in targets:
            put(m, "answer", ans)
    elif approach in {"vlm_ocr", "vlm_fallback"}:
        put(ocr_mod, "get_ocr_engine", approaches.vlm_ocr_factory(make_vision(cfg, mock), approach == "vlm_fallback"))
    try:
        yield
    finally:
        for mod, name, value in reversed(saved):
            setattr(mod, name, value)


def _num(x):
    if x is None or isinstance(x, bool):
        return x
    try:
        return round(float(x), 4)
    except (TypeError, ValueError):
        return None


def failed_examples(per_question: list[dict], n: int = 3) -> list[str]:
    out = []
    for q in per_question or []:
        qid = str(q.get("id") or q.get("qid") or q.get("question", "?"))
        if q.get("error"):
            out.append(qid)
        elif q.get("answerable", True):
            if q.get("answer_match") is False or q.get("quote_exact") in (False, 0, 0.0):
                out.append(qid)
        elif q.get("refused", q.get("not_found")) is False:
            out.append(qid)
        if len(out) >= n:
            break
    return out


METRIC_ALIASES = {"latency_p50_s": "latency_p50", "latency_p95_s": "latency_p95", "peak_rss_mb": "peak_ram_mb"}


def ocr_cer_of(cfg: dict, gold_path: str | None, limit: int | None) -> float | None:
    from eval import metrics as M
    from eval import run_eval
    from src import pipeline

    path = Path(gold_path) if gold_path else run_eval.GOLD_PATH
    rows = [r for r in run_eval.load_gold(path, limit) if r.get("ocr") and r.get("gold_quote")]
    vals = []
    for r in rows:
        doc = pipeline.index_document(path.parent / "docs" / r["doc"], cfg)
        text = M.normalize_ws(doc.doc_text)
        spans = M.locate(r["gold_quote"], doc.doc_text, fuzzy=True)
        hyp = text[spans[0][0]:spans[0][1]] if spans else ""
        vals.append(M.cer(hyp, r["gold_quote"]))
    return sum(vals) / len(vals) if vals else None


def run_variant(variant: dict, base: dict, env: Env, mock: bool, cache_root: Path, limit: int | None,
                gold_path: str | None) -> tuple[dict, dict | None]:
    row = {c: None for c in COLUMNS}
    row.update(id=variant["id"], axis=variant["axis"], name=variant["name"], reason="", notes="",
               approach=variant["approach"])
    reason = check_requires(variant["requires"], env, mock)
    if reason:
        row.update(status="skipped", reason=reason)
        return row, None
    cfg = variant_cfg(variant, base, mock, cache_root)
    try:
        from eval import run_eval
        from src import pipeline

        if hasattr(pipeline, "clear_cache"):
            pipeline.clear_cache()
        with patched(variant, cfg, mock):
            res = run_eval.evaluate(cfg, gold_path=gold_path, stage="full", limit=limit)
            ocr_cer = ocr_cer_of(cfg, gold_path, limit)
    except Exception as e:
        row.update(status="failed", reason=f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
        return row, {"traceback": traceback.format_exc()}
    m = dict(res.get("metrics", {}))
    for src, dst in METRIC_ALIASES.items():
        m.setdefault(dst, m.get(src))
    m.setdefault("cer", ocr_cer)
    for k in METRICS:
        if k in m:
            row[k] = _num(m[k])
    try:
        gold = run_eval.load_gold(Path(gold_path) if gold_path else run_eval.GOLD_PATH, limit)
    except OSError:
        gold = []
    for i, q in enumerate(res.get("per_question", []), 1):
        q.setdefault("id", f"q{i}")
        if i <= len(gold) and gold[i - 1].get("question") == q.get("question"):
            q.setdefault("gold_quote", gold[i - 1].get("gold_quote") or " / ".join(gold[i - 1].get("gold_quotes") or []))
    row["model_size_mb"] = model_size_mb(variant, cfg, env, mock)
    bad = failed_examples(res.get("per_question", []))
    row["notes"] = ("ошибки: " + ", ".join(bad)) if bad else ""
    row["status"] = "ok"
    return row, res


def versions(env: Env, mock: bool) -> dict:
    libs = {}
    for name in LIBS:
        try:
            libs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libs[name] = None
    models = {} if mock else {k: v.get("digest", "")[:12] for k, v in env.tags().items()}
    return {"python": platform.python_version(), "libs": libs,
            "ollama": None if mock else env.version(), "ollama_models": models}


def hardware() -> dict:
    return {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "nvidia_gpu": has_gpu()}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in COLUMNS})


def write_results(out_dir: Path, rows: list[dict], meta: dict, details: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for axis in sorted({r["axis"] for r in rows}):
        write_csv(out_dir / f"{axis}.csv", [r for r in rows if r["axis"] == axis])
    write_csv(out_dir / "all.csv", rows)
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "rows": rows, "details": details}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")


def run_isolated(variant: dict, a, out_dir: Path) -> tuple[dict, dict | None]:
    sub = out_dir / "_runs" / variant["id"]
    cmd = [sys.executable, str(Path(__file__).resolve()), "--only", variant["id"], "--no-isolate",
           "--results-dir", str(sub), "--config-dir", a.config_dir]
    cmd += ["--mock"] if a.mock else []
    cmd += ["--gold", a.gold] if a.gold else []
    cmd += ["--limit", str(a.limit)] if a.limit else []
    proc = subprocess.run(cmd, capture_output=True, text=True)
    try:
        data = json.loads((sub / "results.json").read_text(encoding="utf-8"))
        shutil.rmtree(sub, ignore_errors=True)
        return data["rows"][0], data["details"].get(variant["id"])
    except (OSError, ValueError, KeyError, IndexError):
        row = {c: None for c in COLUMNS}
        tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"код {proc.returncode}"]
        row.update(id=variant["id"], axis=variant["axis"], name=variant["name"], status="failed",
                   reason=f"процесс упал: {tail[0][:200]}", notes="", approach=variant["approach"])
        return row, None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Прогон вариантов из experiments/configs")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--only")
    g.add_argument("--axes")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--results-dir")
    ap.add_argument("--config-dir", default=str(CONFIG_DIR))
    ap.add_argument("--gold")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-isolate", action="store_true")
    a = ap.parse_args(argv)

    base = load_config()
    out_dir = Path(a.results_dir) if a.results_dir else (RESULTS_DIR / "mock" if a.mock else RESULTS_DIR)
    env = Env(base.get("llm", {}).get("host", "http://localhost:11434"))
    variants = select(load_variants(Path(a.config_dir)), a.only, None if a.all else a.axes)
    if not variants:
        print("нет вариантов под фильтр", file=sys.stderr)
        return 2
    rows, details = [], {}
    t0 = time.time()
    for v in variants:
        if a.no_isolate:
            row, res = run_variant(v, base, env, a.mock, out_dir / "cache", a.limit, a.gold)
        else:
            row, res = run_isolated(v, a, out_dir)
        rows.append(row)
        if res is not None:
            details[v["id"]] = {k: res[k] for k in ("meta", "per_question", "traceback") if k in res}
        print(f"{row['id']:4} {row['status']:8} {row['reason'] or row['notes']}", flush=True)
    meta = {
        "mock": a.mock,
        "seed": base.get("llm", {}).get("seed"),
        "temperature": base.get("llm", {}).get("temperature"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "duration_s": round(time.time() - t0, 1),
        "versions": versions(env, a.mock),
        "hardware": hardware(),
        "base_config": base,
    }
    write_results(out_dir, rows, meta, details)
    shutil.rmtree(out_dir / "_runs", ignore_errors=True)
    print(f"результаты: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
