import json

import pytest

from eval import run_eval
from eval.gold.make_docs import GOLD_PATH, check_gold, make_all
from src import pipeline

FULL_KEYS = {"hit_at_k", "recall_at_k", "quote_exact", "answer_match", "refusal_accuracy",
             "latency_p50_s", "latency_p95_s", "peak_rss_mb", "mean_iou", "page_match"}


@pytest.fixture(scope="module", autouse=True)
def _docs():
    make_all()
    pipeline.clear_cache()


def test_gold_format():
    rows = [json.loads(x) for x in GOLD_PATH.read_text(encoding="utf-8").splitlines()]
    assert 30 <= len(rows) <= 45
    assert {"doc", "question", "answerable", "gold_quote", "gold_page", "type"} <= set(rows[0])
    neg = [r for r in rows if not r["answerable"]]
    assert 0.15 <= len(neg) / len(rows) <= 0.3
    assert all(r["type"] == "negative" for r in neg)
    assert {r["type"] for r in rows} == {"exact", "semantic", "composite", "negative"}


def test_gold_quotes_match_text_docs(cfg):
    rows = [json.loads(x) for x in GOLD_PATH.read_text(encoding="utf-8").splitlines()]
    assert not [r for r in rows if r["answerable"] and not r.get("ocr") and r["doc"].endswith(".png")]
    assert not check_gold(cfg, skip_ocr=True)


@pytest.mark.tesseract
def test_gold_quotes_match_ocr_docs(cfg):
    assert not check_gold(cfg)


def test_evaluate_full(cfg):
    rep = run_eval.evaluate(cfg, limit=10)
    assert FULL_KEYS <= set(rep["metrics"])
    assert rep["metrics"]["n_questions"] == 10
    assert rep["metrics"]["quote_exact"] == 1.0
    assert rep["metrics"]["refusal_accuracy"] is not None
    assert {"versions", "hardware", "seed", "temperature", "config", "timestamp", "model"} <= set(rep["meta"])
    assert len(rep["per_question"]) == 10
    md = run_eval.to_markdown(rep)
    assert "| hit@k |" in md


def test_evaluate_retrieval(cfg):
    rep = run_eval.evaluate(cfg, stage="retrieval", limit=5)
    m = rep["metrics"]
    assert m["hit_at_k"] is not None and m["recall_at_k"] is not None
    assert "answer_match" not in m and "quote_exact" not in m


def test_cli_writes_files(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"llm:\n  backend: mock\nretrieval:\n  dense_model: hash\ncache_dir: {tmp_path / 'cache'}\n",
                        encoding="utf-8")
    out = tmp_path / "res.json"
    assert run_eval.main(["--config", str(cfg_path), "--stage", "retrieval", "--limit", "3", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["metrics"]["n_questions"] == 3
    assert out.with_suffix(".md").exists()
