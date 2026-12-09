import csv
import json

import pytest

from docs import build_approaches as B
from docs import check_approaches as C
from experiments import run_experiments as R

COLS = R.COLUMNS


def test_all_configs_valid():
    variants = R.load_variants()
    ids = [v["id"] for v in variants]
    assert len(ids) == len(set(ids))
    assert {"A1", "A3", "A4", "B1", "B2", "B3", "F1", "F2", "F3", "F4", "F5", "F6", "G1", "G3"} <= set(ids)
    assert {v["axis"] for v in variants} == set("ABCDEFG")
    for v in variants:
        assert v["approach"] in R.APPROACHES
        assert v["id"].startswith(v["axis"])


def test_select():
    vs = R.load_variants()
    assert [v["id"] for v in R.select(vs, "A1,B2", None)] == ["A1", "B2"]
    assert {v["axis"] for v in R.select(vs, None, "A,F")} == {"A", "F"}


class NoOllama(R.Env):
    def __init__(self):
        super().__init__("http://127.0.0.1:9")
        self._tags = {}
        self.tags_error = "ollama недоступен"


def test_skipped_without_ollama(monkeypatch):
    v = next(x for x in R.load_variants() if x["id"] == "F3")
    row, res = R.run_variant(v, R.load_config(), NoOllama(), mock=False, cache_root=None, limit=1, gold_path=None)
    assert row["status"] == "skipped" and "ollama" in row["reason"] and res is None


def test_requires_checks(monkeypatch):
    env = NoOllama()
    env.tags_error = None
    env._tags = {"qwen3:1.7b": {"size": 1400 * 2**20}}
    assert R.check_requires(["ollama:qwen3:1.7b"], env, False) is None
    assert "ollama pull" in R.check_requires(["ollama:qwen3:4b"], env, False)
    assert R.check_requires(["ollama:qwen3:4b", "pkg:sentence_transformers"], env, True) is None
    assert "не установлен" in R.check_requires(["pkg:no_such_pkg_xyz"], env, True)
    monkeypatch.setattr(R, "has_gpu", lambda: False)
    assert "GPU" in R.check_requires(["nvidia_gpu"], env, True)
    v = {"requires": ["ollama:qwen3:1.7b"]}
    assert R.model_size_mb(v, {}, env, False) == 1400.0


def test_failed_variant_does_not_raise(monkeypatch):
    from eval import run_eval

    def boom(*a, **k):
        raise RuntimeError("сломалось")

    monkeypatch.setattr(run_eval, "evaluate", boom)
    v = next(x for x in R.load_variants() if x["id"] == "A1")
    row, _ = R.run_variant(v, R.load_config(), NoOllama(), mock=True, cache_root=None, limit=1, gold_path=None)
    assert row["status"] == "failed" and "сломалось" in row["reason"]


def _row(vid, axis, **m):
    r = {c: "" for c in COLS}
    r.update(id=vid, axis=axis, name=f"вариант {vid}", status="ok")
    r.update({k: str(v) for k, v in m.items()})
    return r


def _synthetic(tmp_path, b1_exact=0.6, mock=True):
    base = dict(hit_at_k=0.9, answer_match=0.7, refusal_accuracy=0.8, latency_p50=1.2, latency_p95=2.5,
                peak_ram_mb=900, quote_exact=1.0)
    rows = [
        _row("A1", "A", **base),
        _row("A3", "A", **{**base, "hit_at_k": 0.95, "latency_p95": 3.0}),
        _row("B1", "B", **{**base, "quote_exact": b1_exact}),
        _row("B2", "B", **base),
        {**_row("F4", "F"), "status": "skipped", "reason": "нет модели qwen3-1.7b-quote"},
    ]
    with (tmp_path / "all.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    pq = [{"id": "q1", "question": "что про залог", "answerable": True, "type": "exact", "doc": "lease.pdf",
           "gold_quote": "Залог 30000 рублей.", "answer_match": False, "quote_exact": 0.0,
           "results": [{"quote": "Залог тридцать тысяч."}]}]
    data = {"meta": {"mock": mock, "seed": 42, "temperature": 0}, "rows": rows,
            "details": {"B1": {"per_question": pq}}}
    (tmp_path / "results.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return rows


def test_build_and_check(tmp_path):
    _synthetic(tmp_path)
    out = tmp_path / "APPROACHES.md"
    md = B.build(tmp_path, out, tmp_path / "img")
    for n in range(1, 9):
        assert f"## {n}. " in md
    assert "ДЕМО НА МОКАХ" in md
    assert "Матрица решений" in md and "| id | дословность |" in md
    assert "Залог тридцать тысяч" in md
    assert (tmp_path / "img" / "quality_vs_latency.png").exists()
    assert C.main(["--results-dir", str(tmp_path), "--doc", str(out)]) == 0
    bad = md.replace("| 0.6 |", "| 0.61 |", 1)
    assert bad != md
    out.write_text(bad, encoding="utf-8")
    assert C.main(["--results-dir", str(tmp_path), "--doc", str(out)]) == 1


def test_check_catches_matrix_number(tmp_path):
    rows = _synthetic(tmp_path, mock=False)
    out = tmp_path / "A.md"
    md = B.build(tmp_path, out, tmp_path / "img")
    assert "ДЕМО НА МОКАХ" not in md
    score = B.decision_matrix(rows)[0]["score"]
    assert C.check(md.replace(f"| {score} |", f"| {score + 0.1:.3f} |", 1), rows)


@pytest.mark.parametrize("b1,verdict", [(0.6, "подтвердилась"), (1.0, "частично")])
def test_h1_verdict(b1, verdict):
    rows = [_row("B1", "B", quote_exact=b1), _row("B2", "B", quote_exact=1.0)]
    assert B.verdicts(rows, {})["H1"][0] == verdict


def test_h1_refuted_and_no_data():
    rows = [_row("B1", "B", quote_exact=0.5), _row("B2", "B", quote_exact=0.9)]
    assert B.verdicts(rows, {})["H1"][0] == "опровергнута"
    rows[0]["status"], rows[0]["reason"] = "skipped", "нет ollama"
    v = B.verdicts(rows, {})["H1"][0]
    assert v.startswith("нет данных") and "skipped" in v


def test_matrix_weights_sum():
    assert abs(sum(B.WEIGHTS.values()) - 1.0) < 1e-9
