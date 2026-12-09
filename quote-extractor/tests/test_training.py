import json
import py_compile
from pathlib import Path
from types import SimpleNamespace

from src.schemas import Chunk, ModelItem, ModelOutput
from training.common import build_example
from training.filter_dataset import filter_lines, split

ROOT = Path(__file__).resolve().parent.parent


def _chunk(cid, text):
    return Chunk(id=cid, text=text, page_start=1, page_end=1, block_ids=["p1_b0"],
                 block_offsets=[("p1_b0", 0, len(text))])


CHUNKS = [_chunk("c0", "Залог 30000 рублей."), _chunk("c1", "Оплата до 5 числа.")]


def test_scripts_compile():
    for name in ["gen_dataset", "filter_dataset", "train_lora", "common"]:
        py_compile.compile(str(ROOT / "training" / f"{name}.py"), doraise=True)


def test_build_example():
    ex = build_example("Какой залог?", CHUNKS, ModelOutput(items=[ModelItem(summary="Залог 30 тыс.", chunk_ids=["c0"])]))
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert "[c0] Залог" in ex["messages"][1]["content"]
    assert json.loads(ex["messages"][2]["content"]) == {"items": [{"summary": "Залог 30 тыс.", "chunk_ids": ["c0"]}]}


class FakeIndex:
    def search_multi(self, q, k):
        return [(c, 1.0) for c in CHUNKS]


class FakeClient:
    def __init__(self):
        self.messages = self

    def create(self, model, max_tokens, system, messages):
        p = messages[0]["content"]
        if "ответа на которые" in p:
            data = {"questions": [{"query": "Есть ли парковка?"}]}
        else:
            data = {"questions": [
                {"query": "Какой залог?", "items": [{"summary": "Залог 30000", "chunk_ids": ["c0"]}]},
                {"query": "Плохой", "items": [{"summary": "x", "chunk_ids": ["c99"]}]},
            ]}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(data, ensure_ascii=False))])


def test_doc_examples_with_mock_client(cfg):
    import random

    from training.gen_dataset import doc_examples

    doc = SimpleNamespace(chunks=CHUNKS, index=FakeIndex(), path=Path("a.pdf"))
    exs = doc_examples(doc, FakeClient(), "m", cfg, 2, 0.18, random.Random(0))
    kinds = sorted(e["meta"]["type"] for e in exs)
    assert kinds == ["compound", "exact", "negative", "semantic"]
    neg = next(e for e in exs if e["meta"]["type"] == "negative")
    assert json.loads(neg["messages"][2]["content"]) == {"items": []}
    kept, _ = filter_lines(json.dumps(e, ensure_ascii=False) for e in exs)
    assert len(kept) == 4


def test_filter_dataset(tmp_path):
    good = build_example("Какой залог?", CHUNKS, ModelOutput(items=[ModelItem(summary="Залог", chunk_ids=["c0"])]))
    neg = build_example("Парковка?", CHUNKS, ModelOutput(items=[]))
    bad_id = build_example("q", CHUNKS, ModelOutput(items=[ModelItem(summary="s", chunk_ids=["c7"])]))
    empty = build_example("q", CHUNKS, ModelOutput(items=[ModelItem(summary=" ", chunk_ids=["c0"])]))
    broken = json.loads(json.dumps(good))
    broken["messages"][2]["content"] = "{not json"
    lines = [json.dumps(x, ensure_ascii=False) for x in [good, neg, bad_id, empty, broken]] + ["garbage", ""]
    kept, stats = filter_lines(lines)
    assert len(kept) == 2
    assert stats["drop_unknown_chunk_id"] == 1 and stats["drop_empty_summary"] == 1
    assert stats["drop_invalid_json"] == 1 and stats["drop_bad_line"] == 1
    assert stats["type_negative"] == 1
    train, val = split([good] * 20, 0.1, 0)
    assert len(train) == 18 and len(val) == 2


def test_filter_main(tmp_path):
    from training.filter_dataset import main

    src = tmp_path / "raw.jsonl"
    ex = build_example("Какой залог?", CHUNKS, ModelOutput(items=[ModelItem(summary="Залог", chunk_ids=["c0"])]))
    src.write_text("\n".join(json.dumps(ex, ensure_ascii=False) for _ in range(10)), encoding="utf-8")
    assert main([str(src), "--out-dir", str(tmp_path / "o")]) == 0
    assert len((tmp_path / "o" / "review.jsonl").read_text().splitlines()) == 10
    assert len((tmp_path / "o" / "val.jsonl").read_text().splitlines()) == 1
