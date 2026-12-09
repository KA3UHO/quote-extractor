import json
import subprocess
import sys

import pytest

from src import chunking, pipeline
from src.config import ROOT
from src.embeddings import HashEmbedder
from src.schemas import NotFound


@pytest.fixture
def cfg(cfg):
    return {**cfg, "chunking": {**cfg["chunking"], "target_words": 30, "overlap_blocks": 0}}


@pytest.fixture(autouse=True)
def _clear_lru():
    pipeline.clear_cache()
    yield
    pipeline.clear_cache()


def test_end_to_end_verified(text_pdf, cfg):
    res = pipeline.run(text_pdf, "что сказано про залог", cfg)
    assert isinstance(res, list) and res
    top = res[0]
    assert top.verified
    assert top.page == 2
    assert "залог" in top.quote.lower()


def test_not_found_on_space(text_pdf, cfg):
    assert isinstance(pipeline.run(text_pdf, "полёт космического корабля на Марс", cfg), NotFound)


def test_trace_fields(text_pdf, cfg):
    doc = pipeline.index_document(text_pdf, cfg)
    trace = pipeline.answer(doc, "Задача 3.14", cfg)
    assert set(trace.timings) == {"retrieval", "llm", "resolve", "total"}
    assert trace.retrieved and not trace.not_found
    assert any(p == 3 for r in trace.results for p, _ in r.bboxes)
    assert all(r.quote.replace("\n\n", "\n").split("\n")[0] in doc.doc_text for r in trace.results)


def test_lru_returns_same_object(text_pdf, cfg):
    a = pipeline.index_document(text_pdf, cfg)
    assert pipeline.index_document(text_pdf, cfg) is a


def test_index_cache_skips_chunk_and_embeddings(text_pdf, cfg, monkeypatch):
    first = pipeline.index_document(text_pdf, cfg)
    pipeline.clear_cache()

    def boom(*a, **k):
        raise AssertionError("не должно вызываться при наличии кэша")

    monkeypatch.setattr(chunking, "chunk", boom)
    monkeypatch.setattr(HashEmbedder, "encode_passages", boom)
    second = pipeline.index_document(text_pdf, cfg)
    assert second is not first
    assert [c.id for c in second.chunks] == [c.id for c in first.chunks]
    assert second.index.emb is not None


def test_ollama_unavailable_message(text_pdf, cfg):
    cfg = {**cfg, "llm": {**cfg["llm"], "backend": "ollama", "host": "http://127.0.0.1:9", "timeout_s": 2}}
    doc = pipeline.index_document(text_pdf, cfg)
    with pytest.raises(pipeline.BackendUnavailable, match="doctor.py"):
        pipeline.answer(doc, "залог", cfg)


def _cli(args, tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(f"llm:\n  backend: mock\nretrieval:\n  dense_model: hash\nchunking:\n  target_words: 30\n  overlap_blocks: 0\ncache_dir: {tmp_path / 'cache'}\n",
                        encoding="utf-8")
    return subprocess.run([sys.executable, "-m", "src.pipeline", *args, "--config", str(cfg_path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_cli_cards(text_pdf, tmp_path):
    p = _cli([str(text_pdf), "что сказано про залог"], tmp_path)
    assert p.returncode == 0, p.stderr
    assert "Цитата" in p.stdout and "Стр. 2" in p.stdout


def test_cli_json_and_not_found(text_pdf, tmp_path):
    p = _cli([str(text_pdf), "что сказано про залог", "--json"], tmp_path)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data[0]["verified"] and data[0]["page"] == 2
    p = _cli([str(text_pdf), "полёт космического корабля на Марс"], tmp_path)
    assert "В документе этого не найдено" in p.stdout
