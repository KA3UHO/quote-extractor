import pytest

from src.extractor import SYSTEM_PROMPT, build_user_prompt, extract
from src.llm import MockBackend
from src.schemas import ModelOutput
from tests._qe_helpers import DOC, make_blocks, make_chunks


@pytest.fixture
def chunks():
    return make_chunks(make_blocks(DOC), size=2, overlap=1)


def cfg(mode="chunk_ids"):
    return {"quote": {"mode": mode, "max_chars": 1500}}


def test_user_prompt_format(chunks):
    p = build_user_prompt("залог", chunks[:2])
    assert p.startswith("Запрос: залог\n\nФрагменты:\n[c0] Договор аренды")
    assert f"\n\n[c1] {chunks[1].text}" in p
    assert "Не копируй и не пересказывай цитаты" in SYSTEM_PROMPT


@pytest.mark.parametrize("query,expect", [
    ("размер залога", "c0"),
    ("срок аренды", "c1"),
    ("арендная плата", "c2"),
    ("домашние животные", "c3"),
    ("ремонт за счёт арендатора", "c4"),
])
def test_five_synthetic_examples_valid(chunks, query, expect):
    llm = MockBackend()
    out = extract(query, chunks, llm, cfg())
    assert isinstance(out, ModelOutput) and out.items
    assert any(expect in it.chunk_ids for it in out.items)
    ModelOutput.model_validate(out.model_dump())
    assert llm.calls[0][2]["required"] == ["items"]


def test_no_answer_empty(chunks):
    assert extract("курс биткоина на бирже", chunks, MockBackend(), cfg()).items == []


def test_invalid_model_output_gives_empty(chunks):
    out = extract("залог", chunks, MockBackend([{"items": [{"summary": 5}]}]), cfg())
    assert out.items == []


def test_span_and_generated_modes(chunks):
    out = extract("размер залога", chunks, MockBackend(), cfg("span"))
    it = out.items[0]
    text = next(c.text for c in chunks if c.id == it.chunk_ids[0])
    assert "залог" in text[it.span_start:it.span_end].lower()
    out = extract("ремонт за счёт арендатора", chunks, MockBackend(), cfg("generated"))
    assert out.items[0].quote and "ё" not in out.items[0].quote
