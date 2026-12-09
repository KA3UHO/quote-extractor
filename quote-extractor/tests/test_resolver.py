import random

from src.resolver import doc_text_of, normalize_ws, resolve_all, truncate
from src.schemas import ModelItem, ModelOutput
from tests._qe_helpers import DOC, make_blocks, make_chunks


def setup(size=2, overlap=1):
    blocks = make_blocks(DOC)
    chunks = make_chunks(blocks, size, overlap)
    return blocks, chunks


def cfg(mode="chunk_ids", max_chars=1500):
    return {"quote": {"mode": mode, "max_chars": max_chars}}


def test_chunk_quote_without_duplicate_blocks():
    blocks, chunks = setup()
    res = resolve_all(ModelOutput(items=[ModelItem(summary="s", chunk_ids=["c0", "c1"])]), chunks, blocks, cfg())
    r = res[0]
    assert r.quote == "\n".join(DOC[0])
    assert r.verified and r.page == 1 and len(r.bboxes) == 3


def test_hallucinated_chunk_id_dropped():
    blocks, chunks = setup()
    out = ModelOutput(items=[ModelItem(summary="a", chunk_ids=["c999"]),
                             ModelItem(summary="b", chunk_ids=["c999", "c2"])])
    res = resolve_all(out, chunks, blocks, cfg())
    assert len(res) == 1 and res[0].chunk_ids == ["c2"]


def test_span_mode_valid_and_bad_span_falls_back():
    blocks, chunks = setup()
    c = chunks[0]
    s = c.text.index("Арендатор")
    e = c.text.index("рублей.") + len("рублей.")
    res = resolve_all(ModelOutput(items=[ModelItem(summary="s", chunk_ids=["c0"], span_start=s, span_end=e)]),
                      chunks, blocks, cfg("span"))
    assert res[0].quote == "Арендатор вносит залог в размере 50 000 рублей."
    assert res[0].bboxes == [(1, blocks[1].bbox)] and res[0].verified
    for bad in [(-1, 5), (5, 5), (10, 10_000), (None, 4)]:
        r = resolve_all(ModelOutput(items=[ModelItem(summary="s", chunk_ids=["c0"], span_start=bad[0],
                                                     span_end=bad[1])]), chunks, blocks, cfg("span"))
        assert r[0].quote == c.text and r[0].verified


def test_truncate_by_sentence():
    text = "Первое предложение. Второе предложение длинное. Третье."
    assert truncate(text, 30) == "Первое предложение."
    assert truncate("одно очень длинное предложение без точки", 20) == "одно очень длинное"
    blocks, chunks = setup()
    r = resolve_all(ModelOutput(items=[ModelItem(summary="s", chunk_ids=["c1"])]), chunks, blocks, cfg(max_chars=60))
    assert r[0].quote == "Арендатор вносит залог в размере 50 000 рублей."
    assert r[0].bboxes == [(1, blocks[1].bbox)]


def test_generated_mode_verification():
    blocks, chunks = setup()
    good = ModelItem(summary="s", chunk_ids=["c4"], quote="Ремонт  за счёт\nарендатора не производится.")
    bad = ModelItem(summary="s", chunk_ids=["c4"], quote="Ремонт за счет арендатора не производится.")
    res = resolve_all(ModelOutput(items=[good, bad]), chunks, blocks, cfg("generated"))
    assert [r.verified for r in res] == [True, False]


def test_dedup_same_quotes():
    blocks, chunks = setup()
    out = ModelOutput(items=[ModelItem(summary="a", chunk_ids=["c0"]), ModelItem(summary="b", chunk_ids=["c0"])])
    assert len(resolve_all(out, chunks, blocks, cfg())) == 1


def test_property_quote_is_substring():
    rng = random.Random(1234)
    blocks, _ = setup()
    doc = normalize_ws(doc_text_of(blocks))
    for _ in range(200):
        size = rng.randint(1, 3)
        chunks = make_chunks(blocks, size, rng.randint(0, size - 1))
        ids_pool = [c.id for c in chunks] + ["c404", "x"]
        mode = rng.choice(["chunk_ids", "span"])
        picked = rng.sample(ids_pool, rng.randint(1, 3))
        s, e = rng.randint(-5, 150), rng.randint(-5, 150)
        item = ModelItem(summary="s", chunk_ids=picked, span_start=s, span_end=e)
        res = resolve_all(ModelOutput(items=[item]), chunks, blocks, cfg(mode, rng.choice([40, 120, 1500])))
        for r in res:
            assert r.verified
            for part in r.quote.split("\n\n"):
                assert normalize_ws(part) in doc
            assert r.bboxes and r.page == r.bboxes[0][0]


def test_narrow_picks_matching_paragraph():
    blocks, chunks = setup(size=3, overlap=0)
    doc = normalize_ws(doc_text_of(blocks))
    item = ModelItem(summary="размер залога", chunk_ids=["c0"])
    r = resolve_all(ModelOutput(items=[item]), chunks, blocks, cfg(), query="Какой залог?")[0]
    assert r.quote == blocks[1].text
    assert r.bboxes == [(1, blocks[1].bbox)] and r.page == 1
    assert normalize_ws(r.quote) in doc and r.verified


def test_narrow_without_matches_keeps_whole_chunk():
    blocks, chunks = setup(size=3, overlap=0)
    item = ModelItem(summary="zzz", chunk_ids=["c0"])
    r = resolve_all(ModelOutput(items=[item]), chunks, blocks, cfg(), query="qqq")[0]
    assert r.quote == chunks[0].text and len(r.bboxes) == 3


def test_narrow_disabled_keeps_whole_chunk():
    blocks, chunks = setup(size=3, overlap=0)
    c = {"quote": {"mode": "chunk_ids", "max_chars": 1500, "narrow": False}}
    r = resolve_all(ModelOutput(items=[ModelItem(summary="залог", chunk_ids=["c0"])]), chunks, blocks, c,
                    query="залог")[0]
    assert r.quote == chunks[0].text
