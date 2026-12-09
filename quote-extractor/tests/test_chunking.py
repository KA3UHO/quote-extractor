from src.chunking import chunk
from src.schemas import Block


def _blocks(texts, page=1):
    return [Block(id=f"p{page}_b{i}", page=page, text=t, bbox=(0, 0, 1, 1), source="text_layer")
            for i, t in enumerate(texts)]


def _cfg(target=20, overlap=1, tpw=1.0):
    return {"chunking": {"target_words": target, "overlap_blocks": overlap, "tokens_per_word": tpw}}


def _check_offsets(chunks, blocks):
    by_id = {b.id: b for b in blocks}
    for c in chunks:
        assert c.id.startswith("c")
        for bid, s, e in c.block_offsets:
            assert c.text[s:e] in by_id[bid].text
            assert c.text[s:e].strip()


def test_offsets_exact_and_ids():
    blocks = _blocks([f"слово{i} " * 8 + f"конец{i}" for i in range(6)])
    chunks = chunk(blocks, _cfg())
    assert [c.id for c in chunks] == [f"c{i}" for i in range(1, len(chunks) + 1)]
    by_id = {b.id: b for b in blocks}
    for c in chunks:
        for bid, s, e in c.block_offsets:
            assert c.text[s:e] == by_id[bid].text
        assert c.text == "\n".join(by_id[b].text for b, _, _ in c.block_offsets)


def test_overlap_one_block():
    blocks = _blocks(["a b c d e f g h i j"] * 6)
    chunks = chunk(blocks, _cfg(target=20, overlap=1))
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.block_ids[-1] == nxt.block_ids[0]
    covered = {b for c in chunks for b in c.block_ids}
    assert covered == {b.id for b in blocks}


def test_no_overlap():
    blocks = _blocks(["a b c d e f g h i j"] * 6)
    chunks = chunk(blocks, _cfg(target=20, overlap=0))
    ids = [b for c in chunks for b in c.block_ids]
    assert len(ids) == len(set(ids)) == 6


def test_long_block_split_by_sentences():
    long_text = " ".join(f"Предложение номер {i} про аренду квартиры." for i in range(30))
    blocks = _blocks(["Короткий вводный абзац.", long_text, "Финал."])
    chunks = chunk(blocks, _cfg(target=20, overlap=0))
    long_id = blocks[1].id
    pieces = [(c, s, e) for c in chunks for bid, s, e in c.block_offsets if bid == long_id]
    assert len(pieces) > 1
    for c, s, e in pieces:
        assert c.text[s:e] in long_text
        assert len(c.text[s:e].split()) <= 20
    assert "".join(c.text[s:e] for c, s, e in pieces).replace(" ", "") == long_text.replace(" ", "")
    _check_offsets(chunks, blocks)


def test_pages_span():
    blocks = _blocks(["a b c"], page=1) + _blocks(["d e f"], page=2)
    chunks = chunk(blocks, _cfg(target=50))
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)

