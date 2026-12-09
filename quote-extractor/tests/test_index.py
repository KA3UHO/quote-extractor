import numpy as np

from src.chunking import chunk
from src.embeddings import HashEmbedder, SentenceTransformerEmbedder, get_embedder
from src.index import HybridIndex, rrf, split_subqueries, tokenize
from src.schemas import Block

TEXTS = [
    "Рецепт борща: свекла, капуста, картофель и мясной бульон варятся два часа.",
    "Задача 3.14 решается методом интегрирования по частям.",
    "Арендатор вносит залог в размере месячной платы до заселения.",
    "Погода в Клагенфурте зимой обычно мягкая и снежная.",
    "Договор можно расторгнуть, уведомив другую сторону за тридцать дней.",
    "Кошка спит на подоконнике и смотрит на птиц.",
]

CONCEPTS = {
    "money": {"залог", "депозит", "плат", "деньг", "обеспечен"},
    "food": {"борщ", "свекл", "капуст", "суп", "рецепт", "еда"},
    "math": {"задач", "интегрирован", "уравнен"},
    "weather": {"погод", "снежн", "климат", "зим"},
    "end": {"расторгнут", "прекращен", "уведом"},
}


class SynonymEmbedder:
    name = "synonym"

    def _enc(self, texts):
        m = np.zeros((len(texts), len(CONCEPTS) + 1), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                for j, words in enumerate(CONCEPTS.values()):
                    if any(tok.startswith(w) or w.startswith(tok) for w in words):
                        m[i, j] += 1
            m[i, -1] = 0.01
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    encode_queries = _enc
    encode_passages = _enc


class BadEmbedder:
    name = "bad"

    def __init__(self, target_idx):
        self.target_idx = target_idx

    def encode_passages(self, texts):
        m = np.eye(len(texts), dtype=np.float32)
        return m

    def encode_queries(self, texts):
        v = np.ones(len(TEXTS), dtype=np.float32)
        v[self.target_idx] = -1.0
        return (v / np.linalg.norm(v))[None, :].repeat(len(texts), 0)


def _cfg(**retr):
    r = {"top_k": 3, "rrf_k": 60, "use_bm25": True, "use_dense": True, "split_subqueries": True}
    r.update(retr)
    return {"chunking": {"target_words": 5, "overlap_blocks": 0, "tokens_per_word": 1.0}, "retrieval": r}


def _chunks(cfg):
    blocks = [Block(id=f"p1_b{i}", page=1, text=t, bbox=(0, 0, 1, 1), source="text_layer")
              for i, t in enumerate(TEXTS)]
    chunks = chunk(blocks, cfg)
    assert len(chunks) == len(TEXTS)
    return chunks


def _target(chunks, needle):
    return next(c for c in chunks if needle in c.text)


def test_tokenize_stems():
    assert tokenize("Залоге") == tokenize("залог")
    assert tokenize("Задача 3.14", stem=False) == ["задача", "3", "14"]


def test_exact_query_bm25_only():
    cfg = _cfg(use_dense=False)
    chunks = _chunks(cfg)
    idx = HybridIndex(chunks, None, cfg)
    res = idx.search("задача 3.14", 3)
    assert res[0][0] is _target(chunks, "3.14")


def test_exact_query_bm25_beats_bad_dense():
    cfg = _cfg()
    chunks = _chunks(cfg)
    target = _target(chunks, "3.14")
    ti = chunks.index(target)
    idx = HybridIndex(chunks, BadEmbedder(ti), cfg)
    dense = [c.id for c, _ in idx.dense_search("задача 3.14", 3)]
    assert target.id not in dense
    assert idx.bm25_search("задача 3.14", 3)[0][0].id == target.id
    hybrid = [c.id for c, _ in idx.search("задача 3.14", 3)]
    assert target.id in hybrid


def test_semantic_query_dense_synonyms():
    cfg = _cfg(use_bm25=False)
    chunks = _chunks(cfg)
    idx = HybridIndex(chunks, SynonymEmbedder(), cfg)
    q = "какой депозит нужно отдать деньгами"
    assert idx.bm25_search(q, 3) == []
    assert idx.dense_search(q, 1)[0][0] is _target(chunks, "залог")
    assert idx.search(q, 1)[0][0] is _target(chunks, "залог")


def test_hash_embedder_word_form():
    cfg = _cfg(use_bm25=False)
    chunks = _chunks(cfg)
    idx = HybridIndex(chunks, HashEmbedder(), cfg)
    assert idx.dense_search("что сказано о залоге", 1)[0][0] is _target(chunks, "залог")


def test_hash_embedder_deterministic_normalized():
    e = HashEmbedder()
    a = e.encode_passages(["договор аренды"])
    b = HashEmbedder().encode_queries(["договор аренды"])
    assert a.shape == (1, 512)
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_rrf_formula():
    res = dict(rrf([["a", "b", "c"], ["b", "d"]], k=60))
    assert np.isclose(res["a"], 1 / 61)
    assert np.isclose(res["b"], 1 / 62 + 1 / 61)
    assert np.isclose(res["c"], 1 / 63)
    assert np.isclose(res["d"], 1 / 62)
    assert rrf([["a", "b", "c"], ["b", "d"]], k=60)[0][0] == "b"


def test_split_subqueries():
    assert split_subqueries("рецепт борща; что сказано про залог") == ["рецепт борща", "что сказано про залог"]
    assert split_subqueries("1. про залог\n2) про расторжение\n- про погоду\n• про кошку") == [
        "про залог", "про расторжение", "про погоду", "про кошку"]
    assert split_subqueries("что сказано про залог") == ["что сказано про залог"]
    assert split_subqueries("сроки оплаты, размер залога") == ["сроки оплаты", "размер залога"]
    assert split_subqueries("залог, аренда") == ["залог, аренда"]
    assert split_subqueries("   ") == ["   "]


def test_search_multi_union_no_dupes():
    cfg = _cfg()
    chunks = _chunks(cfg)
    idx = HybridIndex(chunks, HashEmbedder(), cfg)
    res = idx.search_multi("рецепт борща; что сказано про залог", 2)
    ids = [c.id for c, _ in res]
    assert len(ids) == len(set(ids))
    assert _target(chunks, "борщ").id in ids[:2]
    assert _target(chunks, "залог").id in ids[:2]


def test_save_load(tmp_path):
    cfg = _cfg()
    chunks = _chunks(cfg)
    idx = HybridIndex(chunks, HashEmbedder(), cfg)
    idx.save(tmp_path)
    assert list(tmp_path.glob("emb_*.npy"))
    loaded = HybridIndex.load(tmp_path, HashEmbedder(), cfg)
    assert loaded is not None
    assert [c.model_dump() for c in loaded.chunks] == [c.model_dump() for c in chunks]
    assert np.allclose(loaded.emb, idx.emb)
    assert [c.id for c, _ in loaded.search("залог", 3)] == [c.id for c, _ in idx.search("залог", 3)]
    other = dict(cfg, chunking=dict(cfg["chunking"], target_words=99))
    assert HybridIndex.load(tmp_path, HashEmbedder(), other) is None


def test_get_embedder():
    assert get_embedder({"retrieval": {"dense_model": "none"}}) is None
    assert get_embedder({"retrieval": {"dense_model": "hash", "use_dense": False}}) is None
    assert isinstance(get_embedder({"retrieval": {"dense_model": "hash"}}), HashEmbedder)
    st = get_embedder({"retrieval": {"dense_model": "intfloat/multilingual-e5-small"}})
    assert isinstance(st, SentenceTransformerEmbedder) and st._q_prefix == "query: "
    assert get_embedder({"retrieval": {"dense_model": "BAAI/bge-m3"}})._q_prefix == ""


def _bm25_index(texts):
    cfg = _cfg(use_dense=False)
    blocks = [Block(id=f"p1_b{i}", page=1, text=t, bbox=(0, 0, 1, 1), source="text_layer")
              for i, t in enumerate(texts)]
    chunks = chunk(blocks, cfg)
    assert len(chunks) == len(texts)
    return chunks, HybridIndex(chunks, None, cfg)


def test_bm25_single_chunk_finds():
    chunks, idx = _bm25_index([TEXTS[2]])
    assert [c for c, _ in idx.bm25_search("залог", 3)] == chunks


def test_bm25_two_chunks_shared_term_finds():
    chunks, idx = _bm25_index(["Залог платит арендатор.", "Залог возвращают при выезде."])
    hits = idx.bm25_search("залог", 3)
    assert {c.id for c, _ in hits} == {c.id for c in chunks}
    assert idx.bm25_search("залог выезде", 3)[0][0] is chunks[1]
