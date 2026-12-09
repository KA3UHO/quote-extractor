import pytest

from eval import metrics as M
from src.schemas import ResultItem

DOC = "Первый абзац про аренду.\nЗалог составляет 30000 рублей.\nСрок аренды 11 месяцев."


def _r(quote):
    return ResultItem(summary="", quote=quote, page=1, bboxes=[(1, (0, 0, 1, 1))], chunk_ids=["c1"], verified=True)


def test_hit_at_k():
    chunks = ["совсем другое", "Залог составляет 30000 рублей. Срок"]
    assert M.hit_at_k(chunks, "Залог составляет 30000 рублей.", k=2)
    assert not M.hit_at_k(chunks, "Залог составляет 30000 рублей.", k=1)
    assert M.hit_at_k(["Залог составляет 30000"], "Залог составляет 30000 рублей.")
    assert not M.hit_at_k(["Залог"], "Залог составляет 30000 рублей.")


def test_recall_at_k_union():
    gold = "aaaa bbbb cccc dddd"
    assert M.recall_at_k(["aaaa bbbb", "cccc dddd"], gold) == pytest.approx(18 / 19)
    assert M.recall_at_k([gold], gold) == 1.0
    assert M.recall_at_k([], gold) == 0.0


def test_char_iou():
    assert M.char_iou("Залог составляет 30000 рублей.", "Залог составляет 30000 рублей.", DOC) == 1.0
    assert M.char_iou("Залог", "рублей.", DOC) == 0.0
    a, b = "Залог составляет", "составляет 30000"
    inter, union = len("составляет"), len("Залог составляет 30000")
    assert M.char_iou(a, b, DOC) == pytest.approx(inter / union)
    assert M.char_iou("нет такого", "Залог", DOC) == 0.0


def test_char_iou_whitespace_and_multipart():
    assert M.char_iou("Залог   составляет\n30000 рублей.", "Залог составляет 30000 рублей.", DOC) == 1.0
    q = "Первый абзац про аренду.\n\nСрок аренды 11 месяцев."
    assert M.char_iou(q, "Срок аренды 11 месяцев.", DOC) == pytest.approx(23 / (24 + 23))


def test_fuzzy_locate():
    assert M.char_iou("Залог состовляет 30000 рублей.", "Залог составляет 30000 рублей.", DOC) == 0.0
    assert M.char_iou("Залог состовляет 30000 рублей.", "Залог составляет 30000 рублей.", DOC, fuzzy=True) == 1.0


def test_quote_exact_and_answer_match():
    res = [_r("Залог составляет 30000 рублей."), _r("выдумка")]
    assert M.quote_exact(res, DOC) == 0.5
    assert M.quote_exact([], DOC) is None
    assert M.answer_match(res, "Залог составляет 30000 рублей.", DOC)
    assert not M.answer_match(res, "Срок аренды 11 месяцев.", DOC)
    assert M.answer_match(res, ["Срок аренды 11 месяцев.", "Залог составляет 30000 рублей."], DOC)


def test_refusal_cer_percentile_memory():
    assert M.refusal_accuracy([True, True, False, True]) == 0.75
    assert M.refusal_accuracy([]) is None
    assert M.cer("абв", "абв") == 0.0
    assert M.cer("абг", "абв") == pytest.approx(1 / 3)
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3.0
    assert M.percentile([], 95) is None
    with M.PeakRSS(interval=0.01) as m:
        _ = [0] * 100000
    assert m.peak > 0
    assert M.ru_maxrss_bytes() > 10 * 2**20
