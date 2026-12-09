import json
import shutil

import pytest

from eval.gold import make_docs as md


def _row(quote):
    return {"doc": "my.pdf", "question": "залог", "answerable": True, "gold_quote": quote,
            "gold_page": 2, "type": "exact"}


@pytest.fixture
def gold_dir(tmp_path):
    md.make_docs(tmp_path / "docs")
    shutil.copy(tmp_path / "docs" / "lease.pdf", tmp_path / "docs" / "my.pdf")
    return tmp_path


def _write(gold_dir, user_row):
    rows = [r for r in md.gold_rows() if not r.get("ocr")] + [user_row]
    (gold_dir / "gold.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                         encoding="utf-8")


def _rows(gold_dir):
    return [json.loads(x) for x in (gold_dir / "gold.jsonl").read_text(encoding="utf-8").splitlines()]


def test_check_keeps_user_row_and_passes(gold_dir):
    _write(gold_dir, _row(md.LEASE[1][2]))
    before = (gold_dir / "gold.jsonl").read_text(encoding="utf-8")
    assert md.main(["--check"], gold_dir) == 0
    assert (gold_dir / "gold.jsonl").read_text(encoding="utf-8") == before


def test_check_fails_on_wrong_quote(gold_dir):
    _write(gold_dir, _row("Такой фразы в договоре нет."))
    assert md.main(["--check"], gold_dir) == 1
    assert _rows(gold_dir)[-1]["doc"] == "my.pdf"


def test_check_creates_missing_builtin_docs(gold_dir):
    _write(gold_dir, _row(md.LEASE[1][2]))
    (gold_dir / "docs" / "manual.pdf").unlink()
    assert md.main(["--check"], gold_dir) == 0
    assert (gold_dir / "docs" / "manual.pdf").exists()


def test_regeneration_keeps_user_rows_last(gold_dir):
    user = _row(md.LEASE[1][2])
    _write(gold_dir, user)
    assert md.main([], gold_dir) == 0
    rows = _rows(gold_dir)
    assert rows[:-1] == md.gold_rows()
    assert rows[-1] == user
    assert (gold_dir / "docs" / "my.pdf").exists()
