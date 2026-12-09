import pymupdf

from src.ingest import loader
from src.ingest.vlm import apply_vlm_fallback, garbage_ratio, needs_fallback
from src.schemas import Block


class FakeVision:
    def __init__(self):
        self.calls = 0

    def transcribe(self, image_png, prompt):
        self.calls += 1
        assert image_png[:4] == b"\x89PNG" and "дословно" in prompt
        return "Залог 30000 рублей.\n\nОплата до 5 числа."


def _pdf(tmp_path, n=3):
    p = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    for _ in range(n):
        doc.new_page(width=595, height=842)
    doc.save(p)
    return p


def _b(page, text, conf, source="ocr"):
    return Block(id="", page=page, text=text, bbox=(10, 10, 100, 30), source=source, confidence=conf,
                 page_size=(595, 842))


def test_needs_fallback(cfg):
    assert needs_fallback([], cfg)
    assert needs_fallback([_b(1, "Нормальный текст", 0.3)], cfg)
    assert needs_fallback([_b(1, "~~|}{¤¤§§ ▒▒░░ ab", 0.9)], cfg)
    assert not needs_fallback([_b(1, "Арендатор вносит залог.", 0.9)], cfg)
    assert not needs_fallback([_b(1, "x", None, "text_layer")], cfg)
    assert garbage_ratio("Обычный текст, 123.") == 0


def test_apply_replaces_bad_pages(tmp_path, cfg):
    path = _pdf(tmp_path)
    good = _b(2, "Арендатор вносит залог.", 0.95)
    blocks = [_b(1, "мусор", 0.2), good]
    v = FakeVision()
    out = apply_vlm_fallback(path, blocks, cfg, v)
    assert v.calls == 2
    assert [b.page for b in out] == [1, 1, 2, 3, 3]
    vlm = [b for b in out if b.source == "vlm"]
    assert vlm[0].text == "Залог 30000 рублей." and vlm[0].bbox == (0.0, 0.0, 595.0, 842.0)
    assert good in out


def test_load_uses_fallback_only_when_enabled(tmp_path, cfg, monkeypatch):
    path = _pdf(tmp_path, 1)
    monkeypatch.setattr(loader, "_extract", lambda p, c: [_b(1, "ш", 0.1)])
    off = loader.load(path, cfg)
    assert [b.source for b in off] == ["ocr"]
    cfg["vlm_fallback"]["enabled"] = True
    on = loader.load(path, cfg, vision=FakeVision())
    assert [b.source for b in on] == ["vlm", "vlm"] and on[0].id == "p1_b0"
