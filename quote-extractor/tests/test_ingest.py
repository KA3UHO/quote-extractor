import pymupdf
import pytest

from src.ingest import loader, pdf_text
from src.ingest import ocr as ocr_mod
from src.ingest.normalize import cer, normalize_text, remove_running_headers
from src.schemas import Block
from tests.fixtures import FOOTER, HEADER, PHOTO_LINES


def _inside(b: Block):
    w, h = b.page_size
    x0, y0, x1, y1 = b.bbox
    return 0 <= x0 < x1 <= w + 0.5 and 0 <= y0 < y1 <= h + 0.5


def test_hyphen_join():
    assert normalize_text("пере-\nнос слова") == "перенос слова"
    assert normalize_text("пере­\n  нос") == "перенос"


def test_soft_hyphen_and_spaces():
    assert normalize_text("до ­ после") == "до - после"
    assert normalize_text("сло­во") == "слово"
    assert normalize_text("a   b\nc\t d") == "a b c d"


def test_running_headers_single_page_kept():
    b = Block(id="", page=1, text="Шапка", bbox=(0, 0, 10, 10), source="text_layer", page_size=(100, 1000))
    assert remove_running_headers([b]) == [b]


def test_running_headers_digits_normalized():
    blocks = [Block(id="", page=p, text=f"Стр. {p}", bbox=(0, 950, 10, 990), source="text_layer",
                    page_size=(100, 1000)) for p in (1, 2, 3)]
    body = Block(id="", page=1, text="Стр. 1", bbox=(0, 500, 10, 510), source="text_layer", page_size=(100, 1000))
    assert remove_running_headers(blocks + [body]) == [body]


def test_cer():
    assert cer("abc", "abc") == 0
    assert cer("abd", "abc") == pytest.approx(1 / 3)


def test_text_pdf(text_pdf, cfg):
    blocks = loader.load(text_pdf, cfg)
    assert blocks and all(b.source == "text_layer" for b in blocks)
    assert all(_inside(b) for b in blocks)
    assert all(b.page_size == (595, 842) for b in blocks)
    assert not any(HEADER in b.text or FOOTER in b.text for b in blocks)
    hits = [b for b in blocks if "Залог и оплата" in b.text]
    assert hits and hits[0].page == 2
    with pymupdf.open(text_pdf) as doc:
        r = pymupdf.Rect(hits[0].bbox)
        assert "Залог" in doc[1].get_textbox(r)
    assert len({b.id for b in blocks}) == len(blocks)
    assert blocks[0].id == "p1_b0"


def test_cache_text_pdf(text_pdf, cfg, monkeypatch):
    first = loader.load(text_pdf, cfg)
    calls = []
    orig = pdf_text.extract_page_blocks
    monkeypatch.setattr(pdf_text, "extract_page_blocks", lambda *a: calls.append(1) or orig(*a))
    assert loader.load(text_pdf, cfg) == first
    assert not calls


@pytest.mark.tesseract
def test_scan_pdf_ocr(scan_pdf, cfg):
    blocks = loader.load(scan_pdf, cfg)
    assert blocks and all(b.source == "ocr" for b in blocks)
    with pymupdf.open(scan_pdf) as doc:
        sizes = [(p.rect.width, p.rect.height) for p in doc]
    for b in blocks:
        assert b.page_size == sizes[b.page - 1]
        assert _inside(b)
        assert 0 <= b.confidence <= 1
    assert any("Залог" in b.text and b.page == 2 for b in blocks)


@pytest.mark.tesseract
def test_photo_cer(photo, cfg):
    blocks = loader.load(photo, cfg)
    assert all(b.page == 1 and _inside(b) for b in blocks)
    hyp = " ".join(b.text for b in sorted(blocks, key=lambda b: b.bbox[1]))
    ref = " ".join(PHOTO_LINES)
    assert cer(hyp, ref) < 0.10, hyp
    assert loader.ocr_mean_confidence(blocks, 1) > 0.5


@pytest.mark.tesseract
def test_photo_cache(photo, cfg, monkeypatch):
    first = loader.load(photo, cfg)
    calls = []
    orig = ocr_mod.TesseractOCR.ocr_image
    monkeypatch.setattr(ocr_mod.TesseractOCR, "ocr_image", lambda self, img: calls.append(1) or orig(self, img))
    assert loader.load(photo, cfg) == first
    assert not calls
    cfg["ocr"]["dpi"] = 300
    loader.load(photo, cfg)
    assert calls


def test_page_helpers(text_pdf, photo):
    assert loader.page_count(text_pdf) == 3
    assert loader.page_image(text_pdf, 2, dpi=72).size == (595, 842)
    assert loader.page_count(photo) == 1
