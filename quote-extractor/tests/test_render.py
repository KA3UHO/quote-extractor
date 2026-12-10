import numpy as np

from src.ingest.loader import load
from src.render import render_highlight


def _yellow(arr):
    r, g, b = arr[..., 0].astype(int), arr[..., 1].astype(int), arr[..., 2].astype(int)
    return (r > 200) & (g > 180) & (b < 170)


def test_highlight_block_on_page2(text_pdf, cfg, tmp_path):
    blocks = load(text_pdf, cfg)
    blk = next(b for b in blocks if b.page == 2 and b.text.startswith("Залог и оплата"))
    dpi = 150
    img = render_highlight(text_pdf, 2, [blk.bbox], blk.page_size, dpi=dpi)
    img.save(tmp_path / "highlight.png")
    arr = np.asarray(img)
    s = img.width / blk.page_size[0]
    x0, y0, x1, y1 = (int(v * s) for v in blk.bbox)
    inside = _yellow(arr[y0:y1, x0:x1])
    assert inside.mean() > 0.3
    mask = np.ones(arr.shape[:2], bool)
    mask[max(y0 - 6, 0):y1 + 6, max(x0 - 6, 0):x1 + 6] = False
    assert _yellow(arr)[mask].sum() == 0
