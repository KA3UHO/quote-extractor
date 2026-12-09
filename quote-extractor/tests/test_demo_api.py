import base64
import io
from types import SimpleNamespace

import pymupdf
from fastapi.testclient import TestClient
from PIL import Image

from src import demo_api
from src.schemas import ResultItem


def test_extract_highlights_every_match_on_every_page(tmp_path, monkeypatch):
    with pymupdf.open() as doc:
        for _ in range(2):
            doc.new_page(width=144, height=144)
        pdf = doc.tobytes()

    boxes = [(1, (10, 12, 50, 24)), (1, (10, 40, 50, 52)), (2, (65, 70, 110, 82))]

    def result(name, highlights):
        return ResultItem(summary=name, quote=name, page=highlights[0][0],
                          bboxes=highlights, verified=True, chunk_ids=[])

    # Две цитаты на странице 1, одна из них продолжается на странице 2.
    items = [result("first", boxes[:1]), result("second", boxes[1:])]
    document = SimpleNamespace(blocks=[SimpleNamespace(page=p, page_size=(144, 144)) for p in (1, 2)])
    monkeypatch.setattr(demo_api.pipeline, "index_document", lambda path, cfg: document)
    monkeypatch.setattr(demo_api.pipeline, "answer", lambda doc, prompt, cfg: SimpleNamespace(results=items))

    with TestClient(demo_api.create_app(tmp_path / "cache")) as client:
        response = client.post("/extract", data={"prompt": "find both"}, files={"file": ("test.pdf", pdf)})
        assert response.status_code == 200
        assert len(response.json()["items"]) == 2
        previews = {
            preview["page"]: Image.open(io.BytesIO(base64.b64decode(preview["jpeg"])))
            for preview in response.json()["page_previews"]
        }
        assert list(previews) == [1, 2]
        for page, (x0, y0, x1, y1) in boxes:
            img = previews[page]
            pixel = img.getpixel((round((x0 + x1) * img.width / 288), round((y0 + y1) * img.height / 288)))
            assert pixel[0] > 220 and pixel[1] > 200 and pixel[2] < 200
        assert all(channel > 245 for channel in previews[1].getpixel((260, 260)))

        items.clear()
        response = client.post("/extract", data={"prompt": "missing"}, files={"file": ("test.pdf", pdf)})
        assert response.json() == {"items": [], "page_previews": []}
