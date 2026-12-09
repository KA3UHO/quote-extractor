from pathlib import Path

from PIL import Image, ImageDraw

from src.ingest.loader import IMAGE_EXT, page_image

FILL = (255, 230, 0, 90)
BORDER = (230, 170, 0, 255)


def _scale(path: Path, img: Image.Image, page_size, dpi: int) -> tuple[float, float]:
    if path.suffix.lower() in IMAGE_EXT:
        if page_size:
            return img.width / page_size[0], img.height / page_size[1]
        return 1.0, 1.0
    if page_size:
        return img.width / page_size[0], img.height / page_size[1]
    return dpi / 72, dpi / 72


def render_highlight(path, page: int, bboxes_on_page, page_size=None, dpi: int = 150) -> Image.Image:
    path = Path(path)
    img = page_image(path, page, dpi=dpi).convert("RGBA")
    sx, sy = _scale(path, img, page_size, dpi)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width = max(2, round(img.width / 400))
    for x0, y0, x1, y1 in bboxes_on_page:
        box = (x0 * sx - 2, y0 * sy - 2, x1 * sx + 2, y1 * sy + 2)
        draw.rectangle(box, fill=FILL, outline=BORDER, width=width)
    return Image.alpha_composite(img, overlay).convert("RGB")
