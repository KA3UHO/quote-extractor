from pathlib import Path

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.fonts import cyrillic_font_path

HEADER = "ООО Ромашка - типовой договор"
FOOTER = "Конфиденциально"

PAGES = [
    [
        "Договор аренды квартиры",
        "Арендодатель передаёт Арендатору квартиру по адресу ул. Ленина, д. 5 во временное пользование.",
        "Срок аренды составляет 11 месяцев с даты подписания договора.",
    ],
    [
        "Залог и оплата",
        "Арендатор вносит залог в размере 30000 рублей. Залог возвращается в течение 10 дней после окончания аренды при отсутствии повреждений.",
        "Ежемесячная плата составляет 45000 рублей и вносится до 5 числа каждого месяца.",
    ],
    [
        "Сборник задач",
        "Задача 3.14. Найдите площадь круга радиусом 2 см.",
        "Рецепт борща: свёкла, капуста, картофель, морковь и лук варятся в мясном бульоне около двух часов.",
    ],
]

PHOTO_LINES = [
    "Инструкция по технике безопасности",
    "Перед началом работы проверьте заземление.",
    "Запрещается работать без защитных очков.",
]


def make_text_pdf(path: Path, pages: list[list[str]] = PAGES) -> Path:
    doc = fitz.open()
    font = cyrillic_font_path()
    for paras in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname="cyr", fontfile=font)
        page.insert_text((50, 40), HEADER, fontname="cyr", fontsize=9)
        y = 90
        for i, para in enumerate(paras):
            size = 16 if i == 0 else 12
            rect = fitz.Rect(50, y, 545, y + 120)
            page.insert_textbox(rect, para, fontname="cyr", fontsize=size)
            y += 130
        page.insert_text((50, 815), FOOTER, fontname="cyr", fontsize=9)
    doc.save(str(path))
    doc.close()
    return path


def render_lines_image(lines: list[str], width: int = 1600, size: int = 40) -> Image.Image:
    font = ImageFont.truetype(cyrillic_font_path(), size)
    h = 120 + len(lines) * (size + 30)
    img = Image.new("L", (width, h), 255)
    draw = ImageDraw.Draw(img)
    y = 60
    for line in lines:
        draw.text((60, y), line, fill=0, font=font)
        y += size + 30
    return img


def make_scan_pdf(path: Path, pages: list[list[str]] = PAGES, dpi: int = 200) -> Path:
    doc = fitz.open()
    for paras in pages:
        img = render_lines_image(paras[:1] + [p[:60] for p in paras[1:]])
        pix_path = path.with_suffix(".tmp.png")
        img.save(pix_path)
        page = doc.new_page(width=img.width * 72 / dpi, height=img.height * 72 / dpi)
        page.insert_image(page.rect, filename=str(pix_path))
        pix_path.unlink()
    doc.save(str(path))
    doc.close()
    return path


def make_photo(path: Path, lines: list[str] = PHOTO_LINES, angle: float = 2.5, noise: float = 12.0) -> Path:
    img = render_lines_image(lines)
    img = img.rotate(angle, expand=True, fillcolor=255)
    arr = np.asarray(img).astype(np.float32)
    rng = np.random.default_rng(0)
    arr = np.clip(arr * 0.85 + 20 + rng.normal(0, noise, arr.shape), 0, 255).astype(np.uint8)
    Image.fromarray(arr).filter(ImageFilter.GaussianBlur(0.6)).save(path)
    return path
