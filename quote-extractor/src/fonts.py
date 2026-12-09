import os
from pathlib import Path

CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def cyrillic_font_path() -> str:
    env = os.environ.get("QE_FONT")
    if env and Path(env).exists():
        return env
    for p in CANDIDATES:
        if Path(p).exists():
            return p
    raise FileNotFoundError("Не найден TTF-шрифт с кириллицей, укажите путь в переменной QE_FONT")
