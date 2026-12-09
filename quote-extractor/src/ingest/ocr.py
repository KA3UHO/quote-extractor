from dataclasses import dataclass

import numpy as np

LANG_MAP = {"ru": "rus", "en": "eng", "de": "deu"}


@dataclass
class OcrBox:
    text: str
    bbox: tuple[float, float, float, float]
    conf: float


class TesseractOCR:
    def __init__(self, cfg: dict):
        langs = cfg.get("ocr", {}).get("langs", ["ru", "en"])
        self.lang = "+".join(LANG_MAP.get(lang, lang) for lang in langs)

    def ocr_image(self, img: np.ndarray) -> list[OcrBox]:
        import pytesseract

        d = pytesseract.image_to_data(img, lang=self.lang, config="--psm 3",
                                      output_type=pytesseract.Output.DICT)
        groups: dict[tuple[int, int], list[int]] = {}
        for i, word in enumerate(d["text"]):
            if word.strip() and float(d["conf"][i]) >= 0:
                groups.setdefault((d["block_num"][i], d["par_num"][i]), []).append(i)
        out = []
        for idx in groups.values():
            lines: dict[int, list[str]] = {}
            for i in idx:
                lines.setdefault(d["line_num"][i], []).append(d["text"][i])
            text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
            x0 = min(d["left"][i] for i in idx)
            y0 = min(d["top"][i] for i in idx)
            x1 = max(d["left"][i] + d["width"][i] for i in idx)
            y1 = max(d["top"][i] + d["height"][i] for i in idx)
            conf = sum(float(d["conf"][i]) for i in idx) / len(idx) / 100
            out.append(OcrBox(text, (float(x0), float(y0), float(x1), float(y1)), conf))
        return out


class PaddleOCREngine:
    def __init__(self, cfg: dict):
        self.lang = "ru" if "ru" in cfg.get("ocr", {}).get("langs", ["ru"]) else "en"
        self._model = None

    def _get(self):
        if self._model is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as e:
                raise RuntimeError("paddleocr не установлен: pip install paddleocr paddlepaddle") from e
            self._model = PaddleOCR(lang=self.lang)
        return self._model

    def ocr_image(self, img: np.ndarray) -> list[OcrBox]:
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        model = self._get()
        out = []
        if hasattr(model, "predict"):
            for res in model.predict(img):
                r = res.json.get("res", res) if hasattr(res, "json") else res
                for text, score, poly in zip(r["rec_texts"], r["rec_scores"], r["rec_polys"], strict=False):
                    p = np.asarray(poly, dtype=float)
                    out.append(OcrBox(text, (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()),
                                      float(score)))
            return out
        for line in (model.ocr(img) or [[]])[0] or []:
            poly, (text, score) = line
            p = np.asarray(poly, dtype=float)
            out.append(OcrBox(text, (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()), float(score)))
        return out


def get_ocr_engine(cfg: dict):
    engine = cfg.get("ocr", {}).get("engine", "tesseract")
    if engine == "paddle":
        return PaddleOCREngine(cfg)
    if engine == "tesseract":
        return TesseractOCR(cfg)
    raise ValueError(f"неизвестный OCR движок: {engine}")
