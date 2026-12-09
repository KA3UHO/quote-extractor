import cv2
import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0) -> float:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    small = cv2.resize(bw, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if cv2.countNonZero(small) < 50:
        return 0.0
    center = (small.shape[1] / 2, small.shape[0] / 2)
    best, best_score = 0.0, -1.0
    for coarse in (np.arange(-max_angle, max_angle + 0.01, 0.5), None):
        angles = coarse if coarse is not None else np.arange(best - 0.5, best + 0.51, 0.1)
        for a in angles:
            m = cv2.getRotationMatrix2D(center, float(a), 1.0)
            rot = cv2.warpAffine(small, m, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
            score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
            if score > best_score:
                best, best_score = float(a), score
    return best if abs(best) >= 0.1 else 0.0


def preprocess(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray | None]:
    if not cfg.get("ocr", {}).get("preprocess", True):
        return img, None
    gray = _gray(img)
    angle = estimate_skew(gray)
    m = None
    if angle:
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    gray = cv2.fastNlMeansDenoising(gray, None, 10)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray, m


def invert_bbox(bbox, m: np.ndarray | None):
    if m is None:
        return tuple(float(v) for v in bbox)
    inv = cv2.invertAffineTransform(m)
    x0, y0, x1, y1 = bbox
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], dtype=np.float64)
    t = pts @ inv.T
    return (float(t[:, 0].min()), float(t[:, 1].min()), float(t[:, 0].max()), float(t[:, 1].max()))
