import hashlib

import numpy as np

from src.index import tokenize


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.md5(feat.encode()).digest()[:8], "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 == 0 else -1.0

    def _encode(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for stem in tokenize(t):
                idx, sign = self._bucket("w:" + stem)
                m[i, idx] += 2.0 * sign
                padded = f"#{stem}#"
                for k in range(len(padded) - 2):
                    idx, sign = self._bucket("g:" + padded[k:k + 3])
                    m[i, idx] += sign
        return _l2(m)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None
        e5 = "e5" in model_name.lower()
        self._q_prefix = "query: " if e5 else ""
        self._p_prefix = "passage: " if e5 else ""

    def _get(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name)
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        emb = self._get().encode(texts, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._q_prefix + t for t in texts])

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._p_prefix + t for t in texts])


def get_embedder(cfg: dict):
    r = cfg.get("retrieval", {})
    if not r.get("use_dense", True):
        return None
    model = str(r.get("dense_model") or "none")
    if model.lower() == "none":
        return None
    if model.lower() == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(model)
