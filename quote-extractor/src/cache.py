import hashlib
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_cache_dir(path: str | Path, cfg: dict) -> Path:
    d = Path(cfg.get("cache_dir", ".cache")) / file_sha256(path)
    d.mkdir(parents=True, exist_ok=True)
    return d


def config_key(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]
