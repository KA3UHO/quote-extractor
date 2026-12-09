import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKAGES = {
    "pydantic": "pydantic",
    "pyyaml": "yaml",
    "numpy": "numpy",
    "pymupdf": "pymupdf",
    "pillow": "PIL",
    "opencv-python-headless": "cv2",
    "pytesseract": "pytesseract",
    "rank-bm25": "rank_bm25",
    "snowballstemmer": "snowballstemmer",
    "httpx": "httpx",
    "psutil": "psutil",
    "gradio": "gradio",
    "reportlab": "reportlab",
}
MAIN_MODEL = "qwen3:1.7b"
OPTIONAL_MODELS = ["qwen3:0.6b", "qwen3:4b", "qwen2.5vl:3b"]
DENSE_MODEL = "BAAI/bge-m3"
MIN_RAM_GB = 8
MIN_DISK_GB = 15
PIP_FIX = f"{Path(sys.executable).name} -m pip install -e \".[dev,dense,plots]\""


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    required: bool = True


def is_windows() -> bool:
    return sys.platform.startswith("win")


def tesseract_fix() -> str:
    if sys.platform == "darwin":
        return "brew install tesseract tesseract-lang"
    if is_windows():
        return "winget install UB-Mannheim.TesseractOCR (при установке отметить Russian) или choco install tesseract"
    return "sudo apt install tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng"


def load_host(config_path: Path = ROOT / "config.yaml") -> str:
    try:
        import yaml

        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        return (cfg.get("llm") or {}).get("host") or "http://localhost:11434"
    except Exception:
        return "http://localhost:11434"


def check_python(version=None) -> Check:
    v = version or sys.version_info
    ok = tuple(v[:2]) >= (3, 11)
    return Check("Python >= 3.11", ok, f"{v[0]}.{v[1]}.{v[2]}",
                 "" if ok else "установите Python 3.11+ (https://www.python.org/downloads/) и пересоздайте .venv")


def check_packages(importer=importlib.import_module) -> Check:
    missing = []
    for dist, mod in PACKAGES.items():
        try:
            importer(mod)
        except Exception:
            missing.append(dist)
    if missing:
        return Check("Пакеты из pyproject", False, "не импортируются: " + ", ".join(missing), PIP_FIX)
    return Check("Пакеты из pyproject", True, f"{len(PACKAGES)} пакетов импортируются")


def check_tesseract(which=shutil.which, run=subprocess.run) -> list[Check]:
    path = which("tesseract")
    if not path:
        return [Check("tesseract в PATH", False, "не найден", tesseract_fix()),
                Check("tesseract: языки rus+eng", False, "tesseract не найден", tesseract_fix())]
    found = Check("tesseract в PATH", True, path)
    try:
        out = run([path, "--list-langs"], capture_output=True, text=True, timeout=20)
        langs = {x.strip() for x in (out.stdout + out.stderr).splitlines()[1:] if x.strip()}
    except Exception as e:
        return [found, Check("tesseract: языки rus+eng", False, f"--list-langs упал: {e}", tesseract_fix())]
    miss = [x for x in ("rus", "eng") if x not in langs]
    if miss:
        return [found, Check("tesseract: языки rus+eng", False, "нет языков: " + ", ".join(miss), tesseract_fix())]
    return [found, Check("tesseract: языки rus+eng", True, "rus, eng есть")]


def _get_json(url: str, timeout: float = 3.0) -> dict:
    import httpx

    r = httpx.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _has_model(name: str, tags: set[str]) -> bool:
    return name in tags or (":" not in name and f"{name}:latest" in tags)


def check_ollama(host: str, get_json=_get_json) -> list[Check]:
    host = host.rstrip("/")
    try:
        ver = get_json(f"{host}/api/version").get("version", "?")
    except Exception as e:
        fix = "установите ollama: https://ollama.com/download, затем запустите `ollama serve` (или приложение Ollama)"
        out = [Check(f"ollama на {host}", False, f"недоступен ({type(e).__name__})", fix),
               Check(f"модель {MAIN_MODEL}", False, "ollama недоступен", f"ollama pull {MAIN_MODEL}")]
        out += [Check(f"модель {m}", False, "ollama недоступен", f"ollama pull {m}", required=False)
                for m in OPTIONAL_MODELS]
        return out
    out = [Check(f"ollama на {host}", True, f"версия {ver}")]
    try:
        tags = {m.get("name") or m.get("model") for m in get_json(f"{host}/api/tags").get("models", [])}
    except Exception as e:
        tags = set()
        out.append(Check("список моделей ollama", False, f"/api/tags упал: {e}", "перезапустите ollama", False))
    ok = _has_model(MAIN_MODEL, tags)
    out.append(Check(f"модель {MAIN_MODEL} (основная)", ok, "скачана" if ok else "не скачана",
                     "" if ok else f"ollama pull {MAIN_MODEL}"))
    for m in OPTIONAL_MODELS:
        ok = _has_model(m, tags)
        out.append(Check(f"модель {m} (опционально)", ok, "скачана" if ok else "не скачана",
                         "" if ok else f"ollama pull {m}", required=False))
    return out


def hf_cache_dirs() -> list[Path]:
    dirs = []
    if os.environ.get("HF_HUB_CACHE"):
        dirs.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        dirs.append(Path(os.environ["HF_HOME"]) / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    return dirs


def check_dense(importer=importlib.import_module, cache_dirs=None) -> list[Check]:
    try:
        importer("sentence_transformers")
        out = [Check("sentence-transformers", True, "импортируется", required=False)]
    except Exception:
        out = [Check("sentence-transformers", False, "не установлен", PIP_FIX, required=False)]
    folder = "models--" + DENSE_MODEL.replace("/", "--")
    hit = next((d / folder for d in (cache_dirs or hf_cache_dirs()) if (d / folder / "snapshots").is_dir()), None)
    warm = ('.venv/bin/python -c "from sentence_transformers import SentenceTransformer; '
            f"SentenceTransformer('{DENSE_MODEL}')\"")
    out.append(Check(f"{DENSE_MODEL} в кэше HF", hit is not None, str(hit) if hit else "нет в кэше",
                     "" if hit else warm + " (или retrieval.dense_model: intfloat/multilingual-e5-small)",
                     required=False))
    return out


def check_resources(vm=None, disk=None) -> list[Check]:
    import psutil

    vm = vm or psutil.virtual_memory()
    disk = disk or shutil.disk_usage(ROOT)
    ram_total = vm.total / 2**30
    ram_free = vm.available / 2**30
    free = disk.free / 2**30
    ram_ok = ram_total >= MIN_RAM_GB
    return [
        Check("ОЗУ", ram_ok, f"всего {ram_total:.1f} ГБ, свободно {ram_free:.1f} ГБ",
              "" if ram_ok else "мало памяти: в config.yaml llm.model: qwen3:0.6b и "
              "retrieval.dense_model: intfloat/multilingual-e5-small", required=False),
        Check("Диск", free >= MIN_DISK_GB, f"свободно {free:.1f} ГБ",
              "" if free >= MIN_DISK_GB else f"нужно ~{MIN_DISK_GB} ГБ под модели, освободите место",
              required=False),
    ]


def check_font(finder=None) -> Check:
    try:
        if finder is None:
            from src.fonts import cyrillic_font_path as finder
        return Check("Кириллический шрифт (gold)", True, finder(), required=False)
    except Exception:
        fix = "sudo apt install fonts-dejavu-core" if sys.platform.startswith("linux") else "QE_FONT=/путь/к/шрифту.ttf"
        return Check("Кириллический шрифт (gold)", False, "не найден", fix, required=False)


def run_checks(host: str | None = None) -> list[Check]:
    checks = [check_python(), check_packages()]
    checks += check_tesseract()
    checks += check_ollama(host or load_host())
    checks += check_dense()
    try:
        checks += check_resources()
    except Exception as e:
        checks.append(Check("ОЗУ и диск", False, f"psutil недоступен: {e}", PIP_FIX, required=False))
    checks.append(check_font())
    return checks


def exit_code(checks: list[Check]) -> int:
    return 1 if any(c.required and not c.ok for c in checks) else 0


def render(checks: list[Check]) -> str:
    ok_mark, bad_mark, warn_mark = ("OK", "FAIL", "WARN") if not _utf8() else ("✓", "✗", "!")
    lines = []
    for c in checks:
        mark = ok_mark if c.ok else (bad_mark if c.required else warn_mark)
        lines.append(f"{mark} {c.name}: {c.detail}")
        if not c.ok and c.fix:
            lines.append(f"    -> {c.fix}")
    code = exit_code(checks)
    lines.append("")
    lines.append("Всё обязательное на месте" if code == 0 else "Не хватает обязательного, см. строки с " + bad_mark)
    return "\n".join(lines)


def _utf8() -> bool:
    try:
        "✓✗".encode(sys.stdout.encoding or "utf-8")
        return True
    except Exception:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Проверка окружения quote-extractor")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--host")
    a = ap.parse_args(argv)
    checks = run_checks(a.host)
    code = exit_code(checks)
    if a.json:
        print(json.dumps({"ok": code == 0, "checks": [asdict(c) for c in checks]}, ensure_ascii=False, indent=2))
    else:
        print(render(checks))
    return code


if __name__ == "__main__":
    sys.exit(main())
