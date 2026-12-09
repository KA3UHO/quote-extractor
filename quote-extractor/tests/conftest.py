import shutil

import pytest

from src.config import load_config
from tests.fixtures import make_photo, make_scan_pdf, make_text_pdf


@pytest.fixture(scope="session")
def fixtures_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("fixtures")


@pytest.fixture(scope="session")
def text_pdf(fixtures_dir):
    return make_text_pdf(fixtures_dir / "lease.pdf")


@pytest.fixture(scope="session")
def scan_pdf(fixtures_dir):
    return make_scan_pdf(fixtures_dir / "scan.pdf")


@pytest.fixture(scope="session")
def photo(fixtures_dir):
    return make_photo(fixtures_dir / "photo.png")


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={
        "cache_dir": str(tmp_path / "cache"),
        "llm": {"backend": "mock"},
        "retrieval": {"dense_model": "hash"},
    })


def pytest_collection_modifyitems(config, items):
    if shutil.which("tesseract"):
        return
    skip = pytest.mark.skip(reason="tesseract не установлен")
    for item in items:
        if "tesseract" in item.keywords:
            item.add_marker(skip)
