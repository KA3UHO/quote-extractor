import json
import subprocess
from types import SimpleNamespace

import doctor


def _tags(*names):
    return {"models": [{"name": n} for n in names]}


def fake_get(responses):
    def get(url, timeout=3.0):
        for suffix, val in responses.items():
            if url.endswith(suffix):
                if isinstance(val, Exception):
                    raise val
                return val
        raise AssertionError(url)

    return get


def test_python_version():
    assert doctor.check_python((3, 11, 0)).ok
    assert not doctor.check_python((3, 10, 9)).ok


def test_packages_missing():
    def imp(name):
        if name == "pymupdf":
            raise ImportError
        return object()

    c = doctor.check_packages(imp)
    assert not c.ok and "pymupdf" in c.detail and "pip install" in c.fix


def test_tesseract_absent():
    cs = doctor.check_tesseract(which=lambda _: None)
    assert not any(c.ok for c in cs) and all(c.required for c in cs)


def test_tesseract_langs():
    def run(out):
        return lambda *a, **k: subprocess.CompletedProcess(a, 0, out, "")

    ok = doctor.check_tesseract(lambda _: "/bin/tesseract", run('List of available languages (2):\neng\nrus\n'))
    assert all(c.ok for c in ok)
    bad = doctor.check_tesseract(lambda _: "/bin/tesseract", run("List of available languages (1):\neng\n"))
    assert not bad[1].ok and "rus" in bad[1].detail


def test_ollama_down():
    cs = doctor.check_ollama("http://x:1", fake_get({"/api/version": ConnectionError("no")}))
    assert not cs[0].ok and "ollama.com/download" in cs[0].fix
    assert doctor.exit_code(cs) == 1


def test_ollama_models():
    get = fake_get({"/api/version": {"version": "0.9"}, "/api/tags": _tags("qwen3:1.7b", "qwen3:4b")})
    cs = {c.name: c for c in doctor.check_ollama("http://x:1/", get)}
    assert cs["модель qwen3:1.7b (основная)"].ok
    assert not cs["модель qwen3:0.6b (опционально)"].ok
    assert cs["модель qwen3:0.6b (опционально)"].fix == "ollama pull qwen3:0.6b"
    assert doctor.exit_code(list(cs.values())) == 0


def test_ollama_main_model_missing():
    get = fake_get({"/api/version": {"version": "0.9"}, "/api/tags": _tags("qwen3:0.6b")})
    assert doctor.exit_code(doctor.check_ollama("http://x", get)) == 1


def test_dense_cache(tmp_path):
    (tmp_path / "models--BAAI--bge-m3" / "snapshots").mkdir(parents=True)
    cs = doctor.check_dense(lambda n: object(), [tmp_path])
    assert all(c.ok for c in cs)
    cs = doctor.check_dense(lambda n: (_ for _ in ()).throw(ImportError()), [tmp_path / "none"])
    assert not any(c.ok for c in cs) and not any(c.required for c in cs)


def test_resources_warn():
    gb = 2**30
    cs = doctor.check_resources(SimpleNamespace(total=4 * gb, available=2 * gb), SimpleNamespace(free=5 * gb))
    assert not cs[0].ok and "qwen3:0.6b" in cs[0].fix
    assert not cs[1].ok
    assert doctor.exit_code(cs) == 0


def test_font():
    assert doctor.check_font(lambda: "/f.ttf").ok
    assert not doctor.check_font(lambda: (_ for _ in ()).throw(FileNotFoundError())).ok


def test_main_json(monkeypatch, capsys):
    checks = [doctor.Check("a", True, "x"), doctor.Check("b", False, "y", "fix", required=False)]
    monkeypatch.setattr(doctor, "run_checks", lambda host=None: checks)
    assert doctor.main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and len(data["checks"]) == 2
    checks.append(doctor.Check("c", False, "z", "fix"))
    assert doctor.main([]) == 1
    assert "fix" in capsys.readouterr().out
