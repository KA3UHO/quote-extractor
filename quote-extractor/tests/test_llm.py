import json

import httpx
import pytest

from src.llm import MockBackend, OllamaBackend, OllamaVision, extract_json, get_llm
from src.schemas import model_output_schema

CFG = {"model": "qwen3:1.7b", "host": "http://ollama:11434", "temperature": 0, "timeout_s": 5,
       "seed": 42, "constrained": True, "num_ctx": 4096}


def ok(content):
    return httpx.Response(200, json={"model": "x", "message": {"role": "assistant", "content": content},
                                     "done": True})


def test_extract_json_variants():
    assert extract_json('{"items": []}') == {"items": []}
    assert extract_json('```json\n{"items": [1]}\n```') == {"items": [1]}
    assert extract_json('<think>хм {"bad": </think>Ответ: {"items": [{"a": "}"}]} хвост') == {
        "items": [{"a": "}"}]}
    assert extract_json('мусор {не json} потом {"k": {"n": 1}} ещё') == {"k": {"n": 1}}
    with pytest.raises(ValueError):
        extract_json("нет тут json")


def test_ollama_request_shape():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        assert req.url.path == "/api/chat"
        return ok('{"items": []}')

    schema = model_output_schema()
    be = OllamaBackend(CFG, httpx.Client(transport=httpx.MockTransport(handler)))
    assert be.generate_json("sys", "usr", schema) == {"items": []}
    body = seen[0]
    assert body["format"] == schema
    assert body["think"] is False
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0, "seed": 42, "num_ctx": 4096}
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]


def test_ollama_unconstrained_uses_json():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return ok('{"items": []}')

    be = OllamaBackend({**CFG, "constrained": False}, httpx.Client(transport=httpx.MockTransport(handler)))
    be.generate_json("s", "u", model_output_schema())
    OllamaBackend(CFG, httpx.Client(transport=httpx.MockTransport(handler))).generate_json("s", "u", None)
    assert seen[0]["format"] == "json" and seen[1]["format"] == "json"


def test_ollama_retry_on_invalid_json():
    answers = iter(["это не json", '{"items": []}'])
    n = []

    def handler(req):
        n.append(1)
        return ok(next(answers))

    be = OllamaBackend(CFG, httpx.Client(transport=httpx.MockTransport(handler)))
    assert be.generate_json("s", "u", None) == {"items": []}
    assert len(n) == 2


def test_ollama_fails_after_two_invalid():
    n = []

    def handler(req):
        n.append(1)
        return ok("всё ещё не json")

    be = OllamaBackend(CFG, httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(ValueError):
        be.generate_json("s", "u", None)
    assert len(n) == 2


def test_ollama_old_version_without_think():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": 'invalid option "think"'})
        return ok('{"items": []}')

    be = OllamaBackend(CFG, httpx.Client(transport=httpx.MockTransport(handler)))
    assert be.generate_json("s", "u", None) == {"items": []}
    assert "think" in seen[0] and "think" not in seen[1]


def test_vision_sends_base64_image():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return ok("текст страницы")

    v = OllamaVision("qwen2.5vl:3b", "http://ollama:11434", 5, httpx.Client(transport=httpx.MockTransport(handler)))
    assert v.transcribe(b"\x89PNG", "перепиши") == "текст страницы"
    assert seen[0]["messages"][0]["images"] == ["iVBORw=="]


def test_mock_queue_and_get_llm():
    m = MockBackend([{"items": [{"summary": "x", "chunk_ids": ["c9"]}]}])
    assert m.generate_json("s", "u", None)["items"][0]["chunk_ids"] == ["c9"]
    assert m.generate_json("s", "u", None) == {"items": []}
    assert isinstance(get_llm({"llm": {"backend": "mock"}}), MockBackend)
    assert isinstance(get_llm({"llm": CFG | {"backend": "ollama"}}), OllamaBackend)
    with pytest.raises(ValueError):
        get_llm({"llm": {"backend": "nope"}})
