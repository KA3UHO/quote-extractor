import base64
import json
import re

import httpx
import snowballstemmer

_STEMMER = snowballstemmer.stemmer("russian")
_STOP = {
    "что", "как", "где", "когда", "это", "для", "про", "или", "при", "так", "его", "она", "они",
    "оно", "все", "был", "была", "было", "быть", "есть", "сказано", "какой", "какая", "какие",
    "каков", "какова", "сколько", "чем", "кто", "над", "под", "без", "ли", "уже", "там", "тут",
}
_WORD = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_SENT = re.compile(r"[^.!?…]*(?:[.!?…]+|$)", re.S)


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:i + 1])
                        if isinstance(data, dict):
                            return data
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in model output")


class OllamaBackend:
    def __init__(self, cfg_llm: dict, client: httpx.Client | None = None):
        self.cfg = cfg_llm
        self.name = f"ollama:{cfg_llm['model']}"
        self.client = client or httpx.Client(timeout=cfg_llm.get("timeout_s", 60))
        self.use_think = True

    def _payload(self, system: str, user: str, schema: dict | None) -> dict:
        fmt = schema if (self.cfg.get("constrained", True) and schema is not None) else "json"
        payload = {
            "model": self.cfg["model"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": fmt,
            "options": {
                "temperature": self.cfg.get("temperature", 0),
                "seed": self.cfg.get("seed", 42),
                "num_ctx": self.cfg.get("num_ctx", 8192),
            },
        }
        if self.use_think:
            payload["think"] = False
        if "num_predict" in self.cfg:
            payload["options"]["num_predict"] = self.cfg["num_predict"]
        if "keep_alive" in self.cfg:
            payload["keep_alive"] = self.cfg["keep_alive"]
        return payload

    def _post(self, system: str, user: str, schema: dict | None) -> str:
        url = self.cfg["host"].rstrip("/") + "/api/chat"
        timeout = self.cfg.get("timeout_s", 60)
        resp = self.client.post(url, json=self._payload(system, user, schema), timeout=timeout)
        if resp.status_code == 400 and self.use_think and "think" in resp.text.lower():
            self.use_think = False
            resp = self.client.post(url, json=self._payload(system, user, schema), timeout=timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def generate_json(self, system: str, user: str, schema: dict | None) -> dict:
        last = None
        for _ in range(2):
            try:
                return extract_json(self._post(system, user, schema))
            except ValueError as e:
                last = e
        raise ValueError(f"invalid JSON from model after retry: {last}")


class OllamaVision:
    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: float = 120,
                 client: httpx.Client | None = None):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama-vision:{model}"
        self.client = client or httpx.Client(timeout=timeout)

    def transcribe(self, image_png: bytes, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt,
                          "images": [base64.b64encode(image_png).decode("ascii")]}],
            "stream": False,
            "options": {"temperature": 0},
        }
        resp = self.client.post(self.host + "/api/chat", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class LlamaCppBackend:
    def __init__(self, cfg_llm: dict):
        from llama_cpp import Llama

        self.cfg = cfg_llm
        self.name = f"llamacpp:{cfg_llm.get('gguf_path')}"
        self.llm = Llama(model_path=cfg_llm["gguf_path"], n_ctx=cfg_llm.get("num_ctx", 8192),
                         seed=cfg_llm.get("seed", 42), verbose=False)

    def generate_json(self, system: str, user: str, schema: dict | None) -> dict:
        fmt = {"type": "json_object"}
        if schema is not None and self.cfg.get("constrained", True):
            fmt["schema"] = schema
        last = None
        for _ in range(2):
            out = self.llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=self.cfg.get("temperature", 0),
                response_format=fmt,
            )
            try:
                return extract_json(out["choices"][0]["message"]["content"])
            except ValueError as e:
                last = e
        raise ValueError(f"invalid JSON from model after retry: {last}")


def stems(text: str) -> set[str]:
    words = [w.lower() for w in _WORD.findall(text)]
    return {_STEMMER.stemWord(w.replace("ё", "е")) for w in words if len(w) >= 3 and w not in _STOP}


def parse_user_prompt(user: str) -> tuple[str, list[tuple[str, str]]]:
    m = re.match(r"Запрос:\s*(.*?)\n\nФрагменты:\n?(.*)\Z", user, re.S)
    if not m:
        return user, []
    query, body = m.group(1).strip(), m.group(2)
    parts = re.split(r"(?:^|\n\n)\[([^\]\n]+)\] ", body)
    frags = [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    return query, frags


def sentences(text: str) -> list[tuple[int, int]]:
    out = []
    for m in _SENT.finditer(text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        if s < e:
            out.append((s, e))
    return out


class MockBackend:
    def __init__(self, responses: list[dict] | None = None, mode: str = "heuristic"):
        self.responses = list(responses) if responses is not None else None
        self.mode = mode
        self.name = "mock"
        self.calls: list[tuple[str, str, dict | None]] = []

    def generate_json(self, system: str, user: str, schema: dict | None) -> dict:
        self.calls.append((system, user, schema))
        if self.responses is not None:
            if not self.responses:
                return {"items": []}
            return self.responses.pop(0)
        query, frags = parse_user_prompt(user)
        q = stems(query)
        if not q:
            return {"items": []}
        props = (schema or {}).get("properties", {}).get("items", {}).get("items", {}).get("properties", {})
        scored = []
        for cid, text in frags:
            score = len(q & stems(text)) / len(q)
            if score >= 0.5:
                scored.append((score, cid, text))
        scored.sort(key=lambda t: -t[0])
        items = []
        for _, cid, text in scored[:2]:
            sents = sentences(text)
            first = sents[0] if sents else (0, len(text))
            item = {"summary": text[first[0]:first[1]].strip()[:200], "chunk_ids": [cid]}
            if "quote" in props:
                item["quote"] = re.sub(r"\s+", " ", text).replace("ё", "е").replace("Ё", "Е")
            if "span_start" in props:
                hit = next((s for s in sents if q & stems(text[s[0]:s[1]])), first)
                item["span_start"], item["span_end"] = hit
            items.append(item)
        return {"items": items}


def get_llm(cfg: dict):
    llm_cfg = cfg["llm"]
    backend = llm_cfg.get("backend", "ollama")
    if backend == "ollama":
        return OllamaBackend(llm_cfg)
    if backend == "llamacpp":
        return LlamaCppBackend(llm_cfg)
    if backend == "mock":
        return MockBackend()
    raise ValueError(f"unknown llm backend: {backend}")
