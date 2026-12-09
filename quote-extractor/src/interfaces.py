from typing import Protocol

import numpy as np


class LLMBackend(Protocol):
    name: str

    def generate_json(self, system: str, user: str, schema: dict | None) -> dict: ...


class VisionBackend(Protocol):
    name: str

    def transcribe(self, image_png: bytes, prompt: str) -> str: ...


class Embedder(Protocol):
    name: str

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...
