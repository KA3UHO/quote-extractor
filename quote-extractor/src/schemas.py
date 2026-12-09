from typing import Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]


class Block(BaseModel):
    id: str
    page: int
    text: str
    bbox: BBox
    source: Literal["text_layer", "ocr", "vlm"]
    confidence: float | None = None
    page_size: tuple[float, float] | None = None


class Chunk(BaseModel):
    id: str
    text: str
    page_start: int
    page_end: int
    block_ids: list[str]
    block_offsets: list[tuple[str, int, int]]


class ModelItem(BaseModel):
    summary: str
    chunk_ids: list[str]
    span_start: int | None = None
    span_end: int | None = None
    quote: str | None = None


class ModelOutput(BaseModel):
    items: list[ModelItem] = Field(default_factory=list)


class ResultItem(BaseModel):
    summary: str
    quote: str
    page: int
    bboxes: list[tuple[int, BBox]]
    chunk_ids: list[str]
    verified: bool


class NotFound(BaseModel):
    message: str = "В документе этого не найдено"


def model_output_schema(with_span: bool = False, with_quote: bool = False) -> dict:
    item_props: dict = {
        "summary": {"type": "string"},
        "chunk_ids": {"type": "array", "items": {"type": "string"}},
    }
    required = ["summary", "chunk_ids"]
    if with_span:
        item_props["span_start"] = {"type": "integer"}
        item_props["span_end"] = {"type": "integer"}
    if with_quote:
        item_props["quote"] = {"type": "string"}
        required.append("quote")
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "object", "properties": item_props, "required": required},
            }
        },
        "required": ["items"],
    }
