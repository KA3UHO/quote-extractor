import json

from src.extractor import build_user_prompt, system_prompt
from src.schemas import Chunk, ModelOutput


def build_example(query: str, chunks: list[Chunk], output: ModelOutput, mode: str = "chunk_ids") -> dict:
    answer = output.model_dump(exclude_none=True)
    return {"messages": [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": build_user_prompt(query, chunks)},
        {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
    ]}
