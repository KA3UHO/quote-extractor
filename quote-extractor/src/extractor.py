import logging

from pydantic import ValidationError

from src.schemas import Chunk, ModelOutput, model_output_schema

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты извлекаешь информацию из документа. Тебе дан запрос пользователя и пронумерованные фрагменты документа.
Правила:
1. Отвечай только на основе фрагментов.
2. Для каждого найденного пункта верни краткий вывод (1-2 предложения) и id фрагментов, на которых он основан.
3. Не копируй и не пересказывай цитаты: цитату подставит система.
4. Если в фрагментах нет ответа, верни пустой список items.
5. Верни только JSON по схеме."""

SYSTEM_PROMPT_SPAN = SYSTEM_PROMPT + """
6. Дополнительно верни span_start и span_end: позиции символов (с нуля, конец не включается) самого точного куска ответа внутри первого фрагмента из chunk_ids."""

SYSTEM_PROMPT_GENERATED = """Ты извлекаешь информацию из документа. Тебе дан запрос пользователя и пронумерованные фрагменты документа.
Правила:
1. Отвечай только на основе фрагментов.
2. Для каждого найденного пункта верни краткий вывод (1-2 предложения), id фрагментов, на которых он основан, и в поле quote дословную цитату из фрагмента, символ в символ.
3. Если в фрагментах нет ответа, верни пустой список items.
4. Верни только JSON по схеме."""


def system_prompt(mode: str) -> str:
    return {"span": SYSTEM_PROMPT_SPAN, "generated": SYSTEM_PROMPT_GENERATED}.get(mode, SYSTEM_PROMPT)


def schema_for(mode: str) -> dict:
    return model_output_schema(with_span=mode == "span", with_quote=mode == "generated")


def build_user_prompt(query: str, chunks: list[Chunk]) -> str:
    frags = "\n\n".join(f"[{c.id}] {c.text}" for c in chunks)
    return f"Запрос: {query}\n\nФрагменты:\n{frags}"


def extract(query: str, chunks: list[Chunk], llm, cfg: dict) -> ModelOutput:
    if not chunks:
        return ModelOutput(items=[])
    mode = cfg.get("quote", {}).get("mode", "chunk_ids")
    try:
        raw = llm.generate_json(system_prompt(mode), build_user_prompt(query, chunks), schema_for(mode))
        return ModelOutput.model_validate(raw)
    except (ValidationError, ValueError) as e:
        log.warning("model output rejected: %s", e)
        return ModelOutput(items=[])
