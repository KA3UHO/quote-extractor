import argparse
import json
import os
import random
import sys
from pathlib import Path

from src.cache import file_sha256
from src.config import load_config
from src.embeddings import get_embedder
from src.ingest.loader import IMAGE_EXT
from src.llm import extract_json
from src.pipeline import index_document
from src.schemas import Chunk, ModelItem, ModelOutput
from training.common import build_example

DEFAULT_MODEL = "claude-sonnet-5-5"
TYPES = {
    "exact": "точный поиск: в вопросе есть конкретная деталь (число, срок, имя), ответ в одном фрагменте",
    "semantic": "смысловой: вопрос другими словами, без слов из фрагмента",
    "compound": "составной: два-три подвопроса в одном запросе, ответы в разных фрагментах",
}

GEN_SYSTEM = """Ты готовишь обучающие данные для модели, которая отвечает на запросы по документу.
Тебе даны фрагменты документа с id. Верни только JSON без пояснений."""

POS_TASK = """Придумай {n} запросов типа «{kind}» ({desc}).
Для каждого верни краткий вывод (1-2 предложения, по-русски, без дословного копирования) и id фрагментов, на которых он основан.
Составной запрос может давать несколько пунктов.
Формат: {{"questions": [{{"query": "...", "items": [{{"summary": "...", "chunk_ids": ["c1"]}}]}}]}}

Фрагменты:
{frags}"""

NEG_TASK = """Придумай {n} правдоподобных запросов к такому документу, ответа на которые во фрагментах точно нет
(близкая тема, но другой факт). Формат: {{"questions": [{{"query": "..."}}]}}

Фрагменты:
{frags}"""


def frags_text(chunks: list[Chunk], limit_chars: int = 60000) -> str:
    out, total = [], 0
    for c in chunks:
        part = f"[{c.id}] {c.text}"
        total += len(part)
        if total > limit_chars:
            break
        out.append(part)
    return "\n\n".join(out)


def ask(client, model: str, prompt: str, max_tokens: int = 4096) -> dict:
    msg = client.messages.create(model=model, max_tokens=max_tokens, system=GEN_SYSTEM,
                                 messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return extract_json(text)


def target_output(items: list[dict], retrieved_ids: set[str]) -> ModelOutput | None:
    out = []
    for it in items:
        ids = [c for c in it.get("chunk_ids", []) if c in retrieved_ids]
        summary = (it.get("summary") or "").strip()
        if ids and summary:
            out.append(ModelItem(summary=summary, chunk_ids=ids))
    return ModelOutput(items=out) if out else None


def doc_examples(doc, client, model: str, cfg: dict, per_type: int, neg_ratio: float, rng) -> list[dict]:
    top_k = cfg.get("retrieval", {}).get("top_k", 6)
    frags = frags_text(doc.chunks)
    known = {c.id for c in doc.chunks}
    examples = []
    for kind, desc in TYPES.items():
        data = ask(client, model, POS_TASK.format(n=per_type, kind=kind, desc=desc, frags=frags))
        for q in data.get("questions", []):
            query = (q.get("query") or "").strip()
            if not query:
                continue
            retrieved = [c for c, _ in doc.index.search_multi(query, top_k)]
            items = [it for it in q.get("items", []) if set(it.get("chunk_ids", [])) <= known]
            out = target_output(items, {c.id for c in retrieved})
            if out is None:
                continue
            ex = build_example(query, retrieved, out)
            ex["meta"] = {"doc": doc.path.name, "type": kind}
            examples.append(ex)
    n_neg = max(1, round(len(examples) * neg_ratio / (1 - neg_ratio))) if examples else 0
    if n_neg:
        data = ask(client, model, NEG_TASK.format(n=n_neg, frags=frags))
        for q in data.get("questions", [])[:n_neg]:
            query = (q.get("query") or "").strip()
            if query:
                retrieved = [c for c, _ in doc.index.search_multi(query, top_k)]
                ex = build_example(query, retrieved, ModelOutput(items=[]))
                ex["meta"] = {"doc": doc.path.name, "type": "negative"}
                examples.append(ex)
    rng.shuffle(examples)
    return examples


def list_docs(docs_dir: Path, gold_dir: Path) -> list[Path]:
    exts = IMAGE_EXT | {".pdf"}
    gold = {file_sha256(p) for p in gold_dir.rglob("*") if p.is_file()} if gold_dir.exists() else set()
    docs = sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    return [p for p in docs if file_sha256(p) not in gold]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Генерация обучающего датасета через большую модель")
    ap.add_argument("docs_dir")
    ap.add_argument("--out", default="training/data/raw.jsonl")
    ap.add_argument("--config")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--neg-ratio", type=float, default=0.18)
    ap.add_argument("--gold-dir", default="eval/gold/docs")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Нужна переменная окружения ANTHROPIC_API_KEY", file=sys.stderr)
        return 2
    import anthropic

    client = anthropic.Anthropic()
    cfg = load_config(a.config)
    embedder = get_embedder(cfg)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    docs = list_docs(Path(a.docs_dir), Path(a.gold_dir))
    total = 0
    with out.open("w", encoding="utf-8") as f:
        for p in docs:
            try:
                doc = index_document(p, cfg, embedder=embedder)
                exs = doc_examples(doc, client, a.model, cfg, a.per_type, a.neg_ratio, rng)
            except Exception as e:
                print(f"{p.name}: пропущен ({e})", file=sys.stderr)
                continue
            for ex in exs:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            total += len(exs)
            print(f"{p.name}: {len(exs)} примеров")
    print(f"Итого {total} примеров из {len(docs)} документов -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
