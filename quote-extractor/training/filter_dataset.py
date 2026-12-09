import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from src.schemas import ModelOutput

_CHUNK_ID = re.compile(r"^\[(c\d+)\] ", re.M)


def check(ex: dict) -> str | None:
    msgs = ex.get("messages")
    if not isinstance(msgs, list) or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        return "bad_messages"
    try:
        out = ModelOutput.model_validate(json.loads(msgs[2]["content"]))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return "invalid_json"
    ids = set(_CHUNK_ID.findall(msgs[1]["content"]))
    for it in out.items:
        if not it.summary.strip():
            return "empty_summary"
        if not it.chunk_ids:
            return "no_chunks"
        if not set(it.chunk_ids) <= ids:
            return "unknown_chunk_id"
    return None


def filter_lines(lines) -> tuple[list[dict], Counter]:
    kept, stats = [], Counter()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        stats["total"] += 1
        try:
            ex = json.loads(line)
        except json.JSONDecodeError:
            stats["drop_bad_line"] += 1
            continue
        reason = check(ex)
        if reason:
            stats[f"drop_{reason}"] += 1
            continue
        kind = ex.get("meta", {}).get("type")
        if kind is None:
            empty = not json.loads(ex["messages"][2]["content"]).get("items")
            kind = "negative" if empty else "positive"
        stats[f"type_{kind}"] += 1
        kept.append(ex)
    stats["kept"] = len(kept)
    return kept, stats


def split(examples: list[dict], val_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    ex = examples[:]
    random.Random(seed).shuffle(ex)
    n_val = max(1, round(len(ex) * val_frac)) if len(ex) > 1 else 0
    return ex[n_val:], ex[:n_val]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Фильтрация и сплит датасета")
    ap.add_argument("input")
    ap.add_argument("--out-dir", default="training/data")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--review", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    with open(a.input, encoding="utf-8") as f:
        kept, stats = filter_lines(f)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, val = split(kept, a.val_frac, a.seed)
    _write(out / "train.jsonl", train)
    _write(out / "val.jsonl", val)
    _write(out / "review.jsonl", random.Random(a.seed + 1).sample(kept, min(a.review, len(kept))))
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    if stats["kept"]:
        print(f"доля негативных: {stats['type_negative'] / stats['kept']:.1%}")
    print(f"train {len(train)}, val {len(val)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
