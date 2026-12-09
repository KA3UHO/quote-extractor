import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.build_approaches import NUM_COLS, OUT, RESULTS, decision_matrix, load  # noqa: E402

MATRIX_COLS = {"дословность": "verbatim", "поиск": "search", "отказы": "refusal", "локальность": "local",
               "простота": "simple", "итог": "score"}


def parse_tables(md: str) -> list[tuple[list[str], list[list[str]]]]:
    tables, cur = [], None
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s[1:-1].split("|")]
            if cur is None:
                cur = (cells, [])
                tables.append(cur)
            elif not all(set(c) <= set("-: ") for c in cells):
                cur[1].append(cells)
        else:
            cur = None
    return tables


def _val(s: str) -> float | None:
    if s in ("", "—"):
        return None
    return float(s)


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-9 + 1e-6 * abs(b)


def check(md: str, rows: list[dict]) -> list[str]:
    csv_by_id = {r["id"]: r for r in rows}
    matrix = {m["id"]: m for m in decision_matrix(rows, {r["id"]: r.get("approach", "rag") for r in rows})}
    errors, checked = [], 0
    for header, body in parse_tables(md):
        if not header or header[0] != "id":
            continue
        for cells in body:
            vid = cells[0]
            for col, cell in zip(header[1:], cells[1:], strict=False):
                if col in NUM_COLS:
                    if vid not in csv_by_id:
                        errors.append(f"{vid}: нет в csv")
                        break
                    raw = csv_by_id[vid].get(col, "")
                    expect = _val(raw)
                elif col in MATRIX_COLS:
                    if vid not in matrix:
                        errors.append(f"{vid}: нет в матрице, пересчитанной из csv")
                        break
                    expect = matrix[vid][MATRIX_COLS[col]]
                else:
                    continue
                try:
                    got = _val(cell)
                except ValueError:
                    errors.append(f"{vid}.{col}: не число «{cell}»")
                    continue
                checked += 1
                if not _same(got, expect):
                    errors.append(f"{vid}.{col}: в документе {cell}, в csv {expect}")
    if checked == 0 and any(r.get("status") == "ok" for r in rows):
        errors.append("в документе не найдено ни одной таблицы с числами")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сверить числа в APPROACHES.md с csv")
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--doc", default=str(OUT))
    a = ap.parse_args(argv)
    rows, data = load(Path(a.results_dir))
    appr = {r["id"]: r.get("approach") for r in data.get("rows", [])}
    for r in rows:
        r.setdefault("approach", appr.get(r["id"]) or "rag")
    errors = check(Path(a.doc).read_text(encoding="utf-8"), rows)
    for e in errors:
        print(e, file=sys.stderr)
    print("расхождений нет" if not errors else f"расхождений: {len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
