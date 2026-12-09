import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
OUT = ROOT / "docs" / "APPROACHES.md"
IMG = ROOT / "docs" / "img"

NUM_COLS = ["hit_at_k", "quote_exact", "answer_match", "refusal_accuracy", "cer", "latency_p50",
            "latency_p95", "peak_ram_mb", "model_size_mb"]
TABLE_COLS = ["id", "name", "status"] + NUM_COLS
WEIGHTS = {"verbatim": 0.30, "search": 0.25, "refusal": 0.15, "local": 0.20, "simple": 0.10}
SIMPLICITY = {
    "rag": (0.8, "обычный RAG: каждый шаг (поиск, ответ модели, подстановка) виден в трассе и проверяется отдельно"),
    "full_context": (0.9, "нет поиска, одна точка отказа - модель; но промпт растёт с документом"),
    "vlm_direct": (0.5, "одна модель, но ответ нельзя разобрать по шагам, а цитату нужно искать в тексте заново"),
    "vlm_ocr": (0.6, "RAG плюс вторая модель на чтение страниц"),
    "vlm_fallback": (0.6, "RAG плюс вторая модель и порог переключения"),
}
AXES = {
    "A": "Общая архитектура", "B": "Источник цитаты", "C": "OCR и парсинг", "D": "Чанкинг",
    "E": "Эмбеддинги", "F": "LLM", "G": "top-k",
}
CANDIDATES = [
    ("A1-A3. RAG: OCR или текстовый слой, поиск, маленькая LLM",
     "Документ режется на блоки и чанки, поиск (BM25, dense или их смесь через RRF) отдаёт top-k чанков, "
     "модель возвращает краткий вывод и id чанков. Привлекает тем, что модель видит мало текста и работает "
     "быстро. Риск: если поиск промахнулся, модель ответа не увидит"),
    ("A4. VLM читает страницы напрямую",
     "Каждая страница картинкой уходит в VLM, она сама ищет ответ и пишет цитату. Привлекает: нет OCR и "
     "поиска, должно лучше работать на таблицах и рукописи. Риск: дорого на многостраничных документах, "
     "маленькая VLM плохо читает мелкий текст, цитата генерируется и может быть неточной"),
    ("A5. Hybrid + VLM fallback",
     "Обычный RAG, но страницы с низкой уверенностью OCR переписывает VLM. Привлекает: чинит плохие сканы "
     "только там, где нужно. Риск: лишняя модель в памяти и порог, который надо подбирать"),
    ("A6. Весь документ в контекст",
     "Без поиска, модели отдаются все чанки. Привлекает простотой. Риск: на длинных документах контекст "
     "не влезает, время растёт, маленькая модель теряется"),
    ("B1-B3. Кто пишет цитату",
     "B1: модель пишет цитату сама. B2: модель называет id чанков, цитату подставляет код. B3: id плюс "
     "смещения внутри чанка. Гипотеза: B2 и B3 дословны по построению, B1 нет"),
    ("C-G. Компоненты",
     "C: чем читать сканы (текстовый слой, Tesseract, PaddleOCR, VLM). D: размер чанка и перекрытие. "
     "E: какая модель эмбеддингов и нужна ли она. F: размер и квантизация LLM, LoRA, constrained decoding. "
     "G: сколько чанков отдавать модели"),
]
HYPOTHESES = {
    "H1": "B2 даёт quote_exact = 100% по построению, а B1 заметно ниже",
    "H2": "BM25 выигрывает на точных запросах, dense на смысловых, hybrid лучше обоих по среднему",
    "H3": "Прямой разбор страниц с VLM уступает гибридному RAG по совпадению с эталоном и медианной задержке",
    "H4": "LoRA сильнее всего улучшает отказы и формат, а не поиск ответа",
    "H5": "Q4 почти не снижает качество, но экономит RAM",
    "H6": "Весь текст в контексте (A6) хуже hybrid (A3) и по скорости, и по качеству",
}
ND = "нет данных"


def load(results_dir: Path) -> tuple[list[dict], dict]:
    with (results_dir / "all.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    jpath = results_dir / "results.json"
    data = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
    return rows, data


def num(row: dict | None, col: str) -> float | None:
    if not row:
        return None
    v = row.get(col)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows}


def ok(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("status") == "ok"]


def approach_of(row: dict, details: dict) -> str:
    return row.get("approach") or details.get(row["id"], {}).get("approach") or "rag"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _minmax(vals: dict[str, float | None]) -> dict[str, float]:
    present = [v for v in vals.values() if v is not None]
    if not present:
        return {k: 0.0 for k in vals}
    lo, hi = min(present), max(present)
    return {k: (0.0 if hi == lo else (v - lo) / (hi - lo)) if v is not None else 1.0 for k, v in vals.items()}


def decision_matrix(rows: list[dict], approaches: dict[str, str] | None = None) -> list[dict]:
    approaches = approaches or {}
    run = ok(rows)
    p95 = _minmax({r["id"]: num(r, "latency_p95") for r in run})
    ram = _minmax({r["id"]: num(r, "peak_ram_mb") for r in run})
    out = []
    for r in run:
        crit = {
            "verbatim": num(r, "quote_exact") or 0.0,
            "search": _mean([num(r, "hit_at_k"), num(r, "answer_match")]) or 0.0,
            "refusal": num(r, "refusal_accuracy") or 0.0,
            "local": 1.0 - (p95[r["id"]] + ram[r["id"]]) / 2,
            "simple": SIMPLICITY.get(approaches.get(r["id"], "rag"), (0.5, ""))[0],
        }
        score = sum(WEIGHTS[k] * v for k, v in crit.items())
        out.append({"id": r["id"], **{k: round(v, 3) for k, v in crit.items()}, "score": round(score, 3)})
    return sorted(out, key=lambda x: -x["score"])


def per_question(details: dict, vid: str) -> list[dict]:
    return details.get(vid, {}).get("per_question") or []


def _hit(q: dict):
    for k in ("hit_at_k", "hit"):
        if k in q and q[k] is not None:
            return float(q[k])
    return None


def hit_by_type(details: dict, vid: str) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for q in per_question(details, vid):
        h = _hit(q)
        if h is None or not q.get("answerable", True) or not q.get("type"):
            continue
        groups.setdefault(q["type"], []).append(h)
    return {t: sum(v) / len(v) for t, v in groups.items()}


def _fmt(x: float | None, nd: int = 3) -> str:
    return ND if x is None else f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{x:.0f}"


def _missing(ids: list[str], idx: dict[str, dict]) -> str | None:
    bad = [i for i in ids if idx.get(i, {}).get("status") != "ok"]
    if not bad:
        return None
    parts = []
    for i in bad:
        r = idx.get(i)
        parts.append(f"{i}: {'не запускался' if r is None else r.get('status') + ', ' + (r.get('reason') or '')}")
    return f"{ND} ({'; '.join(parts)})"


def verdicts(rows: list[dict], details: dict) -> dict[str, tuple[str, str]]:
    idx = by_id(rows)
    out = {}

    m = _missing(["B1", "B2"], idx)
    if m:
        out["H1"] = (m, "")
    else:
        b1, b2 = num(idx["B1"], "quote_exact"), num(idx["B2"], "quote_exact")
        txt = f"quote_exact B2 = {_fmt(b2)}, B1 = {_fmt(b1)}"
        if b1 is None or b2 is None:
            out["H1"] = (ND, txt)
        elif b2 == 1 and b1 < b2:
            out["H1"] = ("подтвердилась", txt)
        elif b2 == 1:
            out["H1"] = ("частично", txt + "; B1 не хуже B2")
        else:
            out["H1"] = ("опровергнута", txt + "; B2 ниже 1")

    m = _missing(["A1", "A2", "A3"], idx)
    if m:
        out["H2"] = (m, "")
    else:
        t = {v: hit_by_type(details, v) for v in ("A1", "A2", "A3")}
        h = {v: num(idx[v], "hit_at_k") for v in ("A1", "A2", "A3")}
        if not all("exact" in t[v] and "semantic" in t[v] for v in t) or None in h.values():
            out["H2"] = (ND, "нет hit@k по типам вопросов exact/semantic в per_question")
        else:
            checks = [t["A1"]["exact"] >= t["A2"]["exact"], t["A2"]["semantic"] >= t["A1"]["semantic"],
                      h["A3"] >= max(h["A1"], h["A2"])]
            txt = (f"exact: A1 {_fmt(t['A1']['exact'])}, A2 {_fmt(t['A2']['exact'])}; semantic: A1 "
                   f"{_fmt(t['A1']['semantic'])}, A2 {_fmt(t['A2']['semantic'])}; hit_at_k среднее: A1 "
                   f"{_fmt(h['A1'])}, A2 {_fmt(h['A2'])}, A3 {_fmt(h['A3'])}")
            out["H2"] = (["опровергнута", "частично", "частично", "подтвердилась"][sum(checks)], txt)

    def pair(hid, a, b, checks_fn):
        m = _missing([a, b], idx)
        if m:
            out[hid] = (m, "")
            return
        checks, txt = checks_fn(idx[a], idx[b])
        if any(c is None for c in checks):
            out[hid] = (ND, txt)
            return
        n = sum(checks)
        out[hid] = ("подтвердилась" if n == len(checks) else "опровергнута" if n == 0 else "частично", txt)

    def h3(a4, a3):
        l4, l3 = num(a4, "latency_p50"), num(a3, "latency_p50")
        q4, q3 = num(a4, "answer_match"), num(a3, "answer_match")
        txt = (f"latency_p50 A4 {_fmt(l4)} с vs A3 {_fmt(l3)} с; answer_match A4 {_fmt(q4)} vs A3 {_fmt(q3)}; "
               "таблицы и рукопись отдельно в gold не размечены")
        return [None if None in (l4, l3) else l4 > l3, None if None in (q4, q3) else q4 < q3], txt

    def h4(f4, f2):
        r4, r2 = num(f4, "refusal_accuracy"), num(f2, "refusal_accuracy")
        a4, a2 = num(f4, "answer_match"), num(f2, "answer_match")
        txt = f"refusal_accuracy LoRA {_fmt(r4)} vs база {_fmt(r2)}; answer_match LoRA {_fmt(a4)} vs база {_fmt(a2)}"
        if None in (r4, r2, a4, a2):
            return [None], txt
        return [r4 > r2, (r4 - r2) > (a4 - a2)], txt

    def h5(f2, f5):
        a2, a5 = num(f2, "answer_match"), num(f5, "answer_match")
        m2, m5 = num(f2, "peak_ram_mb"), num(f5, "peak_ram_mb")
        s2, s5 = num(f2, "model_size_mb"), num(f5, "model_size_mb")
        txt = (f"answer_match Q4 {_fmt(a2)} vs fp16 {_fmt(a5)}; peak_ram_mb Q4 {_fmt(m2)} vs fp16 {_fmt(m5)}; "
               f"model_size_mb Q4 {_fmt(s2)} vs fp16 {_fmt(s5)}")
        save = None if None in (m2, m5) else m2 < m5
        if save is None and None not in (s2, s5):
            save = s2 < s5
        return [None if None in (a2, a5) else abs(a2 - a5) <= 0.05, save], txt

    def h6(a6, a3):
        l6, l3 = num(a6, "latency_p95"), num(a3, "latency_p95")
        q6, q3 = num(a6, "answer_match"), num(a3, "answer_match")
        txt = (f"latency_p95 A6 {_fmt(l6)} с vs A3 {_fmt(l3)} с; answer_match A6 {_fmt(q6)} vs A3 {_fmt(q3)}; "
               "сравнение по всему gold, отдельной выборки длинных документов нет")
        return [None if None in (l6, l3) else l6 > l3, None if None in (q6, q3) else q6 < q3], txt

    pair("H3", "A4", "A3", h3)
    pair("H4", "F4", "F2", h4)
    pair("H5", "F2", "F5", h5)
    pair("H6", "A6", "A3", h6)
    return out


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows:
        lines.append("| " + " | ".join("—" if c in (None, "") else str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(lines)


def results_table(rows: list[dict]) -> str:
    return md_table(TABLE_COLS, [[r.get(c, "") for c in TABLE_COLS] for r in rows])


def plot(rows: list[dict], img_dir: Path) -> Path | None:
    pts = [(r["id"], num(r, "latency_p50"), num(r, "answer_match")) for r in ok(rows)]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    if not pts:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    ax.scatter([p[1] for p in pts], [p[2] for p in pts], color="#2b6cb0", s=28, zorder=3)
    for vid, x, y in pts:
        ax.annotate(vid, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8, color="#333333")
    ax.set_xlabel("latency_p50, с")
    ax.set_ylabel("answer_match")
    ax.set_title("Качество и время ответа по вариантам")
    ax.grid(True, color="#e2e2e2", linewidth=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path = img_dir / "quality_vs_latency.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _q_text(details: dict, vid: str, qid: str) -> dict:
    for q in per_question(details, vid):
        if str(q.get("id") or q.get("qid") or q.get("question")) == qid:
            return q
    return {}


def _short(s, n=160) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n].rstrip() + "…"


def _got_quote(q: dict) -> str:
    for k in ("quote", "pred_quote", "got_quote"):
        if q.get(k):
            return q[k]
    res = q.get("results") or []
    if res and isinstance(res[0], dict):
        return res[0].get("quote", "")
    return ""


def failures_section(rows: list[dict], details: dict) -> str:
    out = []
    for r in rows:
        if r.get("status") != "ok":
            status = "прогон не завершился" if r["status"] == "failed" else "вариант пропущен"
            out.append(f"- **{r['id']} {r['name']}**: {status}. Причина: {r.get('reason') or ND}")
            continue
        notes = (r.get("notes") or "").removeprefix("ошибки: ")
        ids = [x.strip() for x in notes.split(",") if x.strip()]
        if not ids:
            out.append(f"- **{r['id']} {r['name']}**: ошибок на gold не найдено")
            continue
        out.append(f"- **{r['id']} {r['name']}**:")
        for qid in ids:
            q = _q_text(details, r["id"], qid)
            if not q:
                out.append(f"  - {qid}")
                continue
            line = f"  - {qid}: «{_short(q.get('question'))}»"
            if q.get("answerable", True):
                got = _got_quote(q)
                line += f"; ожидалось «{_short(q.get('gold_quote'), 100)}»"
                line += f"; получено «{_short(got, 100)}»" if got else "; ответа нет"
            else:
                line += "; вопрос без ответа, но модель ответила"
            out.append(line)
    return "\n".join(out)


def _row_word(r: dict | None, col: str) -> str:
    return _fmt(num(r, col))


def build(results_dir: Path, out: Path, img_dir: Path) -> str:
    rows, data = load(results_dir)
    meta = data.get("meta", {})
    details = data.get("details", {})
    approaches = {r["id"]: r.get("approach") for r in data.get("rows", []) if r.get("approach")}
    for r in rows:
        r.setdefault("approach", approaches.get(r["id"], "rag"))
    idx = by_id(rows)
    matrix = decision_matrix(rows, {r["id"]: r["approach"] for r in rows})
    hv = verdicts(rows, details)
    img = plot(rows, img_dir)
    best = matrix[0] if matrix else None
    best_row = idx.get(best["id"]) if best else None
    parts = []

    if meta.get("mock"):
        parts.append("> # ДЕМО НА МОКАХ, не реальные результаты\n>\n> Прогон сделан с `--mock`: вместо LLM "
                     "эвристика, вместо эмбеддингов хэш, вместо VLM заглушка. Числа ниже проверяют только "
                     "обвязку и ничего не говорят о качестве подходов.\n")
    parts.append("# Сравнение подходов и обоснование выбора\n")
    parts.append("Документ собирается скриптом `docs/build_approaches.py` из `experiments/results/all.csv` и "
                 "`results.json`. Числа в таблицах сверяет `docs/check_approaches.py`\n")

    parts.append("## 1. Задача и требования\n")
    parts.append("Пользователь загружает PDF, скан или фото и пишет, что найти. Для каждого пункта система "
                 "возвращает краткий вывод, дословную цитату из документа, страницу и координаты для подсветки. "
                 "Цитату можно сверить с исходной страницей. При локальном запуске модели и OCR "
                 "работают на компьютере пользователя.\n")

    parts.append("## 2. Кандидаты (гипотезы до эксперимента)\n")
    for title, text in CANDIDATES:
        parts.append(f"**{title}.** {text}\n")
    parts.append("Гипотезы, которые проверял:\n")
    parts.append("\n".join(f"- {k}: {v}" for k, v in HYPOTHESES.items()) + "\n")

    parts.append("## 3. Методика\n")
    pq = next((per_question(details, r["id"]) for r in rows if per_question(details, r["id"])), [])
    if pq:
        docs = {q.get("doc") for q in pq if q.get("doc")}
        types: dict[str, int] = {}
        for q in pq:
            types[q.get("type") or "без типа"] = types.get(q.get("type") or "без типа", 0) + 1
        ans = sum(1 for q in pq if q.get("answerable", True))
        parts.append(f"- Gold-набор: {len(docs)} документов, {len(pq)} вопросов ({ans} с ответом, {len(pq) - ans} "
                     f"без ответа); типы: " + ", ".join(f"{k} {v}" for k, v in sorted(types.items())))
    else:
        parts.append(f"- Gold-набор: {ND} (в results.json нет per_question)")
    parts.append("- Метрики: hit_at_k (нужный фрагмент в top-k), quote_exact (доля цитат, дословно найденных в "
                 "тексте), answer_match (IoU цитаты с gold по символам >= 0.5), refusal_accuracy (доля верных "
                 "отказов на вопросах без ответа), cer (ошибка распознавания на OCR-страницах), latency_p50/p95 в "
                 "секундах, peak_ram_mb, model_size_mb (из ollama /api/tags)")
    parts.append("- Один gold и один код оценки (`eval/metrics.py`) для всех вариантов; меняется один фактор, "
                 "остальное по `config.yaml`")
    hw = meta.get("hardware", {})
    parts.append(f"- Железо: {hw.get('platform', ND)}, CPU {hw.get('cpu_count', ND)}, RAM {hw.get('ram_gb', ND)} ГБ, "
                 f"NVIDIA GPU: {'да' if hw.get('nvidia_gpu') else 'нет'}")
    ver = meta.get("versions", {})
    parts.append(f"- seed {meta.get('seed', ND)}, temperature {meta.get('temperature', ND)}, Python "
                 f"{ver.get('python', ND)}, ollama {ver.get('ollama') or ND}")
    libs = ", ".join(f"{k} {v}" for k, v in (ver.get("libs") or {}).items() if v)
    parts.append(f"- Библиотеки: {libs or ND}")
    models = ", ".join(f"{k} ({v})" for k, v in (ver.get("ollama_models") or {}).items())
    parts.append(f"- Модели ollama: {models or ND}\n")

    parts.append("## 4. Результаты\n")
    parts.append("Прочерк означает, что метрика отсутствует или неприменима.\n")
    for axis in sorted({r["axis"] for r in rows}):
        parts.append(f"### Ось {axis}. {AXES.get(axis, '')}\n")
        parts.append(results_table([r for r in rows if r["axis"] == axis]) + "\n")
    if img:
        parts.append(f"![Качество и время ответа](img/{img.name})\n")
    else:
        parts.append(f"График качество vs latency: {ND} (нет запущенных вариантов с метриками)\n")

    parts.append("## 5. Разбор неудач\n")
    parts.append("До трёх вопросов gold, где вариант ошибся (из колонки notes)\n")
    parts.append(failures_section(rows, details) + "\n")

    parts.append("## 6. Решение\n")
    parts.append("### Матрица решений\n")
    parts.append("Веса: дословность 30%, поиск 25%, отказы 15%, локальность 20%, простота 10%. "
                 "Шкала каждого критерия 0..1:\n")
    parts.append("- дословность = quote_exact как есть\n- поиск = среднее hit_at_k и answer_match\n"
                 "- отказы = refusal_accuracy\n- локальность = 1 - среднее min-max нормированных latency_p95 и "
                 "peak_ram_mb среди запущенных вариантов (самый быстрый и лёгкий = 1)\n"
                 "- простота = экспертная оценка по типу подхода:")
    parts.append("\n".join(f"  - {k}: {v[0]} - {v[1]}" for k, v in SIMPLICITY.items()))
    parts.append("\nМетрика, которой нет, даёт 0 по своему критерию. Итог считает код\n")
    if matrix:
        parts.append(md_table(["id", "дословность", "поиск", "отказы", "локальность", "простота", "итог"],
                              [[m["id"], m["verbatim"], m["search"], m["refusal"], m["local"], m["simple"],
                                m["score"]] for m in matrix]) + "\n")
        parts.append(f"**Выбор: {best['id']} {best_row['name']}** с итогом {best['score']}: quote_exact "
                     f"{_row_word(best_row, 'quote_exact')}, hit_at_k {_row_word(best_row, 'hit_at_k')}, answer_match "
                     f"{_row_word(best_row, 'answer_match')}, refusal_accuracy "
                     f"{_row_word(best_row, 'refusal_accuracy')}, latency_p95 {_row_word(best_row, 'latency_p95')} с\n")
        parts.append("Отвергнуто:\n")
        names = {"verbatim": "дословность", "search": "поиск", "refusal": "отказы", "local": "локальность",
                 "simple": "простота"}
        for m in matrix[1:]:
            weakest = max(WEIGHTS, key=lambda k: WEIGHTS[k] * (best[k] - m[k]))
            parts.append(f"- {m['id']} {idx[m['id']]['name']}: итог {m['score']}, больше всего проигрывает по "
                         f"критерию «{names[weakest]}» ({m[weakest]} против {best[weakest]})")
        for r in rows:
            if r.get("status") != "ok":
                parts.append(f"- {r['id']} {r['name']}: не оценён, {r['status']}: {r.get('reason') or ND}")
        parts.append("")
    else:
        parts.append(f"Матрица: {ND}, ни один вариант не запустился. Выбор по числам сделать нельзя\n")
    parts.append("### Гипотезы\n")
    parts.append(md_table(["гипотеза", "вердикт", "числа"],
                          [[f"{k}: {HYPOTHESES[k]}", hv[k][0], hv[k][1]] for k in HYPOTHESES]) + "\n")

    parts.append("## 7. Ограничения\n")
    a1 = idx.get("C2")
    parts.append(f"- Таблицы: блоки OCR и текстового слоя теряют структуру строк и столбцов; отдельной разметки "
                 f"таблиц в gold нет, поэтому числа по ним: {ND}")
    parts.append(f"- Эталонный набор не содержит рукописных страниц. CER Tesseract "
                 f"на печатных OCR-страницах в этом наборе: {_row_word(a1, 'cer')}.")
    parts.append("- Очень длинные документы: поиск масштабируется, но top-k ограничивает, сколько текста видит "
                 f"модель; hit_at_k при top-k 3/6/10: {_row_word(idx.get('G1'), 'hit_at_k')} / "
                 f"{_row_word(idx.get('G2'), 'hit_at_k')} / {_row_word(idx.get('G3'), 'hit_at_k')}")
    parts.append("- Дальше: разметка таблиц, реранкер поверх RRF, VLM только для страниц с низкой уверенностью OCR, "
                 "больше документов в gold\n")

    parts.append("## 8. Шпаргалка для рассказа\n")
    parts.append("### Питч на 60 секунд\n")
    tried = ", ".join(f"{i} {idx[i]['name']}" for i in ("A1", "A3", "A4", "A6", "B1") if i in idx)
    if best:
        b1 = idx.get("B1")
        parts.append(f"Задача — найти нужный пункт в договоре или скане и показать его в исходном документе. "
                     f"Варианты {tried} вошли в программу оценки. По матрице выбран {best['id']} "
                     f"({best_row['name']}). Модель выбирает фрагменты, а программа извлекает текст цитаты. "
                     f"На эталонном наборе quote_exact составила {_row_word(best_row, 'quote_exact')} "
                     f"(B1: {_row_word(b1, 'quote_exact')}), answer_match — {_row_word(best_row, 'answer_match')}. "
                     f"Медианное время ответа в этом прогоне — {_row_word(best_row, 'latency_p50')} с.\n")
    else:
        parts.append(f"Питч: {ND}, ни один вариант не запустился\n")
    parts.append("### Пробовал / результат / почему не выбрал\n")
    trows = []
    for r in rows:
        if r["axis"] not in ("A", "B", "F"):
            continue
        if r.get("status") != "ok":
            res, why = f"{r['status']}: {r.get('reason') or ND}", "не измерен"
        else:
            res = f"quote_exact {_row_word(r, 'quote_exact')}, answer_match {_row_word(r, 'answer_match')}, p95 " \
                  f"{_row_word(r, 'latency_p95')} с"
            m = next((x for x in matrix if x["id"] == r["id"]), None)
            why = "выбран" if best and r["id"] == best["id"] else f"итог матрицы {m['score']} < {best['score']}"
        trows.append([f"{r['id']} {r['name']}", res, why])
    parts.append(md_table(["пробовал", "результат", "почему не выбрал"], trows) + "\n")
    parts.append("### Ответы на вопросы\n")
    a3, a4, f1, f2, f3, f4 = (idx.get(i) for i in ("A3", "A4", "F1", "F2", "F3", "F4"))
    b1, b2 = idx.get("B1"), idx.get("B2")
    qa = [
        ("Что даёт локальный запуск?", "Файл остаётся на компьютере пользователя. Интерфейс показывает "
         f"источник цитаты и страницу, а quote_exact выбранного варианта составила "
         f"{_row_word(best_row, 'quote_exact')}."),
        ("Почему не один VLM?", f"A4 (VLM по страницам): answer_match {_row_word(a4, 'answer_match')}, latency_p50 "
         f"{_row_word(a4, 'latency_p50')} с против {_row_word(a3, 'answer_match')} и {_row_word(a3, 'latency_p50')} с "
         f"у hybrid A3; статус A4: {(a4 or {}).get('status', ND)}"),
        ("Почему не большая модель?", f"qwen3 0.6b / 1.7b / 4b: answer_match {_row_word(f1, 'answer_match')} / "
         f"{_row_word(f2, 'answer_match')} / {_row_word(f3, 'answer_match')}, peak_ram_mb "
         f"{_row_word(f1, 'peak_ram_mb')} / {_row_word(f2, 'peak_ram_mb')} / {_row_word(f3, 'peak_ram_mb')}. "
         "Оценка памяти относится к процессу пайплайна. Модель выбирает фрагменты из подготовленного контекста."),
        ("Зачем дообучать, если есть промпт?", f"LoRA (F4): refusal_accuracy {_row_word(f4, 'refusal_accuracy')} "
         f"против {_row_word(f2, 'refusal_accuracy')} у базы; вердикт H4: {hv['H4'][0]}"),
        ("Как гарантируете, что цитата не выдумана?", "Модель возвращает только id фрагментов, текст цитаты берёт "
         f"код из документа и проверяет подстрокой (флаг verified). quote_exact B2 {_row_word(b2, 'quote_exact')}, "
         f"B1 {_row_word(b1, 'quote_exact')}"),
        ("Что не работает?", "Таблицы и рукопись (см. раздел 7), вопросы, ответ на которые разбросан по многим "
         "местам документа; конкретные ошибки в разделе 5"),
        ("Как масштабировать на длинные документы?", "Индекс строится один раз и кэшируется, модель видит только "
         f"top-k чанков. A6 (весь текст в контекст): latency_p95 {_row_word(idx.get('A6'), 'latency_p95')} с "
         f"против {_row_word(a3, 'latency_p95')} с у A3; вердикт H6: {hv['H6'][0]}"),
    ]
    parts.append("\n".join(f"- **{q}** {a}" for q, a in qa) + "\n")
    parts.append("### Пример провала альтернативы\n")
    parts.append(failure_example(rows, details) + "\n")

    text = "\n".join(parts).rstrip() + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def failure_example(rows: list[dict], details: dict) -> str:
    for vid in ("B1", "A4", "A6", "A1"):
        for q in per_question(details, vid):
            got = _got_quote(q)
            bad_quote = q.get("quote_exact") in (False, 0, 0.0) and got
            if bad_quote or (q.get("answerable", True) and q.get("answer_match") is False and got):
                return (f"{vid}, вопрос «{_short(q.get('question'))}». Ожидалось: «{_short(q.get('gold_quote'), 200)}». "
                        f"Вариант вернул: «{_short(got, 200)}». В выбранной схеме модель не пишет текст цитаты: "
                        "код берёт его из документа по id фрагмента и проверяет подстрокой")
    return f"{ND}: в per_question нет вопроса, где альтернатива вернула неверную цитату"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Собрать docs/APPROACHES.md из результатов экспериментов")
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--img-dir")
    a = ap.parse_args(argv)
    out = Path(a.out)
    rd = Path(a.results_dir)
    if not (rd / "all.csv").exists():
        print(f"нет {rd / 'all.csv'}: сначала python experiments/run_experiments.py --all", file=sys.stderr)
        return 2
    build(rd, out, Path(a.img_dir) if a.img_dir else out.parent / "img")
    print(f"собран {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
