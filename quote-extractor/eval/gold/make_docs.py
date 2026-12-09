import json
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pymupdf as fitz  # noqa: E402

from src.fonts import cyrillic_font_path  # noqa: E402
from tests.fixtures import make_photo, render_lines_image  # noqa: E402

GOLD_DIR = Path(__file__).resolve().parent
DOCS_DIR = GOLD_DIR / "docs"
GOLD_PATH = GOLD_DIR / "gold.jsonl"

LEASE = [
    [
        "Договор аренды жилого помещения",
        "Арендодатель передаёт Арендатору во временное владение и пользование двухкомнатную квартиру общей площадью 54 квадратных метра по адресу г. Клагенфурт, ул. Садовая, д. 12, кв. 7.",
        "Квартира передаётся с мебелью и бытовой техникой согласно описи, которая является неотъемлемой частью настоящего договора.",
        "Срок аренды составляет 11 месяцев с даты подписания акта приёма и передачи квартиры.",
    ],
    [
        "Оплата и залог",
        "Ежемесячная арендная плата составляет 45000 рублей и вносится не позднее 5 числа текущего месяца банковским переводом на счёт Арендодателя.",
        "При подписании договора Арендатор вносит залог в размере 30000 рублей. Залог возвращается в течение 10 дней после окончания аренды при отсутствии повреждений имущества.",
        "Коммунальные платежи за электроэнергию и воду оплачивает Арендатор по показаниям счётчиков.",
    ],
    [
        "Права и обязанности сторон",
        "Арендатор не вправе сдавать квартиру в субаренду без письменного согласия Арендодателя.",
        "Содержание домашних животных в квартире допускается только с письменного согласия Арендодателя.",
        "Арендодатель вправе осматривать квартиру не чаще одного раза в месяц, предупредив Арендатора за два дня.",
        "Досрочное расторжение договора возможно по инициативе любой стороны при письменном уведомлении другой стороны не менее чем за 30 дней.",
    ],
]

MANUAL = [
    [
        "Инструкция по эксплуатации стиральной машины",
        "Перед первым использованием удалите транспортировочные болты с задней панели машины. Сохраните болты для будущей перевозки.",
        "Машину следует устанавливать на ровный и прочный пол. Выровняйте корпус с помощью регулируемых ножек.",
        "Подключайте машину только к розетке с заземлением. Не используйте удлинители и переходники.",
    ],
    [
        "Выбор программы",
        "Программа Хлопок предназначена для прочных тканей и стирает при температуре до 90 градусов.",
        "Программа Деликатная стирка подходит для шёлка и шерсти, максимальная температура 30 градусов, отжим не более 600 оборотов.",
        "Быстрая программа длится 15 минут и рассчитана на загрузку не более 2 килограммов слегка загрязнённого белья.",
    ],
    [
        "Уход и неисправности",
        "Фильтр сливного насоса нужно очищать один раз в месяц. Перед очисткой отключите машину от сети и подставьте ёмкость для воды.",
        "Если на дисплее появился код ошибки E21, проверьте, не засорён ли сливной шланг и фильтр насоса.",
        "Гарантийный срок на машину составляет 24 месяца с даты продажи.",
    ],
]

TEXTBOOK = [
    [
        "Методическое пособие по геометрии и алгебре",
        "Глава 3. Площади фигур",
        "Площадь круга вычисляется по формуле S равно пи умножить на квадрат радиуса.",
        "Задача 3.14. Найдите площадь круга радиусом 2 см. Ответ округлите до десятых.",
        "Задача 3.15. Найдите длину окружности, если площадь круга равна 50 квадратных сантиметров.",
    ],
    [
        "Площадь треугольника равна половине произведения основания на высоту, проведённую к этому основанию.",
        "Задача 3.16. Основание треугольника равно 8 см, высота равна 5 см. Найдите площадь треугольника.",
        "Задача 3.17. Площадь прямоугольника равна 48 квадратных сантиметров, одна из сторон равна 6 см. Найдите периметр прямоугольника.",
    ],
    [
        "Глава 4. Квадратные уравнения",
        "Квадратным называется уравнение вида a x в квадрате плюс b x плюс c равно нулю, где коэффициент a не равен нулю.",
        "Дискриминант вычисляется по формуле D равно b в квадрате минус четыре a c. Если дискриминант отрицателен, действительных корней нет.",
        "Задача 4.2. Решите уравнение x в квадрате минус 5 x плюс 6 равно нулю.",
        "Задача 4.7. При каком значении параметра уравнение x в квадрате плюс p x плюс 9 равно нулю имеет ровно один корень?",
    ],
    [
        "Глава 5. Проценты",
        "Процентом называется одна сотая часть числа.",
        "Задача 5.1. Цена товара составляла 1200 рублей и снизилась на 15 процентов. Найдите новую цену.",
        "Задача 5.3. Вклад в банке под 8 процентов годовых составил 5400 рублей через год. Найдите первоначальную сумму вклада.",
    ],
    [
        "Ответы к задачам",
        "Ответ к задаче 3.14: 12,6 квадратных сантиметра.",
        "Ответ к задаче 4.2: корни уравнения 2 и 3.",
        "Ответ к задаче 5.1: 1020 рублей.",
    ],
]

TOPICS = ["Векторы", "Тригонометрия", "Логарифмы", "Прогрессии", "Вероятность", "Производная", "Интеграл",
          "Комбинаторика", "Неравенства", "Системы уравнений"]
TEMPLATES = [
    "Задача {ch}.{n}. Вычислите значение выражения {a} умножить на {b} плюс {c} и запишите ответ.",
    "Задача {ch}.{n}. Поезд прошёл {a} километров за {b} часа. Найдите его среднюю скорость.",
    "Задача {ch}.{n}. В классе {a} учеников, из них {b} девочек. Какую долю составляют мальчики?",
    "Задача {ch}.{n}. Сторона квадрата равна {a} см. Найдите его периметр и площадь.",
]


def _extra_chapters() -> list[list[str]]:
    pages = []
    for i, topic in enumerate(TOPICS):
        ch = 6 + i
        page = [f"Глава {ch}. {topic}",
                f"В этой главе разбираются базовые упражнения по теме {topic.lower()} для самостоятельной работы."]
        for n in range(1, 7):
            a, b, c = 7 + 3 * n + i, 2 + (n + i) % 5, 11 + n * i
            page.append(TEMPLATES[(n + i) % len(TEMPLATES)].format(ch=ch, n=n, a=a, b=b, c=c))
        pages.append(page)
    return pages


TEXTBOOK = TEXTBOOK[:4] + _extra_chapters() + TEXTBOOK[4:]

RECIPES = [
    [
        "Сборник домашних рецептов",
        "Борщ. Нарежьте свёклу соломкой и потушите её с томатной пастой. В кипящий мясной бульон положите капусту и картофель, через 15 минут добавьте свёклу, морковь и лук. Варите ещё 10 минут.",
        "Перед подачей борщ должен настояться под крышкой не менее 20 минут. Подавайте со сметаной и зеленью.",
    ],
    [
        "Сырники. Смешайте 500 граммов творога, 2 яйца, 3 столовые ложки сахара и 4 столовые ложки муки. Сформируйте небольшие лепёшки и обжарьте на среднем огне по 3 минуты с каждой стороны.",
        "Блины. Взбейте 3 яйца с щепоткой соли и 2 ложками сахара, влейте пол литра молока и постепенно добавьте 250 граммов муки. Тесто должно постоять 30 минут.",
        "Хранить готовые блины можно в холодильнике до трёх суток.",
    ],
]

SCAN = [
    [
        "Объявление для жильцов дома",
        "Отключение горячей воды с 3 по 17 июня.",
        "Собрание жильцов состоится в субботу в 18 часов.",
    ],
]

PHOTO = [
    "Правила пользования прачечной",
    "Прачечная открыта с 8 до 22 часов.",
    "Сушильные машины нельзя загружать более чем на 7 кг.",
]

TEXT_DOCS = {
    "lease.pdf": LEASE,
    "manual.pdf": MANUAL,
    "textbook.pdf": TEXTBOOK,
    "recipes.pdf": RECIPES,
}


def _q(doc, question, gold=None, page=None, qtype="exact", extra=None, ocr=False):
    row = {"doc": doc, "question": question, "answerable": gold is not None, "gold_quote": gold,
           "gold_page": page, "type": qtype if gold is not None else "negative"}
    if extra:
        row["gold_quotes"] = [gold] + [g for g, _ in extra]
        row["gold_pages"] = [page] + [p for _, p in extra]
    if ocr:
        row["ocr"] = True
    return row


def gold_rows() -> list[dict]:
    L, M, T, R = LEASE, MANUAL, TEXTBOOK, RECIPES
    return [
        _q("lease.pdf", "что сказано про залог", L[1][2], 2),
        _q("lease.pdf", "какой срок аренды", L[0][3], 1),
        _q("lease.pdf", "сколько стоит аренда в месяц и до какого числа платить", L[1][1], 2, "semantic"),
        _q("lease.pdf", "можно ли держать кошку или собаку", L[2][2], 3, "semantic"),
        _q("lease.pdf", "как расторгнуть договор раньше срока", L[2][4], 3, "semantic"),
        _q("lease.pdf", "кто платит за свет и воду", L[1][3], 2, "semantic"),
        _q("lease.pdf", "залог; срок аренды", L[1][2], 2, "composite", extra=[(L[0][3], 1)]),
        _q("lease.pdf", "субаренда; осмотр квартиры арендодателем", L[2][1], 3, "composite", extra=[(L[2][3], 3)]),
        _q("lease.pdf", "штраф за курение в квартире"),
        _q("lease.pdf", "рецепт борща"),
        _q("lease.pdf", "сколько стоит место на парковке"),
        _q("manual.pdf", "транспортировочные болты", M[0][1], 1),
        _q("manual.pdf", "код ошибки E21", M[2][2], 3),
        _q("manual.pdf", "как стирать шерстяной свитер", M[1][2], 2, "semantic"),
        _q("manual.pdf", "как часто чистить фильтр насоса", M[2][1], 3, "semantic"),
        _q("manual.pdf", "можно ли включать машину через удлинитель", M[0][3], 1, "semantic"),
        _q("manual.pdf", "гарантийный срок; быстрая программа", M[2][3], 3, "composite", extra=[(M[1][3], 2)]),
        _q("manual.pdf", "сколько электроэнергии потребляет сушилка"),
        _q("manual.pdf", "как подключить машину к wifi"),
        _q("textbook.pdf", "Задача 3.14", T[0][3], 1),
        _q("textbook.pdf", "Задача 4.7", T[2][4], 3),
        _q("textbook.pdf", "Задача 5.3", T[3][3], 4),
        _q("textbook.pdf", "формула дискриминанта", T[2][2], 3),
        _q("textbook.pdf", "как найти площадь треугольника", T[1][0], 2, "semantic"),
        _q("textbook.pdf", "ответ к задаче 3.14", T[-1][1], len(T)),
        _q("textbook.pdf", "задача про скидку на товар", T[3][2], 4, "semantic"),
        _q("textbook.pdf", "Задача 3.16; Задача 4.2", T[1][1], 2, "composite", extra=[(T[2][3], 3)]),
        _q("textbook.pdf", "Задача 9.4", T[7][5], 8),
        _q("textbook.pdf", "задача про поезд, который ехал 3 часа", T[4][2], 5, "semantic"),
        _q("textbook.pdf", "теорема Пифагора"),
        _q("recipes.pdf", "рецепт борща", R[0][1], 1),
        _q("recipes.pdf", "как приготовить сырники", R[1][0], 2),
        _q("recipes.pdf", "сколько должно стоять тесто для блинов", R[1][1], 2, "semantic"),
        _q("recipes.pdf", "сколько хранить блины", R[1][2], 2, "semantic"),
        _q("recipes.pdf", "рецепт плова"),
        _q("scan_notice.pdf", "когда отключат горячую воду", SCAN[0][1], 1, "semantic", ocr=True),
        _q("scan_notice.pdf", "собрание жильцов", SCAN[0][2], 1, ocr=True),
        _q("scan_notice.pdf", "замена лифта"),
        _q("photo_laundry.png", "часы работы прачечной", PHOTO[1], 1, "semantic", ocr=True),
        _q("photo_laundry.png", "сушильные машины", PHOTO[2], 1, ocr=True),
    ]


def _estimate_height(text: str, size: float, width: float) -> float:
    per_line = max(1, int(width / (size * 0.55)))
    lines = sum(len(t) // per_line + 1 for t in text.split("\n"))
    return lines * size * 1.5 + size


def make_text_doc(path: Path, pages: list[list[str]]) -> Path:
    doc = fitz.open()
    font = cyrillic_font_path()
    left, right, top, bottom, width = 50, 545, 70, 800, 495
    for p_no, paras in enumerate(pages, 1):
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname="cyr", fontfile=font)
        y = top
        for i, para in enumerate(paras):
            size = 15 if (i == 0 and p_no == 1) or para.startswith("Глава") else 11
            h = _estimate_height(para, size, width)
            while True:
                rc = page.insert_textbox(fitz.Rect(left, y, right, y + h), para, fontname="cyr", fontsize=size)
                if rc >= 0:
                    break
                h += size * 1.5
            if y + h > bottom:
                raise ValueError(f"страница {p_no} в {path.name} не помещается")
            y += h + 8
        page.insert_text((50, 30), "Учебный набор документов", fontname="cyr", fontsize=8)
        page.insert_text((290, 825), str(p_no), fontname="cyr", fontsize=8)
    doc.save(str(path), garbage=4, deflate=True, no_new_id=True)
    doc.close()
    return path


def make_scan_doc(path: Path, pages: list[list[str]], dpi: int = 200) -> Path:
    doc = fitz.open()
    for paras in pages:
        img = render_lines_image(paras)
        buf = BytesIO()
        img.save(buf, format="PNG")
        page = doc.new_page(width=img.width * 72 / dpi, height=img.height * 72 / dpi)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(path), garbage=4, deflate=True, no_new_id=True)
    doc.close()
    return path


def builtin_docs() -> list[str]:
    return [*TEXT_DOCS, "scan_notice.pdf", "photo_laundry.png"]


def make_docs(out_dir: Path = DOCS_DIR, only_missing: bool = False) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    makers = {name: (lambda p, pages=pages: make_text_doc(p, pages)) for name, pages in TEXT_DOCS.items()}
    makers["scan_notice.pdf"] = lambda p: make_scan_doc(p, SCAN)
    makers["photo_laundry.png"] = lambda p: make_photo(p, PHOTO)
    paths = []
    for name, make in makers.items():
        path = out_dir / name
        if not (only_missing and path.exists()):
            make(path)
        paths.append(path)
    return paths


def merge_gold(gold_path: Path = GOLD_PATH) -> None:
    builtin = set(builtin_docs())
    user = []
    if gold_path.exists():
        user = [x for x in gold_path.read_text(encoding="utf-8").splitlines()
                if x.strip() and json.loads(x)["doc"] not in builtin]
    lines = [json.dumps(row, ensure_ascii=False) for row in gold_rows()] + user
    gold_path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")


def make_all(out_dir: Path = DOCS_DIR, gold_path: Path = GOLD_PATH) -> list[Path]:
    paths = make_docs(out_dir)
    merge_gold(gold_path)
    return paths


def check_gold(cfg: dict | None = None, gold_path: Path = GOLD_PATH, docs_dir: Path = DOCS_DIR,
               ocr_threshold: float = 0.8, skip_ocr: bool = False) -> list[str]:
    from eval.metrics import coverage
    from src.config import load_config
    from src.ingest import loader
    from src.resolver import doc_text_of, normalize_ws

    cfg = cfg or load_config()
    texts: dict[str, str] = {}
    blocks_by_doc: dict[str, list] = {}
    errors = []
    for line in gold_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not row["answerable"] or (skip_ocr and row.get("ocr")):
            continue
        name = row["doc"]
        if name not in texts:
            blocks_by_doc[name] = loader.load(docs_dir / name, cfg)
            texts[name] = normalize_ws(doc_text_of(blocks_by_doc[name]))
        pages = row.get("gold_pages") or [row["gold_page"]]
        for g, page in zip(row.get("gold_quotes") or [row["gold_quote"]], pages, strict=True):
            gn = normalize_ws(g)
            page_text = normalize_ws(" ".join(b.text for b in blocks_by_doc[name] if b.page == page))
            if row.get("ocr"):
                cov = coverage(gn, page_text)
                if cov < ocr_threshold:
                    errors.append(f"{name}: OCR-покрытие {cov:.2f} < {ocr_threshold}: {g}")
            elif gn not in page_text:
                errors.append(f"{name} стр. {page}: не найдено дословно: {g}")
    return errors


def main(argv: list[str], gold_dir: Path = GOLD_DIR) -> int:
    docs_dir, gold_path = gold_dir / "docs", gold_dir / "gold.jsonl"
    if "--check" not in argv:
        for p in make_all(docs_dir, gold_path):
            print(p)
        print(gold_path)
        return 0
    make_docs(docs_dir, only_missing=True)
    if not gold_path.exists():
        merge_gold(gold_path)
    errs = check_gold(gold_path=gold_path, docs_dir=docs_dir)
    print("\n".join(errs) or "gold.jsonl совпадает с документами")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
