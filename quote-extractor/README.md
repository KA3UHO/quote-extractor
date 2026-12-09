# Цитаты из документов

Локальный извлекатель дословных цитат из документов: PDF с текстовым слоем, скан PDF или фото страницы. Пишете, что нужно найти («что сказано про залог»), и получаете по каждому пункту краткий вывод, дословную цитату, номер страницы и подсветку на странице

## Демо

[Открыть демо в браузере](https://ka3uho.github.io/git_project/). Загрузите [учебный договор](eval/gold/docs/lease.pdf) и спросите «Что сказано про залог?». Приложение покажет цитату и подсветит её на странице 2.

> При подписании договора Арендатор вносит залог в размере 30000 рублей.

На эталонном наборе из 40 вопросов базовый RAG нашёл подходящую цитату в 26 из 32 вопросов с ответом и корректно отказал в 2 из 8 вопросов без ответа. У прямого разбора страниц с Qwen2.5-VL эти показатели составили 22 из 32 и 8 из 8.

[Отчёт об экспериментах](docs/APPROACHES.md) · [Базовая оценка](eval/results/baseline.md) · [Все результаты CSV](experiments/results/all.csv)

![Качество и время ответа по вариантам](docs/img/quality_vs_latency.png)

## Зачем

Приложение помогает найти нужный пункт в договоре, инструкции или скане и сверить цитату с оригиналом. При локальном запуске файл и запрос обрабатываются на компьютере пользователя. Опубликованное демо обрабатывает файлы на машине, где запущена модель, поэтому для пробы используйте учебный PDF.

## Архитектура

```
файл ─► [Ingest] ─► блоки {page,text,bbox}
                        │
                        ▼
                 [Chunker] ─► чанки {id,text,block_refs}
                        │
                        ▼
            [Index: BM25 + эмбеддинги] ◄── запрос
                        │ RRF fusion, top-k
                        ▼
                 [Extractor (LLM 0.6-3B, JSON schema)]
                        │ {items:[{summary, chunk_ids, span?}]}
                        ▼
                 [Quote resolver (код)] ─► цитата из исходного текста + bbox
                        │
                        ▼
                 [UI: Gradio, подсветка на странице]
```

Ключевой принцип: цитату режет код, а не модель. LLM только выбирает id чанков (и при желании границы спана внутри чанка) и пишет summary. Текст цитаты вырезается из исходного текста документа, поэтому он совпадает с источником по построению и его можно проверить. Если ответа в документе нет, система прямо отвечает «в документе этого нет». Принятые решения и допущения - в `DECISIONS.md`

## Требования к железу

- ОЗУ 8-16 ГБ (при 8 ГБ лучше взять лёгкие модели, см. «Troubleshooting»)
- Диск ~15 ГБ под модели ollama, эмбеддинги и кэш
- GPU не нужен. Он нужен только для дообучения, см. `training/README.md`
- ОС: macOS, Linux или Windows, Python 3.11+

## Установка

### Скриптом

macOS / Linux:

```bash
./setup.sh              # venv, пакеты, модели qwen3, прогрев эмбеддингов, doctor
./setup.sh --with-vlm   # плюс qwen2.5vl:3b для VLM-вариантов и fallback
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -WithVlm
```

Скрипт сам не ставит системные программы: tesseract и ollama нужно поставить вручную, скрипт подскажет команду

### Вручную

1. Python 3.11+, затем:
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -e ".[dev,dense,plots]"
   ```
   На Windows вместо `.venv/bin/python` - `.venv\Scripts\python.exe`
2. Tesseract с русским и английским:
   - macOS: `brew install tesseract tesseract-lang`
   - Linux: `sudo apt install tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng`
   - Windows: `winget install UB-Mannheim.TesseractOCR` (отметить Russian) или `choco install tesseract`, папку Tesseract-OCR добавить в PATH
3. Ollama: https://ollama.com/download, затем
   ```bash
   ollama pull qwen3:1.7b
   ollama pull qwen3:0.6b
   ollama pull qwen3:4b
   ollama pull qwen2.5vl:3b   # опционально
   ```
4. Проверка окружения:
   ```bash
   .venv/bin/python doctor.py          # ✓/✗ и команда, как починить
   .venv/bin/python doctor.py --json
   ```
   Код выхода 1, если не хватает обязательного: Python, пакеты, tesseract с rus, ollama с qwen3:1.7b

Дополнительные extras: `heic` (фото HEIC), `paddle` (PaddleOCR), `llamacpp` (бэкенд llama.cpp), `morph` (pymorphy3), `train` (дообучение)

## Запуск

Дальше `python` - это python из `.venv`

UI (Gradio, http://127.0.0.1:7860):

```bash
python -m src.app
python -m src.app --config my.yaml --port 7861
```

CLI:

```bash
python -m src.pipeline doc.pdf "что извлечь"
python -m src.pipeline doc.pdf "что сказано про залог" --json
```

Код выхода 3 значит, что ollama недоступен

Оценка на gold-наборе (hit@k, answer_match, refusal_accuracy, latency):

```bash
python eval/run_eval.py --stage retrieval   # только поиск, без LLM
python eval/run_eval.py --baseline          # полный прогон -> eval/results/baseline.json
python eval/run_eval.py --config x.yaml     # x.yaml накладывается поверх config.yaml
```

Эксперименты по осям (варианты в `experiments/configs/`):

```bash
python experiments/run_experiments.py --all
python experiments/run_experiments.py --axes A,B,F
python docs/build_approaches.py     # собирает docs/APPROACHES.md из experiments/results/
python docs/check_approaches.py     # сверяет числа в APPROACHES.md с результатами
```

Всё подряд одной командой, лог в `run_all.log`, в конце список созданных файлов:

```bash
./run_all.sh            # doctor, pytest, проверка gold, оценка, все эксперименты, APPROACHES.md
./run_all.sh --quick    # эксперименты только по осям A, B, F (обязательный минимум)
```

Windows: `powershell -ExecutionPolicy Bypass -File .\run_all.ps1 [-Quick]`

## Свои документы в gold

1. Положите файл в `eval/gold/docs/` (PDF, скан PDF или картинку)
2. Допишите строку в `eval/gold/gold.jsonl`, одна строка - один вопрос:
   ```json
   {"doc": "my.pdf", "question": "что сказано про штрафы", "answerable": true, "gold_quote": "Штраф составляет 1% от суммы за каждый день просрочки.", "gold_page": 3, "type": "exact"}
   ```
   - `type`: `exact`, `semantic`, `composite` или `negative`
   - `gold_quote` копируйте дословно из текста документа, не перепечатывайте руками: проверка ищет точную подстроку (пробелы и переносы нормализуются)
   - для вопроса без ответа: `"answerable": false`, `"type": "negative"`, без `gold_quote`
   - составной вопрос: `"gold_quotes": [...]` и `"gold_pages": [...]` вместо одиночных полей
   - для сканов и фото добавьте `"ocr": true`, тогда цитата сверяется нечётко (покрытие >= 0.8)
3. Проверьте, что цитаты действительно есть в документах:
   ```bash
   python eval/gold/make_docs.py --check
   ```
   `--check` ничего не перезаписывает, только создаёт недостающие встроенные документы. Без флага встроенные документы и их строки в `gold.jsonl` пересоздаются, ваши строки остаются в конце файла

## RAG vs VLM

Сравнение подходов (RAG с разными OCR, эмбеддингами, моделями и режимами цитаты против разбора страницы VLM-моделью) - в `docs/APPROACHES.md`: оси, матрица решений, вердикты по гипотезам. Чисел в README нет намеренно: они появляются после `./run_all.sh` на целевой машине, `docs/check_approaches.py` сверяет их с `experiments/results/`

## Структура

```
src/            пайплайн: ingest/ (PDF, OCR, фото), chunking, index (BM25+dense, RRF), llm, extractor, resolver, app (Gradio)
eval/           run_eval.py, metrics.py, gold/ (make_docs.py, gold.jsonl, docs/), results/
experiments/    configs/ (варианты по осям), run_experiments.py, results/
docs/           APPROACHES.md и скрипты его сборки и проверки
training/       датасет и LoRA-дообучение (офлайн, нужен GPU)
tests/          pytest на моках, без сети и реальных моделей
config.yaml     все настройки
doctor.py       проверка окружения
setup.sh/.ps1   установка
run_all.sh/.ps1 полный прогон
SPEC.md, DECISIONS.md   ТЗ и принятые решения
```

## Известные ограничения

Проверка на Windows с Ollama, Tesseract и реальными моделями прошла на эталонном наборе. Из 30 вариантов 20 дали метрики, 7 достигли тайм-аута генерации, 3 пропущены из-за дополнительных зависимостей. Подробности есть в [журнале](run_all.log).

- PaddleOCR (`ocr.engine: paddle`) и HEIC написаны, но не проверены: пакеты не ставились
- бэкенд llama.cpp (`llm.backend: llamacpp`) написан по документации и не запускался
- в части дообучения проверены сборка примеров и фильтр. Экспорт в GGUF, генерация датасета и само обучение в этот прогон не входили

## Troubleshooting

- **qwen3 пишет рассуждения и ломает JSON.** Клиент передаёт ollama `think: false`. Если версия ollama старая и не знает этот параметр, обновите ollama (https://ollama.com/download), иначе клиент повторит запрос без него и модель может начать «думать» вслух
- **«ollama недоступен» / код выхода 3.** Запустите приложение Ollama или `ollama serve`, проверьте `llm.host` в `config.yaml`, затем `python doctor.py`. Модель не скачана - `ollama pull qwen3:1.7b`
- **Мало памяти или медленно.** В `config.yaml`:
  ```yaml
  llm:
    model: qwen3:0.6b
  retrieval:
    dense_model: intfloat/multilingual-e5-small
  ```
  Совсем без эмбеддингов: `retrieval.dense_model: none` (останется только BM25)
- **tesseract не видит русский.** `tesseract --list-langs` должен показывать `rus`, иначе поставьте языковой пакет (см. «Установка»)
- **Нет кириллического шрифта для генерации gold.** Укажите путь к TTF: `QE_FONT=/path/to/DejaVuSans.ttf`, на Linux `sudo apt install fonts-dejavu-core`
