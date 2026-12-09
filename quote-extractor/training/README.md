# Дообучение экстрактора

Офлайн-часть, в рантайм приложения не входит. Облачная модель используется только в `gen_dataset.py`

1. Датасет: `ANTHROPIC_API_KEY=... python -m training.gen_dataset docs/ --out training/data/raw.jsonl [--model claude-sonnet-5-5]`. Документы из `eval/gold/docs` исключаются по sha256. Типы вопросов: точный, смысловой, составной, плюс ~18% негативных. В user лежат реальные top-k чанки из того же поиска, что в приложении
2. Фильтр и сплит: `python -m training.filter_dataset training/data/raw.jsonl` - выкидывает невалидный JSON, несуществующие chunk_ids, пустые выводы; пишет `train.jsonl`, `val.jsonl` (90/10) и `review.jsonl` (100 примеров на ручную проверку)
3. Обучение: `python -m training.train_lora [--base Qwen/Qwen3-0.6B]` - QLoRA 4-bit, LoRA r=16 alpha=32 dropout 0.05, lr 2e-4, 3 эпохи, early stopping по val loss, loss только на ответе (prompt-completion формат TRL, `completion_only_loss`)
4. Экспорт и ollama: `export_gguf.md`

Нужны зависимости `pip install -e ".[train]"`. Скрипты 1, 3 и 4 здесь не запускались, проверены только сборка примеров и фильтр
