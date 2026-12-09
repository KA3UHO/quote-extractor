import argparse
import json


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                m = json.loads(line)["messages"]
                rows.append({"prompt": m[:2], "completion": m[2:]})
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="QLoRA дообучение экстрактора (TRL + peft)")
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B", help="или Qwen/Qwen3-0.6B")
    ap.add_argument("--train", default="training/data/train.jsonl")
    ap.add_argument("--val", default="training/data/val.jsonl")
    ap.add_argument("--out", default="training/out/qwen3-extractor-lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args(argv)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = None if a.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=quant, dtype=dtype, device_map="auto")
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    args = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        gradient_checkpointing=True,
        max_length=a.max_length,
        completion_only_loss=True,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_strategy="steps",
        save_steps=a.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        bf16=bf16,
        fp16=not bf16 and torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(load_rows(a.train)),
        eval_dataset=Dataset.from_list(load_rows(a.val)),
        processing_class=tok,
        peft_config=lora,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)],
    )
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print(f"адаптер сохранён в {a.out}, лучший eval_loss {trainer.state.best_metric}")


if __name__ == "__main__":
    main()
