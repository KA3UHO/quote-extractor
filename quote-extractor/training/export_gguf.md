# Экспорт дообученной модели в GGUF и ollama

Не запускалось на этой машине, команды по документации peft, llama.cpp и ollama

## 1. Слить адаптер с базой (fp16)

```bash
python - <<'PY'
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-1.7B"
adapter = "training/out/qwen3-extractor-lora"
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained("training/out/merged", safe_serialization=True)
AutoTokenizer.from_pretrained(adapter).save_pretrained("training/out/merged")
PY
```

База грузится без 4-bit: сливать адаптер в квантованную модель нельзя

## 2. Конвертация в GGUF и квантизация

```bash
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements.txt
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build -j --target llama-quantize

python llama.cpp/convert_hf_to_gguf.py training/out/merged --outtype f16 \
  --outfile training/out/qwen3-extractor-f16.gguf
llama.cpp/build/bin/llama-quantize training/out/qwen3-extractor-f16.gguf \
  training/out/qwen3-extractor-q4_k_m.gguf Q4_K_M
```

## 3. Modelfile для ollama

```
FROM ./qwen3-extractor-q4_k_m.gguf

TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
<think>

</think>

"""

PARAMETER temperature 0
PARAMETER num_ctx 8192
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
```

Пустой блок `<think>` в шаблоне - так Qwen3 отвечает без рассуждений, как в обучении

```bash
cd training/out
ollama create qwen3-extractor:q4 -f Modelfile
ollama run qwen3-extractor:q4 "проверка"
```

Для fp16-варианта сделать второй Modelfile с `FROM ./qwen3-extractor-f16.gguf` и `ollama create qwen3-extractor:f16`. В `config.yaml` поменять `llm.model` и прогнать `run_eval.py` для base, f16 и q4

## Colab / RunPod

1. GPU от 16 ГБ (T4 в Colab хватает для 1.7B в QLoRA, A40/4090 на RunPod быстрее)
2. Залить репозиторий и `training/data/{train,val}.jsonl`
3. `pip install -e ".[train]"`
4. `python -m training.train_lora` (для 0.6B: `--base Qwen/Qwen3-0.6B`; на T4 без bf16 включится fp16)
5. Шаги 1-2 выполнить там же, скачать `qwen3-extractor-q4_k_m.gguf` и `-f16.gguf`, шаг 3 делать локально
