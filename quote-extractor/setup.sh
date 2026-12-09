#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

WITH_VLM=0
for arg in "$@"; do
  case "$arg" in
    --with-vlm) WITH_VLM=1 ;;
    *) echo "Неизвестный флаг: $arg (есть только --with-vlm)"; exit 2 ;;
  esac
done

PY=""
for cand in python3.13 python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Нужен Python 3.11+. macOS: brew install python@3.11, Linux: sudo apt install python3.11 python3.11-venv"
  exit 1
fi
echo "Python: $($PY --version)"

if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev,dense,plots]"

if ! command -v tesseract >/dev/null 2>&1; then
  echo "tesseract не найден. Установите:"
  echo "  macOS: brew install tesseract tesseract-lang"
  echo "  Linux: sudo apt install tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng"
elif ! tesseract --list-langs 2>&1 | grep -qx rus; then
  echo "У tesseract нет русского языка:"
  echo "  macOS: brew install tesseract-lang"
  echo "  Linux: sudo apt install tesseract-ocr-rus"
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama не найден. Скачайте и установите: https://ollama.com/download"
  echo "Потом запустите ollama и снова ./setup.sh"
  exit 1
fi
if ! ollama list >/dev/null 2>&1; then
  echo "ollama установлен, но не запущен. Запустите приложение Ollama или 'ollama serve' в отдельном терминале"
  exit 1
fi

for m in qwen3:1.7b qwen3:0.6b qwen3:4b; do
  ollama pull "$m"
done
if [ "$WITH_VLM" = 1 ]; then
  ollama pull qwen2.5vl:3b
fi

.venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; [S(m) for m in ('BAAI/bge-m3', 'intfloat/multilingual-e5-small')]"

.venv/bin/python doctor.py
