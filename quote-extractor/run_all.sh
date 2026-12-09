#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

QUICK=0
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    *) echo "Неизвестный флаг: $arg (есть только --quick)"; exit 2 ;;
  esac
done

PY=.venv/bin/python
[ -x "$PY" ] || { echo "Нет .venv, сначала ./setup.sh"; exit 1; }
LOG=run_all.log
STAMP=$(mktemp)
trap 'rm -f "$STAMP"' EXIT
: > "$LOG"

step() {
  echo "==> $*" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
}

if [ "$QUICK" = 1 ]; then
  EXP=(--axes A,B,F)
else
  EXP=(--all)
fi

step "$PY" doctor.py
step "$PY" -m pytest -q
step "$PY" eval/gold/make_docs.py --check
step "$PY" eval/run_eval.py --stage retrieval
step "$PY" eval/run_eval.py --baseline
step "$PY" experiments/run_experiments.py "${EXP[@]}"
step "$PY" docs/build_approaches.py
step "$PY" docs/check_approaches.py

echo "==> Созданные или обновлённые файлы:" | tee -a "$LOG"
find eval/results experiments/results docs eval/gold -type f -newer "$STAMP" ! -path '*__pycache__*' 2>/dev/null | sort | tee -a "$LOG"
echo "$LOG"
