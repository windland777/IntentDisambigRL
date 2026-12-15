#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_dir="$HOME/cache/intent"
mkdir -p "$run_dir"
exec 9>"$run_dir/e9.lock"
flock -n 9
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python_bin="$HOME/venvs/verl/bin/python"
"$python_bin" -B -u train.py >> "$run_dir/e9_train.log" 2>&1
"$python_bin" -B -u evaluate.py >> "$run_dir/e9_eval.log" 2>&1
