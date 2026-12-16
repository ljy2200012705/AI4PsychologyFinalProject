#!/usr/bin/env bash
# Run from the immutable snapshot in the new experiment directory.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$(pwd)"
project="$(cd ../.. && pwd)"
py="$project/.venv/bin/python"
export CUDA_VISIBLE_DEVICES="${1:?GPU number}" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PART3_MODEL="$HOME/paper/models/Qwen3-8B"
exec >> "$root/train.log" 2>&1
trap 'rc=$?; echo "$(date -u +%FT%TZ) queue exit $rc"; echo "$rc" > "$root/exit_code"' EXIT
date -u
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
[[ "$free" -ge 35000 ]] || { echo 'Requested GPU is occupied'; exit 3; }
"$py" -m unittest discover -s tests -p 'test_credit.py' -v
"$py" -m part3.credit_train "$root/experiment" "$project/results/rl_v2/D"
"$py" -m part3.credit_summary "$root/experiment"
