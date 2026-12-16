#!/usr/bin/env bash
# Run from Part3 following data preparation. Use a clean results directory.
set -euo pipefail
cd "$(dirname "$0")/.."
src=$PWD
run=results/dialog_20261217a
arms=${1:-ABCDEF}
case "$arms" in
    ABCDEF|EF) ;;
    *) echo 'Usage: bash scripts/run_dialog.sh [ABCDEF|EF]' >&2; exit 2 ;;
esac
if [[ -e "$run" ]]; then
    echo "Refusing to overwrite $run. Use a clean checkout." >&2
    exit 1
fi
export PART3_MODEL="${PART3_MODEL:-$HOME/paper/models/Qwen3-8B}"
teacher="${PART3_TEACHER:-$HOME/paper/models/Qwen3-14B}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
p1=AI4PsychologyFinalProject-Part1
p2=AI4PsychologyFinalProject-Part2
test -x .venv/bin/python
for f in "$PART3_MODEL/config.json" "$teacher/config.json" "../$p1/handoff.py" \
    "../$p2/part2/state.py" "../$p2/part2/prompt.txt" data/{test,train,zh,val}.jsonl; do
    if [[ ! -s "$f" ]]; then echo "Missing $f" >&2; exit 1; fi
done
if [[ "$arms" == ABCDEF ]]; then
    test -s results/train/best/adapter_model.safetensors
    test -s results/credit_20261215a/experiment/F1_43/best/adapter_model.safetensors
fi
.venv/bin/python -m part3.gen_pairs
mkdir -p "$run"/{logs,data,part2,part3} "$run/$p1"
cp part3/*.py "$run/part3/"
cp "../$p1/handoff.py" "$run/$p1/"
cp "../$p2/part2/"{state.py,prompt.txt} "$run/part2/"
cp private/dialog_data/{inputs.jsonl,source.json} "$run/data/"
cd "$run"
ln -s ../../.venv .venv
trap 'echo $? > logs/finish.exit' EXIT
stage() {
    local task=$1
    shift
    .venv/bin/python -u -m "part3.$task" "$@" 2>&1 | tee -a "logs/$task.log"
}
stage gen_translate
stage gen_public
PART3_MODEL="$teacher" stage gen_teacher
stage gen_dataset
stage gen_train
stage gen_grpo --smoke --out smoke
stage gen_grpo --out F
stage gen_eval --arms "$arms"
stage gen_public_eval --arms "$arms"
PART3_MODEL="$teacher" stage gen_blind
if [[ "$arms" == ABCDEF ]]; then
    stage gen_audit
    (cd "$src" && .venv/bin/python -m part3.gen_report)
else
    .venv/bin/python -c 'from part3.gen_audit import verify_training; print(verify_training())'
fi
