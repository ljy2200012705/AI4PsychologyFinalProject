#!/usr/bin/env bash
# Run from the experiment root. No training data are sent to external APIs.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$1" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
trap 'echo $? > logs/finish.exit' EXIT
for i in $(seq 1 720); do
    if [[ -e logs/p3_text_grpo.exit && "$(cat logs/p3_text_grpo.exit)" != "0" ]]; then
        echo "GRPO failed. See logs/p3_text_grpo.log"; exit 1
    fi
    if [[ -e F/done.json && -e eval/mesc/E.json && -e eval/E/summary.json ]]; then
        if [[ "$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 37000 ]]; then break; fi
    fi
    sleep 5
done
test -s F/done.json && test -s eval/E/summary.json && test -s eval/mesc/E.json
test "$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 37000
if [[ ! -s eval/F/summary.json ]]; then .venv/bin/python -u -m part3.gen_eval --arms F; fi
if [[ ! -s eval/mesc/F.json ]]; then .venv/bin/python -u -m part3.gen_public_eval --arms F; fi
PART3_MODEL="$HOME/paper/models/Qwen3-14B" .venv/bin/python -u -m part3.gen_blind
.venv/bin/python -u -m part3.gen_audit
