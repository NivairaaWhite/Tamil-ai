#!/usr/bin/env bash
# Preference tuning (DPO) on chosen/rejected pairs.   Usage:  DATA=prefs.jsonl ./configs/dpo.sh
# Record format: examples/dpo_example.jsonl.  LoRA keeps memory low: the reference model is the same
# network with the adapters switched off.
set -euo pipefail

DATA=${DATA:?set DATA to a preference .jsonl file}
RUN=${RUN:-run}
BASE=${BASE:-$RUN/sft/model}
STEPS=${STEPS:-500}
BATCH=${BATCH:-4}
SEQ=${SEQ:-1024}
LR=${LR:-5e-6}
BETA=${BETA:-0.1}
LORA=${LORA:-16}
DEVICE=${DEVICE:-auto}

python -m tamil_ai train --mode dpo --model "$BASE" --data "$DATA" --out "$RUN/dpo" \
  --steps "$STEPS" --batch-size "$BATCH" --seq-len "$SEQ" --lr "$LR" --beta "$BETA" --lora-r "$LORA" --device "$DEVICE"
echo "preference-tuned model: $RUN/dpo/model"
