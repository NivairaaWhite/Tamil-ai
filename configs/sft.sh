#!/usr/bin/env bash
# Supervised fine-tuning on chat records.   Usage:  DATA=chats.jsonl ./configs/sft.sh
# Record format: examples/sft_example.jsonl (tools: examples/tool_example.jsonl,
# images and audio: generate a sample with examples/make_multimodal_example.py).
set -euo pipefail

DATA=${DATA:?set DATA to a chat .jsonl file}
RUN=${RUN:-run}
BASE=${BASE:-$RUN/pretrain/model}
STEPS=${STEPS:-2000}
BATCH=${BATCH:-8}
SEQ=${SEQ:-1024}
LR=${LR:-2e-5}
WARMUP=${WARMUP:-50}
LORA=${LORA:-0}                # >0 trains LoRA adapters of that rank (merged into model/ at the end)
NPROC=${NPROC:-1}
DEVICE=${DEVICE:-auto}

if [ "$NPROC" -gt 1 ]; then LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m tamil_ai); else LAUNCH=(python -m tamil_ai); fi
"${LAUNCH[@]}" train --mode sft --model "$BASE" --data "$DATA" --out "$RUN/sft" \
  --steps "$STEPS" --batch-size "$BATCH" --seq-len "$SEQ" --lr "$LR" --warmup "$WARMUP" --lora-r "$LORA" --device "$DEVICE"
echo "fine-tuned model: $RUN/sft/model"
