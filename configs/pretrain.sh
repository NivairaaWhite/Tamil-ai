#!/usr/bin/env bash
# Tokenizer -> init -> prepare -> pretrain.   Usage:  CORPUS=corpus/ ./configs/pretrain.sh
#
# Override anything with environment variables, e.g.
#   SIZE=base STEPS=40000 NPROC=8 CORPUS=/data/ta_en ./configs/pretrain.sh
# NPROC > 1 runs the training step under torchrun (one process per GPU).
set -euo pipefail

CORPUS=${CORPUS:?set CORPUS to a .txt/.md/.jsonl file or a directory of them}
RUN=${RUN:-run}
SIZE=${SIZE:-small}            # tiny | small | base | large | xl   (see README for sizes)
VOCAB=${VOCAB:-32000}
STEPS=${STEPS:-20000}
BATCH=${BATCH:-16}             # sequences per GPU per micro-step
ACCUM=${ACCUM:-4}              # micro-steps per optimizer step
SEQ=${SEQ:-1024}
LR=${LR:-6e-4}
WARMUP=${WARMUP:-500}
NPROC=${NPROC:-1}
DEVICE=${DEVICE:-auto}
EXTRA_INIT=${EXTRA_INIT:-}     # e.g. "--moe" or "--multimodal"

tamil() { python -m tamil_ai "$@"; }

[ -f "$RUN/tok/tokenizer.json" ] || tamil tokenizer --input "$CORPUS" --out "$RUN/tok" --vocab-size "$VOCAB"
[ -f "$RUN/init/config.json" ]   || tamil init --tokenizer "$RUN/tok" --size "$SIZE" --out "$RUN/init" --max-seq-len "$SEQ" $EXTRA_INIT
[ -f "$RUN/data/train.bin" ]     || tamil prepare --tokenizer "$RUN/tok" --input "$CORPUS" --out "$RUN/data" --split-paragraphs

if [ "$NPROC" -gt 1 ]; then
  LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m tamil_ai)
else
  LAUNCH=(python -m tamil_ai)
fi
# Re-running this script resumes from run/pretrain/checkpoint.pt.
"${LAUNCH[@]}" train --mode pretrain --model "$RUN/init" --data "$RUN/data" --out "$RUN/pretrain" \
  --steps "$STEPS" --batch-size "$BATCH" --grad-accum "$ACCUM" --seq-len "$SEQ" --lr "$LR" --warmup "$WARMUP" --device "$DEVICE"

tamil eval --model "$RUN/pretrain/model" --data "$RUN/data" --iters 50 --device "$DEVICE"
echo "pretrained model: $RUN/pretrain/model"
