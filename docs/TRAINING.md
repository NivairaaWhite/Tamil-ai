# Training guide

From raw text to a model you can serve. Every command here is the real CLI; run `tamil-ai <command> --help`
for all options.

```
corpus ──► tokenizer ──► init ──► prepare ──► pretrain ──► SFT ──► (DPO) ──► serve
 text      32k BPE      random    shards      next-token    chats    prefs
                        weights                prediction
```

## 0. What to expect

A language model is made by its data and its compute. This codebase gives you a correct, tested training
loop; it cannot supply either of those. Plan around three constraints:

1. **Tamil text is the bottleneck, not code.** Large English corpora are easy to find; clean, large,
   licensed Tamil corpora are not. Past a few hundred million tokens you will be limited by how much good
   Tamil text you can legally collect. Mixing in English (and code) is normal and helps general ability.
2. **You are responsible for the data's licence and quality.** Deduplicate, strip boilerplate and markup,
   and remove personal data before training. The loop trains on whatever you give it.
3. **Check results with held-out data**, not with a few chats. A tiny model can memorise a corpus and look
   fluent on it. The bundled `demo` does exactly that, and its validation loss rises while its training
   loss falls.

## 1. Pick a size and a budget

Rules of thumb (they are estimates; measure on your hardware):

- Training compute is about **6 × parameters × tokens** FLOPs.
- A compute-balanced run uses roughly **20 tokens per parameter**. Training longer than that gives a better
  model of a given size at higher training cost.
- Memory with this trainer (fp32 master weights, AdamW, bf16/fp16 autocast, plain DDP) is about **16 bytes
  per parameter** for weights, gradients and optimizer state, plus activations.

| preset | parameters | tokens at 20/param | FLOPs (6·N·D) | about, on one A100-class GPU at 40% utilisation | weights + optimizer memory |
|---|---|---|---|---|---|
| tiny | 4.9M | 0.1B | 2.9e15 | seconds to minutes | 0.1 GB |
| small | 40M | 0.8B | 1.9e17 | ~25 minutes | 0.6 GB |
| base | 100M | 2B | 1.2e18 | ~3 hours | 1.6 GB |
| large | 1.2B | 24B | 1.7e20 | ~16 GPU-days | ~19 GB |
| xl | 5.8B | 116B | 4.0e21 | far beyond one machine | ~93 GB, needs sharding (not implemented) |

The time column assumes 125 TFLOP/s sustained (40% of a 312 TFLOP/s bf16 peak). A CPU is only suitable for
`tiny` and for checking that a pipeline works.

`xl` exists as a definition. With plain DDP every GPU holds the full model and optimizer, so it does not fit
common GPUs; training it would need FSDP or DeepSpeed, which this code does not include.

## 2. Tokenizer

```bash
tamil-ai tokenizer --input corpus/ --out run/tok --vocab-size 32000
```

`--input` takes `.txt`, `.md` or `.jsonl` files (`--text-field` names the JSON key) or directories of them.
Blank-line separated paragraphs count as documents. The Tamil block and all 256 bytes are always in the
vocabulary (see [ARCHITECTURE.md](ARCHITECTURE.md)); BPE merges are learned on top.

The command prints the **fertility** (tokens per word) of a sample. Compare it on held-out Tamil and
English text: if Tamil is much more expensive than English, train on more Tamil or raise `--vocab-size`.
Train the tokenizer on the same mixture you will pretrain on. A tokenizer fitted to the wrong language
mix spends its merges on the wrong words.

## 3. Initialise and prepare

```bash
tamil-ai init    --tokenizer run/tok --size base --out run/init            # add --moe and/or --multimodal
tamil-ai prepare --tokenizer run/tok --input corpus/ --out run/data --split-paragraphs
```

`init` writes a model directory (`config.json`, `model.safetensors`, `tokenizer.json`) and prints the real
parameter count. Options not on the command line (`rope_scaling`, `sliding_window`, `gradient_checkpointing`,
`dropout`, `tie_embeddings`) are fields of `config.json`: edit it before training.

`prepare` tokenises once into `train.bin` and `val.bin`. Documents are assigned to validation by a stable
hash, so re-running never leaks a document across the split. If your corpus is small, it moves the tail into
validation (at most 20%) and warns when validation is still too small to trust.

## 4. Pretrain

```bash
tamil-ai train --mode pretrain --model run/init --data run/data --out run/pretrain \
    --steps 20000 --batch-size 16 --grad-accum 4 --seq-len 1024 --lr 6e-4 --warmup 500
```

Global batch size is `batch-size × grad-accum × number of GPUs` sequences of `seq-len` tokens.

Multi-GPU is the same command under `torchrun` (verified here with two processes):

```bash
torchrun --standalone --nproc_per_node=8 -m tamil_ai train --mode pretrain ...
```

Starting points, not laws: peak learning rate around 6e-4 to 1e-3 for `small`, 3e-4 to 6e-4 for `base`, and
1e-4 to 3e-4 for `large`; warm up for a few hundred steps; keep `--weight-decay 0.1`. Schedules:
`cosine` (default), `linear`, `constant`, and `wsd` (warmup, then the peak rate held for the first 80% of
the run, then a linear decay over the last 20%). The curves to watch are in `run/pretrain/train_log.jsonl` and on the console.

**Resuming.** Run the identical command again. The trainer restores weights, optimizer and step from
`checkpoint.pt` and continues exactly where it stopped (`--no-resume` starts over). The result is
bit-for-bit the same as an uninterrupted run up to floating-point tolerance, which a test checks.

**Outputs** in `--out`: `checkpoint.pt` (resume state), `model/` (the deployable model, written at the end),
`best/` (a complete model directory holding the best-validation weights, when validation data exists), and `train_log.jsonl`.

Measure it any time:

```bash
tamil-ai eval --model run/pretrain/model --data run/data --iters 50
```

Perplexity is only comparable between models that use the same tokenizer and validation set.

## 5. Supervised fine-tuning (chat, tools, JSON)

A pretrained model continues text; SFT teaches it to follow instructions in the chat format.

```bash
tamil-ai train --mode sft --model run/pretrain/model --data chats.jsonl --out run/sft \
    --steps 2000 --batch-size 8 --seq-len 1024 --lr 2e-5 --warmup 50
```

One JSON object per line ([examples/sft_example.jsonl](../examples/sft_example.jsonl)):

```json
{"messages": [{"role": "user", "content": "தமிழ்நாட்டின் தலைநகரம் எது?"},
              {"role": "assistant", "content": "தமிழ்நாட்டின் தலைநகரம் சென்னை."}]}
```

- Loss is computed **only on assistant turns**, including their tool calls and the closing `<|end|>`.
- If the first message is not a `system` message, the default system prompt is added.
- **Tool use**: add `"tools": [...]` (OpenAI function schemas) to the record and give the assistant turn
  `tool_calls`, followed by a `tool` message with the result and a final assistant answer
  ([examples/tool_example.jsonl](../examples/tool_example.jsonl)). `arguments` may be an object or a JSON
  string. Only the call and the final answer are trained on, not the tool's output.
- **JSON output**: show assistant turns that are JSON; at inference `json_mode` then guarantees syntax.
- Examples longer than `--seq-len` are **skipped, not truncated**, and the command reports how many.
  Truncation would cut off closing tags, teaching the model to leave turns unterminated.
  `--truncate` opts into cutting plain-text examples; examples with media are never cut.
- For SFT use a learning rate 10 to 30 times lower than pretraining (1e-5 to 5e-5 for full fine-tuning) and
  a few epochs at most; more tends to overfit. `--val-fraction` (default 0.05) holds out examples.

**Images and audio.** Build the model with `tamil-ai init --multimodal`, then put media in the messages:

```json
{"messages": [{"role": "user", "content": [{"type": "image", "image": "photos/cat.png"},
                                           {"type": "text", "text": "இது என்ன விலங்கு?"}]},
              {"role": "assistant", "content": "இது ஒரு பூனை."}]}
```

`audio` works the same way with a PCM WAV path. References can be paths (relative paths are resolved next to
the `.jsonl` file) or `data:` URIs; `http(s)` URLs are refused. Paths are checked while the file is being
tokenised, so a typo fails immediately and names the record, not hours into the run. Media is decoded
per batch, so memory use does not grow with the dataset. Image decoding needs Pillow.

The encoders start from random weights and learn from the data in the same run, so you need a lot of
image–text and audio–text pairs for them to be useful. A test shows the plumbing works: a tiny model learns
to name a colour from pixels and a pitch from a tone in about 100 steps. Use full fine-tuning for this (see
LoRA below). The bundled recipes do not include a pretrained vision or audio encoder.

## 6. Preference tuning (DPO)

```bash
tamil-ai train --mode dpo --model run/sft/model --data prefs.jsonl --out run/dpo \
    --steps 500 --lr 5e-6 --beta 0.1 --lora-r 16
```

Records ([examples/dpo_example.jsonl](../examples/dpo_example.jsonl)):
`{"prompt": "…" | [messages], "chosen": "…", "rejected": "…"}`. The reference model is a frozen copy of the
starting model, or, with `--lora-r`, the same network with adapters switched off, which needs no second
copy in memory. The loss starts at `ln 2 ≈ 0.693`; if it does not decrease, lower the learning rate or
check that chosen and rejected actually differ.

## 7. LoRA

`--lora-r 8` (any mode) freezes the base weights and trains low-rank adapters, which needs far less memory
and works well for SFT and DPO on a good base. When training finishes the adapters are **merged into the
weights** and `model/` is a normal deployable directory (the adapter alone is also saved under `adapter/`).
LoRA does not train the vision and audio encoders; train those with full fine-tuning.

## 8. Serve and check

```bash
tamil-ai serve --model run/sft/model
tamil-ai chat  --model run/sft/model --tools
```

Evaluate before you trust it: perplexity on held-out Tamil and English; spot checks on translation,
arithmetic and factual questions in both languages; tool-call and JSON validity rates on prompts you did
not train on. This repository includes no benchmark datasets.

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| Loss starts near `ln(vocab)` (about 10.4 for 32k) and never moves | Learning rate too low, or `--steps` too small to leave warmup. |
| Loss goes `nan` or spikes | Learning rate too high. The trainer skips a step whose gradients are not finite and logs it, and stops with a "training diverged" error after 5 in a row. Lower `--lr`, or use `--dtype bf16`, which has fp32's range. |
| Out of memory | Lower `--batch-size` and raise `--grad-accum`; set `"gradient_checkpointing": true` in `config.json`; shorten `--seq-len`; use LoRA for fine-tuning. |
| Validation loss rises while training loss falls | Overfitting: too little data for the model size or too many epochs. Add data, shrink the model, or stop earlier (`best/` holds the best checkpoint). |
| SFT reports many skipped examples | They are longer than `--seq-len`. Raise it (up to the model's context) or shorten the examples. |
| `error: record N: …` | The message names the bad SFT record; the text says what is wrong (missing media file, URL, model without encoders). |
