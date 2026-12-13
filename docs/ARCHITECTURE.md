# Architecture

How the pieces fit, and why they are built the way they are. File names are relative to `tamil_ai/`.

```
                    text / chat / tool calls                    image (PNG, JPEG, array)   audio (WAV)
                               │                                        │                      │
                     ┌─────────▼─────────┐                    ┌─────────▼──────────┐ ┌────────▼────────┐
                     │ tokenizer/        │                    │ ViT + patch merge  │ │ log-mel + conv  │
                     │ NFC → pretokenise │                    │ → N image tokens   │ │ → N audio tokens│
                     │ → BPE → chat tmpl │                    └─────────┬──────────┘ └────────┬────────┘
                     └─────────┬─────────┘                              │  replace <|image_pad|> / <|audio_pad|>
                               │ token ids                              │  placeholder embeddings
                     ┌─────────▼────────────────────────────────────────▼──────────────────────┐
                     │ model/transformer.py   embeddings → N × (RMSNorm, GQA+RoPE, RMSNorm,    │
                     │                        SwiGLU or MoE) → RMSNorm → tied output head      │
                     └─────────┬───────────────────────────────────────────────────────────────┘
                               │ logits (KV cache while decoding)
                     ┌─────────▼─────────┐        ┌───────────────┐       ┌──────────────────────┐
                     │ generation/       │◄───────│ agent/        │◄──────│ serve/ (FastAPI + UI)│
                     │ sampling, stops,  │        │ tools, RAG,   │       │ OpenAI-compatible    │
                     │ JSON constraint   │        │ ReAct loop    │       │ /v1/* endpoints      │
                     └───────────────────┘        └───────────────┘       └──────────────────────┘
```

## 1. Tokenizer (`tokenizer/`)

**Id layout.** The layout is fixed, so a vocabulary can never lose its Tamil coverage by accident:

| ids | what |
|---|---|
| 0–31 | 32 special tokens (24 named, 8 reserved) |
| 32–287 | the 256 byte values, so every string is representable and nothing maps to an unknown token |
| 288–415 | the 128 code points of the Unicode Tamil block (U+0B80–U+0BFF), one token each |
| 416… | learned BPE merges |

Specials: `<|pad|> <|bos|> <|eos|> <|unk|>`, roles `<|system|> <|user|> <|assistant|> <|tool|>`, `<|end|>`,
tool tags `<|tool_call|> <|/tool_call|> <|tool_result|> <|/tool_result|>`, reasoning `<|think|> <|/think|>`,
media `<|image|> <|/image|> <|image_pad|> <|audio|> <|/audio|> <|audio_pad|>` and fill-in-the-middle
`<|fim_prefix|> <|fim_middle|> <|fim_suffix|>`.

**Why Tamil gets its own block.** Tamil is an abugida: consonants carry vowel signs and the pulli (virama) as
separate code points, and each code point is three UTF-8 bytes. A byte-level tokenizer trained mostly on
English spends 6 to 9 bytes on a single syllable and wastes context and compute. Giving each Tamil code point
a base token, and letting BPE merge from there, makes Tamil text cost about what English costs.

**Pre-tokenisation** (`pretokenize.py`) splits by script before BPE, so merges never cross a
Tamil/Latin/digit/punctuation boundary and a Tamil syllable cluster (consonant + vowel sign + pulli) stays
together. Text is **NFC-normalised** first. Tamil has visually identical alternative spellings (for example the
two-part vowel signs ொ/கொ written as one code point or as two); NFC makes them one. The consequence is that
decoding returns normalised text: input that was already NFC round-trips exactly, decomposed input comes back
composed.

**Trainer** (`trainer.py`) is a heap-based BPE learner over pre-token counts. `tokenizer.fertility(text)`
reports tokens per word, which is the number to watch when comparing vocabularies.

**Chat template** (`chat.py`). One format for chat, tools and training:

```
<|bos|><|system|>
Be brief.

You can call tools. Available tools, one JSON schema per line:
{"name": "calculator", "description": "...", "parameters": {...}}
To call a tool, reply with <|tool_call|>{"name": ..., "arguments": {...}}<|/tool_call|> and nothing else. ...<|end|>
<|user|>
123 * 45?<|end|>
<|assistant|>
<|tool_call|>{"name": "calculator", "arguments": {"expression": "123*45"}}<|/tool_call|><|end|>
<|tool|>
5535<|end|>
<|assistant|>
5535<|end|>
```

Two properties matter beyond the format:

- **Trainable-token masks.** `encode_chat` can return which tokens belong to assistant turns, so SFT trains
  only on what the model should produce (including its tool calls and `<|end|>`), never on the prompt.
- **No special-token injection.** Text a user types that looks like `<|system|>` is encoded as ordinary
  characters, never as the control token, so a user cannot forge a role boundary.

## 2. Model (`model/`)

A decoder-only transformer. Every option lives in `ModelConfig` (`config.py`) and is saved in `config.json`.

| Feature | Option | Notes |
|---|---|---|
| RMSNorm, pre-norm | `norm_eps` | Cheaper than LayerNorm, stable in bf16. |
| Rotary position embeddings | `rope_theta`, `rope_scaling` | `{"type": "linear" \| "ntk", "factor": f}` stretches a trained context. |
| Grouped-query attention | `n_heads`, `n_kv_heads` | Fewer KV heads shrink the KV cache by `n_heads / n_kv_heads`. |
| QK-norm | `qk_norm` | Normalises queries and keys per head; prevents attention-logit blow-up in long runs. |
| Sliding-window attention | `sliding_window` | 0 means full causal attention. |
| SwiGLU feed-forward | `hidden_mult`, `multiple_of` | Hidden size is `8/3 · dim`, rounded up to a multiple of 64. |
| Mixture of experts | `moe_every`, `n_experts`, `moe_top_k`, `moe_shared_expert`, `moe_aux_loss_coef` | Every `moe_every`-th layer routes each token to its top-k experts, plus an always-on shared expert. A Switch-style auxiliary loss keeps routing balanced. |
| Tied embeddings | `tie_embeddings` | Input and output share one matrix. |
| Gradient checkpointing | `gradient_checkpointing` | Trades compute for activation memory. |

The CLI exposes size, `--moe`, `--multimodal` and `--max-seq-len`. The other options are set by editing
`config.json` in the directory `tamil-ai init` creates, before you train.

**KV cache** (`cache.py`). Decoding feeds one token at a time against cached keys and values. A test asserts
that cached and uncached forward passes produce the same logits across configurations (GQA, sliding window,
MoE, and so on).

**Multimodal input** (`encoders.py`, `multimodal.py`). A prompt carries `<|image|>` followed by `N` copies of
`<|image_pad|>` and `<|/image|>`. The image encoder (a ViT with `merge × merge` patch merging) produces
exactly `N` vectors, which replace the placeholder embeddings. Audio works the same way with
`<|audio_pad|>`; `AudioConfig.num_tokens(samples)` gives the exact count, and a test checks that the encoder
produces that many for clips from a single sample up to several seconds. If the count were off by one, every later token
would silently misalign, which is why it is tested rather than trusted.
The model never fetches URLs: an `http(s)` image reference is rejected, and you pass bytes, a path or a
base64 data URI.

**LoRA** (`lora.py`) wraps linear layers with low-rank adapters. `apply_lora`, `merge_lora` and
`disable_lora` make it possible to train adapters, fold them into the weights for deployment, and use the
adapter-free model as the DPO reference without keeping a second copy.

**Format on disk** (`io.py`): `config.json` + `model.safetensors` + `tokenizer.json` in one directory.
`TamilAI.load(dir)` is all you need. safetensors cannot execute code on load, unlike pickle checkpoints.

## 3. Generation (`generation/`)

Per step the logits pass through: a mask of ids the model must never emit (padding, BOS/UNK, the role
markers, tool-result tags, image/audio markers and placeholders, and the reserved ids; `<|end|>`, `<|eos|>`,
tool-call, think and FIM tokens stay allowed) and, in JSON mode, the grammar mask → logit bias →
repetition / presence / frequency penalties → argmax if `temperature <= 0`, otherwise temperature → top-k →
softmax → min-p → top-p → sample. `seed` gives a private random generator, so seeded sampling is
reproducible without touching global state.

- **Stop strings.** `StopChecker` holds back any text that might be the start of a stop string, so a stop
  sequence is never partly streamed to the user and then retracted.
- **Long conversations.** `TamilAI` fits a chat into the context window by dropping its **oldest whole turns**
  (a user message and the replies that follow it), never the system prompt, the tool definitions or the
  newest message, and sets `Completion.prompt_truncated` (the server reports it as `usage.prompt_truncated`).
  Cutting the token stream instead would delete the start of the chat template and leave a half turn at the
  front. If the newest turn alone is too long, the generator cuts the prompt from the left as a last resort.
  Media goes with its turn: a dropped turn's images and audio are dropped too.
- **Batched generation** left-pads prompts and masks the padding.
- **JSON mode** (`constrained.py`). A character-level pushdown automaton tracks where the output is inside a
  JSON document (object, array, string, escape, number, literal) and is lifted to a per-step token mask:
  a token is allowed only if every one of its characters is a legal continuation. The output is therefore
  syntactically valid JSON by construction, whatever the model wants to say. Once the document closes, only
  the end tokens are allowed, and between tokens whitespace is capped at 24 consecutive characters
  (`MAX_WS_RUN`), so a model stuck in a newline loop cannot burn its whole budget on blank space. It
  guarantees *syntax*, not that the content is meaningful or matches any schema, and generation that hits
  `max_new_tokens` midway returns an unfinished document with `finish_reason == "length"`.
- `loglikelihood` scores continuations (for evaluation) and `embed` returns mean-pooled, L2-normalised final
  hidden states.

## 4. Training (`data/`, `training/`)

**Pretraining data.** Text is tokenised once into `train.bin` / `val.bin` (uint16 or uint32 depending on
vocabulary size) plus `meta.json`, and read through `numpy.memmap`, so the corpus size is limited by disk,
not memory. The train/validation split is a stable hash of the document, so re-running `prepare` never moves
a document across the split. Small corpora fall back to moving the tail into validation (capped at 20%) and
warn if validation is still too small to trust.

**Losses.** Cross-entropy with ignore-index for masked positions; MoE adds its auxiliary balancing loss.

**SFT** trains on assistant tokens only. Records may contain images and audio: `MultimodalProcessor.plan`
sizes each prompt and validates every file reference when the dataset is tokenised, and `SFTData` decodes
the media per batch (memory stays flat), in the row order the model scatters features into placeholders. Examples longer than the context are **dropped, not truncated**,
because cutting a tool-call example in half teaches the model to emit calls with no closing tag
(`--truncate` opts back in). The CLI reports how many were skipped.

**DPO** (`dpo.py`) optimises the preference margin against a reference model: either a frozen copy, or, with
LoRA, the same network with adapters disabled. The loss starts at exactly `ln 2` when policy and reference
agree, which a test pins.

**Trainer** (`trainer.py`): gradient accumulation, bf16/fp16 autocast with fp32 master weights, DDP under
`torchrun` (gloo on CPU, nccl on GPU), cosine / linear / WSD / constant schedules with warmup, gradient
clipping, a guard that skips a step whose gradients are non-finite instead of poisoning the weights, periodic
validation, atomic checkpoints (model or LoRA weights, optimizer, grad scaler, step, best validation loss),
and export of the best-validation model as a deployable directory.

**Resume is exact** because nothing else needs saving: the learning rate is a function of the step, and a
pretraining batch is a pure function of `(seed, split, step, micro-batch, rank)`, so a resumed run neither
repeats nor skips data and different ranks never draw the same window. `test_resume_is_exact` trains 8 steps
straight, trains 4, resumes into a differently initialised model, trains 4 more, and requires the weights to
match to 1e-6.

**What is not here.** Parallelism is plain DDP: every GPU holds the whole model, gradients and optimizer state
(about 16 bytes per parameter before activations). That fits `large` (1.2B, about 19 GB) on a big GPU;
`xl` (5.8B, about 93 GB) needs sharding (FSDP or DeepSpeed ZeRO), which this code does not implement.
There is no quantisation, no custom attention kernel (it uses PyTorch's fused
`scaled_dot_product_attention`) and no speculative decoding.

## 5. Agent (`agent/`)

`Agent.run` loops: render the conversation with the tool schemas, generate, parse `<|tool_call|>` blocks,
validate arguments against each tool's JSON schema, execute, append the result as a `tool` message, and
repeat until the model answers without a call or `max_steps` is reached. A malformed call is fed back to the
model as an error and retried instead of aborting. Each step is recorded as a trace (name, arguments, output,
ok) so you can show or audit what happened.

| Tool | Default | Notes |
|---|---|---|
| `calculator` | on | Parses with `ast` and evaluates only numbers, arithmetic operators and a whitelist of math functions. No `eval`. |
| `get_datetime` | on | Time zone aware. |
| `remember`, `recall` | on | Notes searched with the same retrieval as documents. With `memory_path` they are appended to a JSONL file and reloaded at start-up; without it they live only as long as the process. |
| `python` | **off** | Subprocess with isolated interpreter flags and resource limits. **Not a security boundary.** |
| `web_search`, `web_fetch` | **off** | Refuse non-public addresses (including after redirects); pages are reduced to text. Search uses a SearXNG instance when `TAMIL_AI_SEARXNG_URL` is set, otherwise DuckDuckGo's HTML endpoint, which is a scraper that can break or be rate-limited. A best-effort SSRF guard, not a firewall. |

**Retrieval** (`retrieval.py`): passages are scored with BM25. Tamil is agglutinative (one root takes many
suffixes), so every Tamil word of five or more code points is indexed twice: as itself and as a
**5-code-point stem**. That lets a query for *தமிழ்நாட்டில்* find a passage that only contains
*தமிழ்நாட்டின்*, without a morphological analyser. The stem is deliberately crude; it also conflates
unrelated words that share their first five code points. An optional dense embedder (the model's own `embed`) is fused with BM25 by reciprocal-rank
fusion.

## 6. Server (`serve/`)

FastAPI app built by `create_app(ai, ...)`; see [DEPLOYMENT.md](DEPLOYMENT.md) for endpoints and flags.

**One model, one request at a time (by default).** Generation holds a `BoundedSemaphore` (the "gate", size
`--max-concurrent`). A request that cannot get the gate within `queue_timeout` seconds receives
`503 Retry-After: 5` instead of waiting forever.

**Streaming and disconnects.** A streaming request runs generation on a worker thread that owns the gate and
hands events to the HTTP side through a bounded queue. Three things make a vanished client harmless:

1. the worker checks a `cancel` event after every token;
2. the queue is bounded and `put` times out (`stall_timeout`), so a reader that stops reading is detected;
3. the response class (`_CleanupStreamingResponse`) sets `cancel` in a `finally` around the whole response.

Item 3 is there because of a bug found by testing against a real server: when a client disconnects, uvicorn
silently discards writes and Starlette cancels the sending task, but the body generator is left suspended at
its `yield`, and its own `finally` runs only whenever the garbage collector gets to it. Cleanup placed in the
generator therefore ran seconds late (a regression test now measures it: the next request is served
immediately after a disconnect, not after a timeout).

**UI** (`serve/static/`): plain HTML, CSS and two scripts, no build step and no third-party requests. A strict
Content-Security-Policy (`script-src 'self'`, no inline script or style) is sent with it, and the scripts never
build markup from strings: model output is inserted with `textContent` and DOM nodes only. The decorative
kolam on the start screen is generated in code (a sikku-style tile model drawn as SVG strokes).
