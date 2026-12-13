# Tamil AI

A general-purpose, Tamil-first language model **architecture and full stack**: tokenizer, multimodal
transformer, training (pretrain / SFT / DPO / LoRA, multi-GPU), generation, tool-using agent, an
OpenAI-compatible server and a web chat UI. It is written from scratch in PyTorch, with no wrapper around
any hosted model and no pretrained weights downloaded behind your back.

> **Read this first.** This repository gives you the machinery and the recipe, not a trained model.
> A model's knowledge and skill come from its training data and compute, and neither can ship inside a
> zip file. The bundled demo model (0.9M parameters, trained for a minute on about 1.5K tokens of seed
> text) *memorises* a few lines and answers everything else with noise. It exists to prove the pipeline
> works end to end. To get a useful model, follow [docs/TRAINING.md](docs/TRAINING.md).

## Quick start

```bash
pip install -e ".[all]"            # torch, numpy, safetensors + FastAPI, uvicorn, Pillow
tamil-ai demo --out demo-run       # ~1 minute on a laptop CPU: tokenizer -> pretrain -> SFT
tamil-ai serve --model demo-run/sft/model     # then open http://127.0.0.1:8000
tamil-ai chat  --model demo-run/sft/model     # or chat in the terminal
```

Python 3.10+ and PyTorch 2.2+ are required. `pip install -e .` alone gives you the model, training and CLI;
the `serve` extra adds the HTTP server, `vision` adds Pillow for decoding PNG/JPEG input.

### Train your own

```bash
tamil-ai tokenizer --input corpus/ --out run/tok --vocab-size 32000
tamil-ai init      --tokenizer run/tok --size small --out run/init
tamil-ai prepare   --tokenizer run/tok --input corpus/ --out run/data
tamil-ai train     --mode pretrain --model run/init --data run/data --out run/pretrain --steps 20000
tamil-ai train     --mode sft --model run/pretrain/model --data chats.jsonl --out run/sft
tamil-ai serve     --model run/sft/model
```

Multi-GPU is the same command under `torchrun --nproc_per_node=N -m tamil_ai train ...`.
Ready-to-edit scripts are in [configs/](configs/), file formats in [examples/](examples/).

## What is in the box

| Capability | How it works | Code |
|---|---|---|
| Tamil-first tokenizer | Byte-level BPE with a fixed id layout: 32 specials, 256 bytes, the 128 Tamil code points as single tokens, then merges. Script-aware pre-tokenisation keeps Tamil out of the byte fallback. Text is NFC-normalised, so it round-trips exactly up to normalisation (decomposed input comes back composed); there is no unknown token, because anything unseen falls back to raw bytes. | `tamil_ai/tokenizer` |
| Decoder transformer | RMSNorm, RoPE (linear/NTK scaling), grouped-query attention, SwiGLU, QK-norm, optional sliding window, optional mixture-of-experts, tied embeddings, KV cache, gradient checkpointing. | `tamil_ai/model` |
| Vision and audio input | A ViT encoder and a log-mel audio encoder whose outputs replace `<\|image_pad\|>` / `<\|audio_pad\|>` placeholders in the token stream. Trainable from JSONL chat records that reference image and WAV files; a test teaches a tiny model to name a colour from pixels and a pitch from a tone. | `model/encoders.py`, `multimodal.py`, `data/sft.py` |
| Chat and tools | One chat template with trainable-token masks, tool-call tags, protection against special-token injection from user text. | `tokenizer/chat.py` |
| Generation | temperature, top-k, top-p, min-p, repetition/presence/frequency penalties, logit bias, stop strings, seeds, streaming, batching, **JSON mode** (constrained decoding that guarantees syntactically valid JSON), log-likelihood scoring, embeddings. | `tamil_ai/generation` |
| Training | Memory-mapped shards, SFT with assistant-only loss, DPO, LoRA, AMP, gradient accumulation, DDP, exact resume, non-finite-gradient guard, best-checkpoint export. | `tamil_ai/training`, `tamil_ai/data` |
| Agent | ReAct-style loop with a validated tool registry: calculator (AST based), date and time, memory, optional Python and web tools, BM25 retrieval (Tamil-aware stemming) with optional dense fusion. | `tamil_ai/agent` |
| Server and UI | OpenAI-compatible `/v1/chat/completions` (SSE streaming, tools, JSON mode, images, audio), `/v1/completions`, `/v1/embeddings`, plus `/v1/agent` and a document store. Web chat UI in Tamil or English, works offline. | `tamil_ai/serve` |

"All the abilities of a general-purpose model" is a statement about the *interfaces* above. Whether the
model behind them is any good at translation, coding, reasoning or arithmetic depends entirely on what you
train it on and how long.

## Model sizes

Parameter counts are for a 32,000-token vocabulary, measured from the real modules.

| preset | dim | layers | heads / kv | context | dense | with image + audio | MoE total / active per token |
|---|---|---|---|---|---|---|---|
| tiny | 128 | 4 | 4 / 2 | 256 | 4.9M | 5.9M | 6.1M / 5.5M |
| small | 512 | 8 | 8 / 4 | 1024 | 40.0M | 45.0M | 74.6M / 57.3M |
| base | 768 | 12 | 12 / 4 | 2048 | 100.1M | 249.3M | 326.6M / 156.8M |
| large | 2048 | 24 | 16 / 8 | 4096 | 1.2B | 1.3B | 4.4B / 2.0B |
| xl | 4096 | 32 | 32 / 8 | 8192 | 5.8B | 6.0B | 23.0B / 10.1B |

`base`, `large` and `xl` use ViT-Base-sized encoders (about 150 to 200M parameters), so `base` with
encoders is dominated by them. Context can be raised with `--max-seq-len`.

## Use it from Python

```python
from tamil_ai import TamilAI

ai = TamilAI.load("run/sft/model")
print(ai.chat("தமிழ்நாட்டின் தலைநகரம் எது?", temperature=0.2))

for piece in ai.stream("Write a haiku about monsoon rain."):
    print(piece, end="", flush=True)

ai.chat("List three Tamil poets as JSON.", json_mode=True)      # always parseable JSON
vectors = ai.embed(["வணக்கம்", "hello"])                         # unit-length, shape (2, dim)

agent = ai.agent()                                              # calculator, date/time, memory
print(agent.run("What is 123 * 45?").answer)
```

## Use it over HTTP

```bash
tamil-ai serve --model run/sft/model --port 8000 --api-key "$TAMIL_AI_API_KEY"
```

Any OpenAI client works:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="...")
for chunk in client.chat.completions.create(model="tamil-ai", stream=True,
                                            messages=[{"role": "user", "content": "வணக்கம்"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

Endpoints, flags and the security model are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Project layout

```
tamil_ai/
  tokenizer/   BPE trainer, Tamil-aware pre-tokeniser, chat template
  model/       transformer, layers, KV cache, encoders, LoRA, safetensors I/O
  generation/  samplers, JSON-constrained decoding, batched generation
  data/        memmap shards, pretraining prep, SFT/DPO datasets, seed text
  training/    trainer (DDP, AMP, resume), DPO loss, data sources
  agent/       tools, retrieval, agent loop
  serve/       FastAPI app and static web UI
  api.py       TamilAI: the high-level Python API        cli.py   the `tamil-ai` command
docs/          ARCHITECTURE.md  TRAINING.md  DEPLOYMENT.md
configs/       runnable training recipes                  examples/   data formats and client scripts
scripts/       build_seed_sft.py regenerates the bundled seed chat data
tests/         292 tests
```

## Tests

```bash
pip install -e ".[dev]"
pytest                       # about 1.5 minutes on CPU, includes two-process DDP runs
```

The suite checks behaviour against known answers instead of only running code: a freshly initialised
model must start at loss `ln(vocab)`, DPO must start at `ln 2`, a cached forward pass must equal an
uncached one token for token, two DDP ranks must hold identical weights, and a client that disconnects
mid-stream must free the model for the next request.

## Limits you should know about

- **No pretrained weights.** See the note at the top.
- **The `python` agent tool is not a sandbox.** It runs code in an isolated subprocess with resource
  limits, which stops accidents, not attackers. Enable it (`--enable-python`) only inside a container or VM.
- **The web tools' SSRF guard is best effort.** It blocks non-public addresses and re-checks redirects;
  run the server where it has no access to internal services you care about.
- **The request-size limit checks `Content-Length`.** Put a reverse proxy in front of any public
  deployment. It also gives you TLS, which the server does not.
- **The rate limit is per client IP and in memory**, so it resets on restart and does not span processes.
- **The Tamil UI strings are machine-written** and should be reviewed by a native speaker before release.
- **Tamil fonts.** The UI uses system fonts so it works offline. On Linux install `fonts-noto-core`
  (Noto Sans Tamil); the fallback font on a bare system draws some vowel signs incorrectly.

## License

No license file is included. Add one before you publish or share the code.
