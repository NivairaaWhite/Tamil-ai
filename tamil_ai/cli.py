"""Command line interface: ``tamil-ai <command>`` (or ``python -m tamil_ai <command>``)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Optional, Sequence


def _err(msg: str) -> "SystemExit":
    print(f"error: {msg}", file=sys.stderr)
    return SystemExit(2)


def _load_tokenizer(path: str):
    from .tokenizer import TamilTokenizer
    try:
        return TamilTokenizer.load(path)
    except FileNotFoundError:
        raise _err(f"no tokenizer.json in {path!r}") from None


# ----------------------------------------------------------------------------- commands
def cmd_tokenizer(a) -> int:
    from .data import iter_documents
    from .tokenizer import train_tokenizer
    docs = list(iter_documents(a.input, a.text_field, split_paragraphs=True))
    if not docs:
        raise _err("no documents found in --input")
    tok = train_tokenizer(docs, a.vocab_size, a.min_frequency, log=print)
    path = tok.save(a.out)
    sample = next((d for d in docs if len(d) > 40), docs[0])
    print(f"saved {path} (vocab {tok.vocab_size}); sample {tok.fertility(sample)}")
    return 0


def cmd_init(a) -> int:
    import torch
    from .config import estimate_params, get_preset, humanize
    from .model import Transformer, save_pretrained
    tok = _load_tokenizer(a.tokenizer)
    cfg = get_preset(a.size, tok.vocab_size, multimodal=a.multimodal, moe=a.moe, max_seq_len=a.max_seq_len)
    est = estimate_params(cfg)                  # text decoder only; image/audio encoders are extra
    torch.manual_seed(a.seed)
    model = Transformer(cfg)
    extra = " (including the image and audio encoders)" if a.multimodal else ""
    print(f"{a.size}: {humanize(model.num_parameters())} parameters{extra}, "
          f"{humanize(est['active_per_token'])} active per token in the decoder, context {cfg.max_seq_len}")
    save_pretrained(model, a.out, tok)
    print(f"saved randomly initialised model to {a.out}")
    return 0


def cmd_prepare(a) -> int:
    from .data import prepare_pretraining_data
    tok = _load_tokenizer(a.tokenizer)
    meta = prepare_pretraining_data(a.input, tok, a.out, val_fraction=a.val_fraction, min_val_tokens=a.min_val_tokens,
                                    text_field=a.text_field, split_paragraphs=a.split_paragraphs, log=print)
    print(json.dumps(meta))
    return 0


def cmd_train(a) -> int:
    from .data import PreferenceData, SFTData, load_jsonl, tokenize_chat_records
    from .model import apply_lora, load_pretrained
    from .training import PretrainSource, TrainConfig, Trainer, make_dpo_loss_fn, lm_loss_fn
    tok = _load_tokenizer(a.model)
    model = load_pretrained(a.model, device="cpu").train()
    max_len = min(a.seq_len, model.cfg.max_seq_len)
    ref = None
    if a.mode == "pretrain":
        source, loss_fn = PretrainSource(a.data, max_len, a.seed), lm_loss_fn
    elif a.mode == "sft":
        from .multimodal import MultimodalProcessor
        processor = MultimodalProcessor(model.cfg) if (model.cfg.vision or model.cfg.audio) else None
        examples, dropped = tokenize_chat_records(load_jsonl(a.data), tok, max_len, truncate=a.truncate,
                                                  processor=processor,
                                                  media_root=os.path.dirname(os.path.abspath(a.data)))
        with_media = sum(1 for e in examples if len(e) > 2)
        print(f"{len(examples)} examples ({with_media} with images or audio; {dropped} skipped: unusable or "
              f"longer than {max_len} tokens{'' if a.truncate else '; use --truncate to keep text examples cut off'})")
        source = SFTData(examples, val_fraction=a.val_fraction, seed=a.seed, processor=processor)
        loss_fn = lm_loss_fn
    else:
        source = PreferenceData(load_jsonl(a.data), tok, max_len)
        if not a.lora_r:
            ref = copy.deepcopy(model)
        loss_fn = make_dpo_loss_fn(a.beta, ref_model=ref)
    if a.lora_r:
        n = apply_lora(model, a.lora_r, a.lora_alpha)
        print(f"LoRA rank {a.lora_r}: {n:,} trainable parameters")
    cfg = TrainConfig(out_dir=a.out, max_steps=a.steps, batch_size=a.batch_size, grad_accum=a.grad_accum, lr=a.lr,
                      warmup_steps=a.warmup, schedule=a.schedule, weight_decay=a.weight_decay,
                      eval_interval=a.eval_interval, eval_iters=a.eval_iters, save_interval=a.save_interval,
                      log_interval=a.log_interval, dtype=a.dtype, compile=a.compile, seed=a.seed,
                      resume=not a.no_resume, device=a.device)
    summary = Trainer(model, cfg, source, loss_fn=loss_fn, tokenizer=tok).train()
    print(json.dumps(summary))
    return 0


def _load_ai(a):
    from .api import TamilAI
    kw = {"system_prompt": a.system} if getattr(a, "system", None) else {}
    return TamilAI.load(a.model, device=a.device, **kw)   # FileNotFoundError is reported by main()


def cmd_chat(a) -> int:
    from .agent import default_tools
    ai = _load_ai(a)
    agent = ai.agent(default_tools(enable_python=a.python, memory_path=a.memory)) if a.tools else None
    print(f"Tamil AI {ai.info()['parameters_h']} on {ai.info()['device']}. /reset clears the chat, /exit quits.")
    history: list[dict] = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line in ("/exit", "/quit"):
            return 0
        if line == "/reset":
            history.clear()
            print("(chat cleared)")
            continue
        if not line:
            continue
        history.append({"role": "user", "content": line})
        if agent is not None:
            res = agent.run(history, on_event=lambda e: print(f"  [{e['type']}] {e.get('name', '')}") if e["type"].startswith("tool") else None)
            print(f"ai> {res.answer}")
            history.append({"role": "assistant", "content": res.answer})
        else:
            print("ai> ", end="", flush=True)
            out = []
            for piece in ai.stream(history, temperature=a.temperature, max_new_tokens=a.max_new_tokens):
                print(piece, end="", flush=True)
                out.append(piece)
            print()
            history.append({"role": "assistant", "content": "".join(out)})


def cmd_generate(a) -> int:
    ai = _load_ai(a)
    text = ai.generate(a.prompt, temperature=a.temperature, max_new_tokens=a.max_new_tokens, seed=a.seed) \
        if not a.chat else ai.chat(a.prompt, temperature=a.temperature, max_new_tokens=a.max_new_tokens, seed=a.seed)
    print(text)
    return 0


def cmd_info(a) -> int:
    from .config import estimate_params, humanize
    ai = _load_ai(a)
    info = ai.info()
    est = estimate_params(ai.model.cfg)
    info["decoder_parameters_h"] = humanize(est["total"])
    print(json.dumps(info, indent=2))
    return 0


def cmd_eval(a) -> int:
    import math
    import numpy as np
    import torch
    from .data import open_split
    ai = _load_ai(a)
    ds = open_split(a.data, a.split)
    if ds is None:
        raise _err(f"no {a.split}.bin in {a.data}")
    rng = np.random.default_rng(0)
    seq = min(a.seq_len, ai.model.cfg.max_seq_len)
    dev = next(ai.model.parameters()).device
    total, n = 0.0, 0
    with torch.no_grad():
        for _ in range(a.iters):
            b = ds.sample(a.batch_size, seq, rng)
            out = ai.model(input_ids=b["input_ids"].to(dev), labels=b["labels"].to(dev))
            total += float(out.lm_loss)
            n += 1
    loss = total / max(n, 1)
    print(json.dumps({"split": a.split, "loss": round(loss, 4), "perplexity": round(math.exp(min(loss, 50)), 3),
                      "batches": n}))
    return 0


def cmd_serve(a) -> int:
    try:
        import uvicorn
        from .serve import create_app
    except ImportError as e:
        raise _err(f"the server needs extra packages: pip install 'tamil-ai[serve]' ({e})") from None
    from .agent import KnowledgeBase
    ai = _load_ai(a)
    key = a.api_key or os.environ.get("TAMIL_AI_API_KEY")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not key:
        print("warning: listening on a non-loopback address without --api-key; anyone who can reach this "
              "port can use the model", file=sys.stderr)
    kb = KnowledgeBase(embedder=lambda texts: ai.embed(texts).numpy()) if a.dense_retrieval else KnowledgeBase()
    for path in a.docs or []:
        n = kb.add_file(path)
        print(f"indexed {path}: {n} passages")
    app = create_app(ai, api_key=key, rate_limit_per_minute=a.rate_limit, cors_origins=a.cors or None,
                     knowledge_base=kb, enable_python=a.enable_python, enable_web=a.enable_web,
                     memory_path=a.memory, max_new_tokens_cap=a.max_new_tokens_cap,
                     max_concurrent=a.max_concurrent)
    print(f"Tamil AI listening on http://{a.host}:{a.port}  (API docs at /docs)")
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


def cmd_demo(a) -> int:
    from .demo import run_demo
    path = run_demo(a.out, a.pretrain_steps, a.sft_steps, device=a.device)
    from .api import TamilAI
    ai = TamilAI.load(path, device="cpu")
    for q in ("வணக்கம்!", "What is the capital of Tamil Nadu?"):
        print(f"\nyou> {q}\nai>  {ai.chat(q, temperature=0, max_new_tokens=60)}")
    print(f"\nTry it:  tamil-ai serve --model {path}")
    return 0


# ------------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tamil-ai", description="Tamil AI: build, train and run a Tamil-first language model.")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(fn=fn)
        return sp

    s = add("tokenizer", cmd_tokenizer, "learn a BPE tokenizer from text files")
    s.add_argument("--input", nargs="+", required=True, help=".txt/.md/.jsonl files or directories")
    s.add_argument("--out", required=True)
    s.add_argument("--vocab-size", type=int, default=32000)
    s.add_argument("--min-frequency", type=int, default=2)
    s.add_argument("--text-field", default="text")

    s = add("init", cmd_init, "create a randomly initialised model directory")
    s.add_argument("--tokenizer", required=True, help="directory containing tokenizer.json")
    s.add_argument("--size", default="small", choices=["tiny", "small", "base", "large", "xl"])
    s.add_argument("--out", required=True)
    s.add_argument("--multimodal", action="store_true", help="add image and audio encoders")
    s.add_argument("--moe", action="store_true", help="use mixture-of-experts feed-forward layers")
    s.add_argument("--max-seq-len", type=int)
    s.add_argument("--seed", type=int, default=0)

    s = add("prepare", cmd_prepare, "tokenise text into train.bin / val.bin shards")
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--input", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--val-fraction", type=float, default=0.01)
    s.add_argument("--min-val-tokens", type=int, default=4096)
    s.add_argument("--text-field", default="text")
    s.add_argument("--split-paragraphs", action="store_true", help="treat blank-line separated paragraphs as documents")

    s = add("train", cmd_train, "pretrain, fine-tune (sft) or preference-tune (dpo); works under torchrun")
    s.add_argument("--mode", required=True, choices=["pretrain", "sft", "dpo"])
    s.add_argument("--model", required=True, help="model directory to start from (see `init`)")
    s.add_argument("--data", required=True, help="pretrain: prepared data dir; sft/dpo: .jsonl file")
    s.add_argument("--out", required=True)
    s.add_argument("--steps", type=int, default=1000)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--grad-accum", type=int, default=1)
    s.add_argument("--seq-len", type=int, default=1024)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--warmup", type=int, default=100)
    s.add_argument("--schedule", default="cosine", choices=["cosine", "linear", "wsd", "constant"])
    s.add_argument("--weight-decay", type=float, default=0.1)
    s.add_argument("--lora-r", type=int, default=0, help="train LoRA adapters of this rank instead of all weights")
    s.add_argument("--lora-alpha", type=float, default=16.0)
    s.add_argument("--beta", type=float, default=0.1, help="DPO strength")
    s.add_argument("--truncate", action="store_true", help="sft: cut over-long examples instead of skipping them")
    s.add_argument("--val-fraction", type=float, default=0.05)
    s.add_argument("--eval-interval", type=int, default=200)
    s.add_argument("--eval-iters", type=int, default=20)
    s.add_argument("--save-interval", type=int, default=500)
    s.add_argument("--log-interval", type=int, default=10)
    s.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    s.add_argument("--device", default="auto")
    s.add_argument("--compile", action="store_true")
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--seed", type=int, default=1337)

    for name, fn, h in (("chat", cmd_chat, "chat in the terminal"), ("generate", cmd_generate, "generate text once"),
                        ("info", cmd_info, "print model details"), ("serve", cmd_serve, "run the HTTP server and web UI"),
                        ("eval", cmd_eval, "measure loss / perplexity on prepared data")):
        s = add(name, fn, h)
        s.add_argument("--model", required=True)
        s.add_argument("--device", default="auto")
        if name in ("chat", "generate"):
            s.add_argument("--temperature", type=float, default=0.7)
            s.add_argument("--max-new-tokens", type=int, default=200)
        if name == "chat":
            s.add_argument("--system")
            s.add_argument("--tools", action="store_true", help="let the model call tools")
            s.add_argument("--python", action="store_true", help="with --tools: allow the python tool")
            s.add_argument("--memory", help="JSONL file for the remember/recall tools")
        if name == "generate":
            s.add_argument("prompt")
            s.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
            s.add_argument("--seed", type=int)
        if name == "serve":
            s.add_argument("--host", default="127.0.0.1")
            s.add_argument("--port", type=int, default=8000)
            s.add_argument("--api-key", help="require this bearer token (or set TAMIL_AI_API_KEY)")
            s.add_argument("--rate-limit", type=int, default=0, help="requests per minute per client (0 = off)")
            s.add_argument("--cors", nargs="*", help="allowed browser origins")
            s.add_argument("--docs", nargs="*", help="text files to index for retrieval")
            s.add_argument("--dense-retrieval", action="store_true", help="fuse model embeddings with BM25")
            s.add_argument("--enable-python", action="store_true", help="allow the agent to run Python (use a container)")
            s.add_argument("--enable-web", action="store_true", help="allow the agent to search and fetch public web pages")
            s.add_argument("--memory", help="JSONL file for the remember/recall tools")
            s.add_argument("--max-new-tokens-cap", type=int, default=1024)
            s.add_argument("--max-concurrent", type=int, default=1)
            s.add_argument("--system")
        if name == "eval":
            s.add_argument("--data", required=True)
            s.add_argument("--split", default="val")
            s.add_argument("--iters", type=int, default=20)
            s.add_argument("--batch-size", type=int, default=8)
            s.add_argument("--seq-len", type=int, default=512)

    s = add("demo", cmd_demo, "train a tiny model end to end on the bundled seed data (pipeline check)")
    s.add_argument("--out", default="demo-run")
    s.add_argument("--pretrain-steps", type=int, default=400)
    s.add_argument("--sft-steps", type=int, default=300)
    s.add_argument("--device", default="cpu")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, ValueError, ImportError) as e:
        raise _err(str(e)) from None


if __name__ == "__main__":
    sys.exit(main())
