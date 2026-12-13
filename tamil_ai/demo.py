"""End-to-end demo: train a tiny Tamil AI on the bundled seed data in a few minutes.

This exercises every stage (tokenizer, data preparation, pretraining, supervised fine-tuning,
export, generation).  The result is a ~1M-parameter model that has memorised a few dozen
sentences: it proves the pipeline works, it is not a useful assistant.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

from . import constants as C
from .config import get_preset
from .data import (
    SFTData,
    load_jsonl,
    prepare_pretraining_data,
    seed_path,
    tokenize_chat_records,
)
from .model import Transformer, load_pretrained
from .tokenizer import train_tokenizer
from .training import PretrainSource, TrainConfig, Trainer


def seed_documents() -> list[str]:
    docs: list[str] = []
    for name in ("tamil_seed.txt", "english_seed.txt"):
        with open(seed_path(name), encoding="utf-8") as f:
            docs.extend(p.strip() for p in f.read().split("\n\n") if p.strip())
    return docs


def run_demo(out_dir: str, pretrain_steps: int = 400, sft_steps: int = 300, device: str = "cpu",
             log: Optional[Callable[[str], None]] = print, seed: int = 1337) -> str:
    """Returns the path of the final model directory (``<out_dir>/sft/model``)."""
    import torch

    log = log or (lambda *_: None)
    os.makedirs(out_dir, exist_ok=True)

    log("1/4 training the tokenizer on the seed corpus")
    docs = seed_documents()
    tok = train_tokenizer(docs, vocab_size=1200, min_frequency=2)
    tok.save(out_dir)
    log(f"    vocabulary: {tok.vocab_size} tokens")

    log("2/4 preparing pretraining data")
    data_dir = os.path.join(out_dir, "data")
    corpus = os.path.join(out_dir, "corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        f.write("\n\n".join(docs))
    prepare_pretraining_data([corpus], tok, data_dir, val_fraction=0.0, min_val_tokens=256,
                             split_paragraphs=True, log=log)

    log(f"3/4 pretraining ({pretrain_steps} steps)")
    torch.manual_seed(seed)
    cfg = get_preset("tiny", tok.vocab_size, max_seq_len=640)
    model = Transformer(cfg)
    pre_dir = os.path.join(out_dir, "pretrain")
    Trainer(model, TrainConfig(out_dir=pre_dir, max_steps=pretrain_steps, batch_size=16, lr=3e-3, warmup_steps=20,
                               eval_interval=100, eval_iters=4, save_interval=0, log_interval=100, device=device,
                               resume=False, seed=seed),
            PretrainSource(data_dir, seq_len=128, seed=seed), tokenizer=tok, log=log).train()

    log(f"4/4 fine-tuning on chat examples ({sft_steps} steps)")
    records = load_jsonl(seed_path("sft_seed.jsonl"))
    examples, dropped = tokenize_chat_records(records, tok, max_len=cfg.max_seq_len)
    if dropped:
        log(f"    note: {dropped} example(s) longer than the context window were skipped")
    sft_model = load_pretrained(os.path.join(pre_dir, "model"), device="cpu").train()
    sft_dir = os.path.join(out_dir, "sft")
    Trainer(sft_model, TrainConfig(out_dir=sft_dir, max_steps=sft_steps, batch_size=4, lr=2e-3, warmup_steps=10,
                                   eval_interval=0, save_interval=0, log_interval=100, device=device,
                                   resume=False, seed=seed),
            SFTData(examples, val_fraction=0.0), tokenizer=tok, log=log).train()
    final = os.path.join(sft_dir, "model")
    log(f"done: {final}")
    return final
