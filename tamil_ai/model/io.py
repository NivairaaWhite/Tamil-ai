"""Model directory format: ``config.json`` + ``model.safetensors`` + ``tokenizer.json``.

Weights are stored as safetensors (no pickle, safe to load from untrusted sources).
"""

from __future__ import annotations

import os
from typing import Optional

import torch
from safetensors.torch import load_file, save_file

from ..config import ModelConfig
from .lora import has_lora
from .transformer import Transformer

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"


def save_pretrained(model: Transformer, directory: str, tokenizer=None) -> str:
    if has_lora(model):
        raise ValueError("model has LoRA adapters: call merge_lora(model) first, or save the adapter separately")
    os.makedirs(directory, exist_ok=True)
    model.cfg.save(os.path.join(directory, CONFIG_FILE))
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if model.cfg.tie_embeddings:
        state.pop("lm_head.weight", None)
    tmp = os.path.join(directory, WEIGHTS_FILE + ".tmp")
    save_file(state, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(directory, WEIGHTS_FILE))
    if tokenizer is not None:
        tokenizer.save(directory)
    return directory


def load_pretrained(directory: str, device: str | torch.device = "cpu",
                    dtype: Optional[torch.dtype] = None) -> Transformer:
    cfg_path = os.path.join(directory, CONFIG_FILE)
    w_path = os.path.join(directory, WEIGHTS_FILE)
    if not (os.path.isfile(cfg_path) and os.path.isfile(w_path)):
        raise FileNotFoundError(f"{directory!r} is not a Tamil AI model directory "
                                f"(expected {CONFIG_FILE} and {WEIGHTS_FILE})")
    cfg = ModelConfig.load(cfg_path)
    model = Transformer(cfg, init_weights=False)
    missing, unexpected = model.load_state_dict(load_file(w_path), strict=False)
    allowed_missing = {"lm_head.weight"} if cfg.tie_embeddings else set()
    if unexpected or set(missing) - allowed_missing:
        raise ValueError(f"checkpoint does not match its config: missing={sorted(set(missing) - allowed_missing)[:5]} "
                         f"unexpected={sorted(unexpected)[:5]}")
    if dtype is not None:
        model = model.to(dtype)
    return model.to(device).eval()
