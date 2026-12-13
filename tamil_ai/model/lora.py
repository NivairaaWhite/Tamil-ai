"""LoRA: low-rank adapters for parameter-efficient fine-tuning."""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterable

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.enabled = True

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
            out = out + (self.drop(x) @ a.t() @ b.t()) * self.scale
        return out


def apply_lora(model: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
               targets: Iterable[str] = DEFAULT_TARGETS) -> int:
    """Freeze ``model`` and wrap every ``nn.Linear`` whose attribute name is in
    ``targets``.  Returns the number of trainable (adapter) parameters."""
    targets = set(targets)
    for p in model.parameters():
        p.requires_grad = False
    jobs = []
    for parent in model.modules():
        for name, child in parent.named_children():
            if name in targets and type(child) is nn.Linear:
                jobs.append((parent, name, child))
    if not jobs:
        raise ValueError(f"no linear layers matched {sorted(targets)}")
    for parent, name, child in jobs:
        setattr(parent, name, LoRALinear(child, r, alpha, dropout))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def has_lora(model: nn.Module) -> bool:
    return any(isinstance(m, LoRALinear) for m in model.modules())


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold adapters into the base weights and remove the wrappers."""
    jobs = [(p, n, c) for p in model.modules() for n, c in p.named_children() if isinstance(c, LoRALinear)]
    for parent, name, lin in jobs:
        delta = (lin.lora_B.float() @ lin.lora_A.float()) * lin.scale
        lin.base.weight.add_(delta.to(lin.base.weight.dtype))
        for p in lin.base.parameters():
            p.requires_grad = True
        setattr(parent, name, lin.base)
    for p in model.parameters():
        p.requires_grad = True
    return len(jobs)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in unexpected]
    if bad:
        raise ValueError(f"adapter has keys the model does not: {bad[:3]}")
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing:
        raise ValueError(f"adapter is missing keys: {lora_missing[:3]}")


@contextmanager
def disable_lora(model: nn.Module):
    """Temporarily run the frozen base model (used as the DPO reference policy)."""
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in layers]
    for m in layers:
        m.enabled = False
    try:
        yield
    finally:
        for m, e in zip(layers, prev):
            m.enabled = e
