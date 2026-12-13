"""Sampling parameters, logit filtering and stop-string handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class SamplingParams:
    max_new_tokens: int = 256
    min_new_tokens: int = 0
    temperature: float = 0.8          # <= 0 means greedy
    top_k: int = 50                   # 0 disables
    top_p: float = 0.95               # 1.0 disables
    min_p: float = 0.0                # 0 disables
    repetition_penalty: float = 1.0   # >1 discourages tokens already in prompt/output
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop: list[str] = field(default_factory=list)
    stop_token_ids: Optional[list[int]] = None   # default: <|end|>, <|eos|>
    seed: Optional[int] = None
    logit_bias: Optional[dict[int, float]] = None
    json_mode: bool = False           # constrain output to a syntactically valid JSON object

    def __post_init__(self):
        if self.max_new_tokens < 0 or self.min_new_tokens < 0:
            raise ValueError("token limits must be >= 0")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be in [0, 1]")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        self.stop = [s for s in (self.stop or []) if s]

    @property
    def uses_history(self) -> bool:
        return bool(self.repetition_penalty != 1.0 or self.presence_penalty or self.frequency_penalty)


def sample_next(logits: torch.Tensor, counts: Optional[torch.Tensor], p: SamplingParams,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """logits: (B, V) float; counts: (B, V) token occurrence counts (prompt + output)
    or None.  Returns a (B,) tensor of sampled ids.  ``-inf`` logits stay impossible."""
    logits = logits.float()
    if p.logit_bias:
        for t, b in p.logit_bias.items():
            logits[:, t] += b
    if counts is not None and p.uses_history:
        seen = counts > 0
        if p.repetition_penalty != 1.0:
            pen = torch.where(logits > 0, logits / p.repetition_penalty, logits * p.repetition_penalty)
            logits = torch.where(seen, pen, logits)
        if p.frequency_penalty:
            logits = logits - p.frequency_penalty * counts
        if p.presence_penalty:
            logits = logits - p.presence_penalty * seen.float()
    if p.temperature <= 0:
        return logits.argmax(dim=-1)

    logits = logits / p.temperature
    V = logits.shape[-1]
    if 0 < p.top_k < V:
        kth = logits.topk(p.top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if p.min_p > 0:
        probs = torch.where(probs < p.min_p * probs.max(dim=-1, keepdim=True).values,
                            torch.zeros_like(probs), probs)
    if p.top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        cum = sp.cumsum(dim=-1)
        drop = (cum - sp) > p.top_p * sp.sum(-1, keepdim=True)
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


class StopChecker:
    """Cuts output at the first stop string while holding back any suffix that
    could still turn into one (so streamed text never contains a partial stop)."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.buf = ""

    def feed(self, text: str) -> tuple[str, bool]:
        if not self.stops:
            return text, False
        self.buf += text
        cut = min((i for i in (self.buf.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            out, self.buf = self.buf[:cut], ""
            return out, True
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        out, self.buf = self.buf[: len(self.buf) - hold], self.buf[len(self.buf) - hold:]
        return out, False

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out
