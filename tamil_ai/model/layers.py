"""Building blocks: RMSNorm, rotary embeddings, grouped-query attention,
SwiGLU and a routed mixture-of-experts feed-forward."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


# ----------------------------------------------------------------------------- RoPE
def rope_tables(head_dim: int, max_len: int, theta: float, scaling: Optional[dict] = None,
                device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``cos, sin`` of shape (max_len, head_dim // 2)."""
    factor = float(scaling["factor"]) if scaling else 1.0
    if scaling and scaling["type"] == "ntk":
        theta = theta * factor ** (head_dim / max(head_dim - 2, 1))
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    if scaling and scaling["type"] == "linear":
        pos = pos / factor
    freqs = torch.outer(pos, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (B, T, D/2)."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    cos = cos.unsqueeze(1).to(x.dtype)
    sin = sin.unsqueeze(1).to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


# ------------------------------------------------------------------------ attention
def build_attn_mask(T: int, S: int, start: int, key_padding: Optional[torch.Tensor],
                    window: int, device) -> Optional[torch.Tensor]:
    """Boolean mask (True = may attend) of shape (B|1, 1, T, S), or ``None`` when
    plain causal attention (``is_causal``) is exactly right."""
    if key_padding is None and window <= 0 and start == 0 and T == S:
        return None
    q_pos = torch.arange(start, start + T, device=device).unsqueeze(1)
    k_pos = torch.arange(S, device=device).unsqueeze(0)
    allow = k_pos <= q_pos
    if window > 0:
        allow = allow & (k_pos > q_pos - window)
    allow = allow.unsqueeze(0).unsqueeze(0)
    if key_padding is not None:
        allow = allow & key_padding[:, None, None, :S].bool()
    # padded query rows would be fully masked (NaN in softmax); let them attend anywhere
    allow = allow | ~allow.any(dim=-1, keepdim=True)
    return allow


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.window = cfg.sliding_window
        self.dropout = cfg.dropout
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.hd, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.hd, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.hd, cfg.dim, bias=False)
        self.q_norm = RMSNorm(self.hd, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.hd, cfg.norm_eps) if cfg.qk_norm else None

    def forward(self, x, cos, sin, mask, cache=None, layer: int = 0):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        drop = self.dropout if self.training else 0.0
        if mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop)
        return self.wo(out.transpose(1, 2).reshape(B, T, -1))


# ---------------------------------------------------------------------------- FFN
class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, dim, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoEFeedForward(nn.Module):
    """Top-k routed SwiGLU experts (+ optional always-on shared expert) with the
    Switch-Transformer load-balancing auxiliary loss."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.k = cfg.moe_top_k
        self.n_experts = cfg.n_experts
        self.gate = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(cfg.dim, cfg.hidden_dim) for _ in range(cfg.n_experts))
        self.shared = SwiGLU(cfg.dim, cfg.hidden_dim) if cfg.moe_shared_expert else None
        self.aux_loss: torch.Tensor = torch.zeros(())

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        probs = F.softmax(self.gate(flat).float(), dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            tok, slot = (topi == e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            y = expert(flat[tok])
            out.index_add_(0, tok, y * topv[tok, slot].unsqueeze(-1).to(y.dtype))
        if self.shared is not None:
            out = out + self.shared(flat)
        if self.training:
            frac = F.one_hot(topi, self.n_experts).float().sum(1).mean(0) / self.k
            self.aux_loss = self.n_experts * (frac * probs.mean(0)).sum()
        return out.view(B, T, D)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_id: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.is_moe = cfg.is_moe_layer(layer_id)
        self.ffn = MoEFeedForward(cfg) if self.is_moe else SwiGLU(cfg.dim, cfg.hidden_dim)
        self.layer_id = layer_id
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, mask, cache=None):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, mask, cache, self.layer_id))
        return x + self.drop(self.ffn(self.ffn_norm(x)))


# ------------------------------------------------------------------- encoder blocks
class EncoderBlock(nn.Module):
    """Pre-LN bidirectional transformer block used by the vision and audio encoders."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)

    def forward(self, x, key_padding: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        mask = None if key_padding is None else key_padding[:, None, None, :].bool()
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


def sinusoidal_positions(length: int, dim: int, device=None) -> torch.Tensor:
    pos = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : dim // 2]
    return pe
