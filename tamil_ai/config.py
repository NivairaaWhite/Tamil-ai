"""Model configuration and size presets."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

from . import constants as C


@dataclass
class VisionConfig:
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    dim: int = 384
    n_layers: int = 6
    n_heads: int = 6
    mlp_ratio: float = 4.0
    merge: int = 2  # merge x merge neighbouring patches into one LM token

    def __post_init__(self):
        if self.image_size % (self.patch_size * self.merge):
            raise ValueError("image_size must be divisible by patch_size * merge")

    @property
    def num_tokens(self) -> int:
        side = self.image_size // self.patch_size // self.merge
        return side * side


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    n_mels: int = 80
    dim: int = 384
    n_layers: int = 4
    n_heads: int = 6
    max_seconds: float = 30.0
    stack: int = 2  # frames stacked after the stride-2 conv

    @property
    def max_samples(self) -> int:
        return int(self.max_seconds * self.sample_rate)

    def num_tokens(self, n_samples: int) -> int:
        """Exact number of LM tokens produced for a clip of ``n_samples``."""
        n = min(int(n_samples), self.max_samples)
        frames = max(1, n // self.hop_length)
        after_conv = (frames + 1) // 2  # conv k=3, pad=1, stride=2
        return max(1, -(-after_conv // self.stack))


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4            # grouped-query attention (== n_heads for MHA, 1 for MQA)
    hidden_mult: float = 8 / 3     # SwiGLU hidden size = hidden_mult * dim (rounded)
    multiple_of: int = 64
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None   # {"type": "linear"|"ntk", "factor": 4.0}
    norm_eps: float = 1e-5
    qk_norm: bool = True
    sliding_window: int = 0        # 0 = full causal attention
    dropout: float = 0.0
    tie_embeddings: bool = True
    gradient_checkpointing: bool = False
    # Mixture of experts: every ``moe_every``-th layer uses a routed MoE FFN (0 = dense model)
    moe_every: int = 0
    n_experts: int = 4
    moe_top_k: int = 2
    moe_shared_expert: bool = True
    moe_aux_loss_coef: float = 0.01
    # Optional modalities
    vision: Optional[VisionConfig] = None
    audio: Optional[AudioConfig] = None

    def __post_init__(self):
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.dim // self.n_heads) % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if self.moe_every and self.moe_top_k > self.n_experts:
            raise ValueError("moe_top_k cannot exceed n_experts")
        if self.rope_scaling and self.rope_scaling.get("type") not in ("linear", "ntk"):
            raise ValueError('rope_scaling["type"] must be "linear" or "ntk"')

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def hidden_dim(self) -> int:
        h = int(self.dim * self.hidden_mult)
        return self.multiple_of * math.ceil(h / self.multiple_of)

    def is_moe_layer(self, i: int) -> bool:
        return bool(self.moe_every) and (i + 1) % self.moe_every == 0

    # ---------------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        if d.get("vision"):
            d["vision"] = VisionConfig(**d["vision"])
        if d.get("audio"):
            d["audio"] = AudioConfig(**d["audio"])
        return cls(**d)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# name -> (dim, layers, heads, kv_heads, seq_len)
_PRESETS = {
    "tiny": (128, 4, 4, 2, 256),       # ~1M non-embedding params: tests, demos, laptops
    "small": (512, 8, 8, 4, 1024),     # ~25M
    "base": (768, 12, 12, 4, 2048),    # ~85M
    "large": (2048, 24, 16, 8, 4096),  # ~1.1B
    "xl": (4096, 32, 32, 8, 8192),     # ~5.7B
}


def preset_names() -> list[str]:
    return list(_PRESETS)


def get_preset(name: str, vocab_size: int, multimodal: bool = False, moe: bool = False,
               max_seq_len: Optional[int] = None) -> ModelConfig:
    """Build a config from a named size.  ``vocab_size`` is padded up to a
    multiple of 64 so matrix shapes stay hardware friendly."""
    if name not in _PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {preset_names()}")
    dim, layers, heads, kv, seq = _PRESETS[name]
    cfg = ModelConfig(
        vocab_size=int(math.ceil(vocab_size / 64) * 64),
        dim=dim, n_layers=layers, n_heads=heads, n_kv_heads=kv,
        max_seq_len=max_seq_len or seq,
    )
    if moe:
        cfg.moe_every = 2
        cfg.n_experts = 4 if name in ("tiny", "small") else 8
        cfg.moe_top_k = 2
    if multimodal:
        small = name in ("tiny", "small")
        vd = 128 if name == "tiny" else (256 if name == "small" else min(dim, 768))
        vh = 4 if name == "tiny" else 8
        cfg.vision = VisionConfig(
            image_size=64 if name == "tiny" else 224,
            patch_size=8 if name == "tiny" else 16,
            dim=vd, n_layers=2 if small else 12, n_heads=vh, merge=2,
        )
        cfg.audio = AudioConfig(
            n_mels=40 if name == "tiny" else 80, dim=vd, n_layers=2 if small else 8, n_heads=vh,
            max_seconds=10.0 if name == "tiny" else 30.0,
        )
    return cfg


def estimate_params(cfg: ModelConfig) -> dict:
    """Analytic parameter count of the text decoder (modality encoders excluded)."""
    d, hd = cfg.dim, cfg.head_dim
    attn = d * cfg.n_heads * hd + 2 * d * cfg.n_kv_heads * hd + cfg.n_heads * hd * d
    if cfg.qk_norm:
        attn += 2 * hd
    ffn_dense = 3 * d * cfg.hidden_dim
    total = cfg.vocab_size * d + d  # embeddings + final norm
    if not cfg.tie_embeddings:
        total += cfg.vocab_size * d
    active = total
    for i in range(cfg.n_layers):
        norms = 2 * d
        if cfg.is_moe_layer(i):
            experts = cfg.n_experts * ffn_dense + (ffn_dense if cfg.moe_shared_expert else 0) + d * cfg.n_experts
            act = cfg.moe_top_k * ffn_dense + (ffn_dense if cfg.moe_shared_expert else 0) + d * cfg.n_experts
        else:
            experts = act = ffn_dense
        total += attn + norms + experts
        active += attn + norms + act
    return {"total": total, "active_per_token": active,
            "non_embedding": total - cfg.vocab_size * d}


def humanize(n: float) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.1f}{unit}"
    return str(int(n))
