"""Tamil AI decoder-only transformer (RMSNorm, RoPE, GQA, SwiGLU, optional MoE,
KV cache, optional vision/audio inputs)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .. import constants as C
from ..config import ModelConfig
from .cache import KVCache
from .encoders import AudioEncoder, VisionEncoder
from .layers import Block, RMSNorm, build_attn_mask, rope_tables


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None       # lm loss + moe aux (what you backprop)
    lm_loss: Optional[torch.Tensor] = None    # language-modelling loss alone
    aux_loss: Optional[torch.Tensor] = None   # MoE load-balancing loss (training only)
    hidden: Optional[torch.Tensor] = None     # final normed hidden states


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig, init_weights: bool = True):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.vision = VisionEncoder(cfg.vision, cfg.dim) if cfg.vision else None
        self.audio = AudioEncoder(cfg.audio, cfg.dim) if cfg.audio else None
        self._rope: dict = {}
        if init_weights:
            self.apply(self._init)
            std = 0.02 / math.sqrt(2 * cfg.n_layers)
            for name, p in self.named_parameters():
                if name.endswith(("attn.wo.weight", "ffn.w2.weight")) or ".experts." in name and name.endswith("w2.weight"):
                    nn.init.normal_(p, 0.0, std)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    # ------------------------------------------------------------------- helpers
    def num_parameters(self, trainable_only: bool = False) -> int:
        seen, total = set(), 0
        for p in self.parameters():
            if id(p) in seen or (trainable_only and not p.requires_grad):
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def new_cache(self, batch: int, max_len: int) -> KVCache:
        p = self.tok_emb.weight
        return KVCache(self.cfg.n_layers, batch, self.cfg.n_kv_heads, self.cfg.head_dim, max_len,
                       dtype=p.dtype, device=p.device)

    def _rope_tables(self, device):
        key = str(device)
        if key not in self._rope:
            c = self.cfg
            self._rope[key] = rope_tables(c.head_dim, c.max_seq_len, c.rope_theta, c.rope_scaling, device)
        return self._rope[key]

    # ------------------------------------------------------------------- media
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if self.vision is None:
            raise ValueError("this model was built without a vision encoder")
        return self.vision(images.to(self.tok_emb.weight.dtype))

    def encode_audio(self, waveforms) -> list[torch.Tensor]:
        if self.audio is None:
            raise ValueError("this model was built without an audio encoder")
        return self.audio(list(waveforms))

    def _inject_media(self, x, input_ids, images, audios):
        for kind, pad_id, media in (("image", C.IMAGE_PAD_ID, images), ("audio", C.AUDIO_PAD_ID, audios)):
            slots = input_ids == pad_id
            n_slots = int(slots.sum())
            if media is None:
                if n_slots:
                    raise ValueError(f"input has {n_slots} <|{kind}_pad|> placeholders but no {kind}s were given")
                continue
            if kind == "image":
                feats = self.encode_images(images).reshape(-1, x.shape[-1])
            else:
                feats = torch.cat(self.encode_audio(audios), dim=0)
            if feats.shape[0] != n_slots:
                raise ValueError(f"{kind} features ({feats.shape[0]}) do not match placeholders ({n_slots})")
            x = x.masked_scatter(slots.unsqueeze(-1), feats.to(x.dtype))
        return x

    # ----------------------------------------------------------------- forward
    def forward(self, input_ids: Optional[torch.Tensor] = None, inputs_embeds: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None, attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None, cache: Optional[KVCache] = None,
                images: Optional[torch.Tensor] = None, audios=None,
                last_only: bool = False, return_hidden: bool = False) -> ModelOutput:
        """``labels`` are aligned with ``input_ids`` (shifted internally); -100 is ignored.

        ``attention_mask`` is (B, total_len) with 1 for real tokens (needed only for
        left-padded batches).  With a ``cache`` it must cover cached + current tokens.
        """
        cfg = self.cfg
        if inputs_embeds is None:
            x = self.tok_emb(input_ids)
            if images is not None or audios is not None or (input_ids == C.IMAGE_PAD_ID).any() \
                    or (input_ids == C.AUDIO_PAD_ID).any():
                x = self._inject_media(x, input_ids, images, audios)
        else:
            x = inputs_embeds
        B, T, _ = x.shape
        start = cache.length if cache is not None else 0
        S = start + T
        if attention_mask is not None and attention_mask.shape[1] != S:
            raise ValueError(f"attention_mask has length {attention_mask.shape[1]}, expected {S}")

        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, start:S]
            else:
                position_ids = torch.arange(start, S, device=x.device).unsqueeze(0).expand(B, -1)
        if int(position_ids.max()) >= cfg.max_seq_len:
            raise ValueError(f"position {int(position_ids.max())} exceeds max_seq_len={cfg.max_seq_len}")
        cos_t, sin_t = self._rope_tables(x.device)
        cos, sin = cos_t[position_ids], sin_t[position_ids]
        mask = build_attn_mask(T, S, start, attention_mask, cfg.sliding_window, x.device)

        use_ckpt = self.training and cfg.gradient_checkpointing and cache is None
        for blk in self.blocks:
            if use_ckpt:
                x = checkpoint(blk, x, cos, sin, mask, None, use_reentrant=False)
            else:
                x = blk(x, cos, sin, mask, cache)
        if cache is not None:
            cache.length += T
        h = self.norm(x)

        out = ModelOutput(hidden=h if return_hidden else None)
        aux = None
        if self.training and cfg.moe_every:
            aux = sum(b.ffn.aux_loss for b in self.blocks if b.is_moe)
            out.aux_loss = aux

        if labels is not None:
            lab = labels[:, 1:]
            sel = lab != -100
            if bool(sel.any()):
                logits = self.lm_head(h[:, :-1][sel])
                lm = F.cross_entropy(logits.float(), lab[sel])
            else:
                lm = h.sum() * 0.0
            out.lm_loss = lm
            out.loss = lm + cfg.moe_aux_loss_coef * aux if aux is not None else lm
        else:
            out.logits = self.lm_head(h[:, -1:] if last_only else h)
        return out
