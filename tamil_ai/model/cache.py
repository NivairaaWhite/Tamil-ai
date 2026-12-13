from __future__ import annotations

import torch


class KVCache:
    """Pre-allocated key/value cache for incremental decoding.

    ``length`` is advanced by the model once per forward pass, after every layer
    has written its slice.
    """

    def __init__(self, n_layers: int, batch: int, n_kv_heads: int, head_dim: int, max_len: int,
                 dtype: torch.dtype = torch.float32, device=None):
        shape = (batch, n_kv_heads, max_len, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.max_len = max_len
        self.length = 0

    def update(self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor):
        t = k_new.shape[2]
        end = self.length + t
        if end > self.max_len:
            raise RuntimeError(f"KV cache overflow: {end} > {self.max_len}")
        self.k[layer][:, :, self.length:end] = k_new.to(self.k[layer].dtype)
        self.v[layer][:, :, self.length:end] = v_new.to(self.v[layer].dtype)
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def reset(self) -> None:
        self.length = 0
