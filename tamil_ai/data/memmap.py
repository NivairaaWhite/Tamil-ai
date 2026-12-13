"""Memory-mapped token files for terabyte-scale pretraining data."""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch


def dtype_for_vocab(vocab_size: int):
    return np.uint16 if vocab_size <= 65536 else np.uint32


class TokenWriter:
    """Append-only writer for a flat token file."""

    def __init__(self, path: str, dtype):
        self.path, self.dtype = path, np.dtype(dtype)
        self._f = open(path, "wb")
        self.count = 0

    def write(self, ids) -> None:
        arr = np.asarray(ids, dtype=self.dtype)
        self._f.write(arr.tobytes())
        self.count += arr.size

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class MemmapTokens:
    """Random-window access to a flat token file without loading it into RAM."""

    def __init__(self, path: str, dtype):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"token file not found: {path}")
        self.path = path
        self.data = np.memmap(path, dtype=dtype, mode="r")

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def sample(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        n = len(self)
        if n < seq_len + 1:
            raise ValueError(
                f"{self.path} has only {n} tokens but seq_len={seq_len} needs at least {seq_len + 1}; "
                f"use a larger corpus or a smaller --seq-len"
            )
        starts = rng.integers(0, n - seq_len, size=batch_size)
        x = np.stack([self.data[s:s + seq_len] for s in starts]).astype(np.int64)
        t = torch.from_numpy(x)
        return {"input_ids": t, "labels": t.clone()}


def load_meta(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def open_split(data_dir: str, split: str) -> Optional[MemmapTokens]:
    meta = load_meta(data_dir)
    path = os.path.join(data_dir, f"{split}.bin")
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    return MemmapTokens(path, meta["dtype"])
