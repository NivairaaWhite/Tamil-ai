from __future__ import annotations

import numpy as np

from ..data.memmap import open_split


class PretrainSource:
    """Random fixed-length windows from ``train.bin`` / ``val.bin``.  Batches are a pure
    function of (seed, split, step, micro, rank), so resuming never repeats or skips data
    and ranks never see the same window."""

    def __init__(self, data_dir: str, seq_len: int, seed: int = 1337):
        self.train = open_split(data_dir, "train")
        self.val = open_split(data_dir, "val")
        if self.train is None:
            raise FileNotFoundError(f"no train.bin in {data_dir}; run `tamil-ai prepare` first")
        self.seq_len, self.seed = seq_len, seed

    def get_batch(self, split, step, rank, world, micro, batch_size, accum=1):
        ds = self.train if split == "train" else self.val
        if ds is None:
            raise ValueError(f"no {split} data")
        rng = np.random.default_rng([self.seed, 0 if split == "train" else 1, step, micro, rank])
        return ds.sample(batch_size, self.seq_len, rng)
