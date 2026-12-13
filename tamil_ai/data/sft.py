"""Supervised fine-tuning and preference data."""

from __future__ import annotations

import json
import zlib
from typing import Optional, Sequence

import numpy as np
import torch

from .. import constants as C
from ..multimodal import has_media
from ..tokenizer import content_to_text


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{ln}: invalid JSON ({e.msg})") from None
    return rows


def _with_system(messages: list[dict], default_system: Optional[str]) -> list[dict]:
    if default_system and (not messages or messages[0].get("role") != "system"):
        return [{"role": "system", "content": default_system}] + list(messages)
    return list(messages)


def tokenize_chat_records(records: Sequence[dict], tok, max_len: int,
                          default_system: Optional[str] = C.DEFAULT_SYSTEM_PROMPT,
                          truncate: bool = False, processor=None,
                          media_root: Optional[str] = None) -> tuple[list, int]:
    """Return ``([example, ...], n_dropped)``.  Only assistant turns (content, tool calls and the
    closing ``<|end|>``) carry labels.  An example is ``(input_ids, labels)``, or
    ``(input_ids, labels, media)`` when the conversation contains images or audio, where ``media``
    lists ``("image" | "audio", reference)`` in prompt order and is decoded lazily at batch time.

    Multimodal records need a ``processor`` (:class:`~tamil_ai.multimodal.MultimodalProcessor` of a
    model with the matching encoders); relative file references are looked up under ``media_root``.

    Examples longer than ``max_len`` are **dropped** (and counted), not cut: right-truncation
    removes the end of the conversation (closing ``<|/tool_call|>``, ``<|end|>``, the final
    answer), so the model would learn to emit unterminated turns.  Pass ``truncate=True`` to
    keep truncated text examples anyway (e.g. for long documents where a prefix is still useful).
    Examples with media are never truncated, because cutting through an image or audio block would
    leave placeholders without features.
    """
    out, dropped = [], 0
    for n, rec in enumerate(records, 1):
        msgs = rec.get("messages")
        if not msgs or not any(m.get("role") == "assistant" for m in msgs):
            dropped += 1
            continue
        msgs = _with_system(msgs, default_system)
        media: list = []
        if has_media(msgs):
            if processor is None:
                raise ValueError(f"record {n} contains images or audio, but the model has no vision/audio "
                                 f"encoder; create it with `tamil-ai init --multimodal`")
            try:
                msgs, media = processor.plan(msgs, media_root)
            except ValueError as e:
                raise ValueError(f"record {n}: {e}") from None
        ids, mask = tok.encode_chat(msgs, tools=rec.get("tools"), return_mask=True)
        if len(ids) > max_len:
            if not truncate or media:
                dropped += 1
                continue
            ids, mask = ids[:max_len], mask[:max_len]
        if not any(mask):
            dropped += 1
            continue
        labels = [i if m else -100 for i, m in zip(ids, mask)]
        out.append((ids, labels, media) if media else (ids, labels))
    return out, dropped


class SFTData:
    """Tokenised chat examples with deterministic epoch shuffling and dynamic padding."""

    def __init__(self, examples: list, val_fraction: float = 0.1, seed: int = 0, min_val: int = 1,
                 processor=None):
        if not examples:
            raise ValueError("no usable SFT examples (need 'messages' containing an assistant turn)")
        if processor is None and any(len(e) > 2 for e in examples):
            raise ValueError("these examples contain images or audio; pass the model's MultimodalProcessor")
        self.processor = processor
        val_idx = {i for i in range(len(examples))
                   if zlib.crc32(f"{seed}:{i}".encode()) % 1000 < int(val_fraction * 1000)}
        if val_fraction > 0 and len(val_idx) < min_val and len(examples) > 2 * min_val:
            val_idx = set(range(len(examples) - min_val, len(examples)))
        self.train = [e for i, e in enumerate(examples) if i not in val_idx]
        self.val = [e for i, e in enumerate(examples) if i in val_idx]
        if not self.train:
            self.train, self.val = self.val, []
        self.seed = seed
        self._perms: dict[int, np.ndarray] = {}

    def _perm(self, epoch: int) -> np.ndarray:
        if epoch not in self._perms:
            if len(self._perms) > 2:
                self._perms.clear()
            self._perms[epoch] = np.random.default_rng([self.seed, epoch]).permutation(len(self.train))
        return self._perms[epoch]

    @staticmethod
    def _collate_text(rows: list) -> dict:
        """Right-pad ``(input_ids, labels, ...)`` rows into ``input_ids`` / ``labels`` tensors."""
        L = max(len(r[0]) for r in rows)
        ids = torch.full((len(rows), L), C.PAD_ID, dtype=torch.long)
        lab = torch.full((len(rows), L), -100, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r[0])] = torch.tensor(r[0])
            lab[i, :len(r[1])] = torch.tensor(r[1])
        return {"input_ids": ids, "labels": lab}

    def _collate(self, rows: list) -> dict:
        batch = self._collate_text(rows)
        # Media is decoded here, per batch, so memory stays flat however large the dataset is.  Rows are
        # taken in order, which is the order the model scatters features into the placeholders.
        media = [m for r in rows if len(r) > 2 for m in r[2]]
        if media:
            images, audios = self.processor.load_media(media)
            if images is not None:
                batch["images"] = images
            if audios is not None:
                batch["audios"] = audios
        return batch

    def get_batch(self, split: str, step: int, rank: int, world: int, micro: int,
                  batch_size: int, accum: int = 1) -> dict[str, torch.Tensor]:
        data = self.train if split == "train" else self.val
        if not data:
            raise ValueError(f"no {split} examples")
        if split != "train":  # validation: fixed order, rotating with ``step``
            rows = [data[(step * batch_size + micro * batch_size + j) % len(data)] for j in range(batch_size)]
            return self._collate(rows)
        base = step * batch_size * accum * world + (micro * world + rank) * batch_size
        rows = []
        for j in range(batch_size):
            epoch, k = divmod(base + j, len(data))
            rows.append(data[int(self._perm(epoch)[k])])
        return self._collate(rows)


class PreferenceData:
    """Chosen/rejected pairs for DPO.  Record: ``{"prompt": str | [messages],
    "chosen": str, "rejected": str}``."""

    def __init__(self, records: Sequence[dict], tok, max_len: int, default_system: Optional[str] = C.DEFAULT_SYSTEM_PROMPT):
        self.rows = []
        for r in records:
            p = r["prompt"]
            msgs = [{"role": "user", "content": p}] if isinstance(p, str) else list(p)
            prompt = tok.encode_chat(_with_system(msgs, default_system), add_generation_prompt=True)
            c = tok.encode(content_to_text(r["chosen"])) + [C.END_ID]
            j = tok.encode(content_to_text(r["rejected"])) + [C.END_ID]
            if len(prompt) + max(len(c), len(j)) > max_len:
                keep = max_len - max(len(c), len(j))
                if keep < 8:
                    continue
                prompt = prompt[-keep:]
            self.rows.append((prompt, c, j))
        if not self.rows:
            raise ValueError("no usable preference pairs")
        n_val = max(1, len(self.rows) // 10) if len(self.rows) >= 10 else 0
        self.val, self.train = self.rows[:n_val], self.rows[n_val:]

    @staticmethod
    def _pack(prompt: list[int], resp: list[int]):
        return prompt + resp, [-100] * len(prompt) + resp

    def get_batch(self, split: str, step: int, rank: int, world: int, micro: int,
                  batch_size: int, accum: int = 1) -> dict[str, torch.Tensor]:
        data = self.train if split == "train" else self.val
        if not data:
            raise ValueError(f"no {split} pairs")
        base = step * batch_size * accum * world + (micro * world + rank) * batch_size
        chosen, rejected = [], []
        for j in range(batch_size):
            p, c, r = data[(base + j) % len(data)]
            chosen.append(self._pack(p, c))
            rejected.append(self._pack(p, r))
        a, b = SFTData._collate_text(chosen), SFTData._collate_text(rejected)
        return {"chosen_ids": a["input_ids"], "chosen_labels": a["labels"],
                "rejected_ids": b["input_ids"], "rejected_labels": b["labels"]}
