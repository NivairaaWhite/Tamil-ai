"""Turn raw text / JSONL files into train.bin / val.bin token shards."""

from __future__ import annotations

import json
import os
import warnings
import zlib
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from .. import constants as C
from .memmap import TokenWriter, dtype_for_vocab

TEXT_EXTS = (".txt", ".md", ".text")
JSON_EXTS = (".jsonl", ".ndjson")


def _expand(paths: Sequence[str]) -> list[str]:
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files.extend(os.path.join(root, n) for n in sorted(names))
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(f"input path not found: {p}")
    return sorted(files)


def iter_documents(paths: Sequence[str], text_field: str = "text",
                   split_paragraphs: bool = False) -> Iterator[str]:
    """Yield documents from .txt/.md (whole file, or blank-line separated paragraphs
    when ``split_paragraphs``) and .jsonl/.json (``text_field`` per record)."""
    for path in _expand(paths):
        low = path.lower()
        if low.endswith(TEXT_EXTS):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            parts = [t for t in text.split("\n\n")] if split_paragraphs else [text]
            for t in parts:
                if t.strip():
                    yield t.strip()
        elif low.endswith(JSON_EXTS):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for ln, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"{path}:{ln}: invalid JSON ({e.msg})") from None
                    t = rec.get(text_field) if isinstance(rec, dict) else None
                    if isinstance(t, str) and t.strip():
                        yield t
        elif low.endswith(".json"):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            for rec in data if isinstance(data, list) else [data]:
                t = rec.get(text_field) if isinstance(rec, dict) else (rec if isinstance(rec, str) else None)
                if isinstance(t, str) and t.strip():
                    yield t


def prepare_pretraining_data(
    paths: Sequence[str],
    tokenizer,
    out_dir: str,
    val_fraction: float = 0.01,
    min_val_tokens: int = 1024,
    seed: int = 0,
    text_field: str = "text",
    split_paragraphs: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Tokenise documents (each terminated by ``<|eos|>``) into ``train.bin`` and
    ``val.bin`` plus ``meta.json``.

    Documents are assigned to validation by a stable hash, so re-running with more
    data keeps the split.  If that leaves validation smaller than ``min_val_tokens``
    (tiny corpora, or a single large document) the tail of the training stream is
    moved into validation instead, so evaluation never silently starves.
    """
    os.makedirs(out_dir, exist_ok=True)
    dtype = dtype_for_vocab(tokenizer.vocab_size)
    train_path, val_path = os.path.join(out_dir, "train.bin"), os.path.join(out_dir, "val.bin")
    n_docs = 0
    with TokenWriter(train_path, dtype) as tw, TokenWriter(val_path, dtype) as vw:
        for i, doc in enumerate(iter_documents(paths, text_field, split_paragraphs)):
            ids = tokenizer.encode(doc) + [C.EOS_ID]
            is_val = (zlib.crc32(f"{seed}:{i}".encode()) % 100000) < int(val_fraction * 100000)
            (vw if is_val else tw).write(ids)
            n_docs += 1
            if log and n_docs % 10000 == 0:
                log(f"prepared {n_docs:,} documents ({tw.count + vw.count:,} tokens)")
        n_train, n_val = tw.count, vw.count
    if n_docs == 0:
        raise ValueError("no documents found in the given inputs (supported: .txt .md .jsonl .json)")

    moved = 0
    if n_val < min_val_tokens:
        # Take the tail of the training stream, but never more than 20% of it, so tiny
        # corpora still get a (small) validation split and large ones get what was asked.
        need = min(min_val_tokens - n_val, n_train // 5)
        if need > 0:
            arr = np.memmap(train_path, dtype=dtype, mode="r")
            tail = np.array(arr[n_train - need:])
            del arr
            with open(val_path, "ab") as f:
                f.write(tail.tobytes())
            with open(train_path, "r+b") as f:
                f.truncate((n_train - need) * np.dtype(dtype).itemsize)
            n_train, n_val, moved = n_train - need, n_val + need, need
        if n_val < min_val_tokens:
            msg = (f"warning: only {n_val} validation tokens (wanted {min_val_tokens}); the corpus has just "
                   f"{n_train + n_val} tokens, so validation will be {'empty' if n_val == 0 else 'tiny'}. "
                   f"Add more data for meaningful validation loss.")
            (log or warnings.warn)(msg)

    meta = {"vocab_size": tokenizer.vocab_size, "dtype": np.dtype(dtype).name, "train_tokens": n_train,
            "val_tokens": n_val, "documents": n_docs, "tail_moved_to_val": moved, "seed": seed}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    if log:
        log(f"wrote {n_train:,} train / {n_val:,} val tokens from {n_docs:,} documents to {out_dir}")
    return meta
