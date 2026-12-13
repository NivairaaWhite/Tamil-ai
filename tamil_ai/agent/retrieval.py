"""Retrieval-augmented generation: chunking, BM25 (Tamil-aware) and optional dense fusion."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..tokenizer.pretokenize import is_tamil_char, word_tokens

_STEM_LEN = 5
_SENT_RE = re.compile(r"(?<=[.!?।])\s+|\n{2,}")


def analyze(text: str, tamil_stem: bool = True) -> list[str]:
    """Words, plus for Tamil words of >= 5 code points a ``~``-prefixed 5-code-point stem.
    Tamil is agglutinative ("மதுரை", "மதுரையில்", "மதுரைக்கு"), so exact-word matching
    misses most inflected forms; the stem recovers them without a morphological analyser."""
    out: list[str] = []
    for w in word_tokens(text):
        out.append(w)
        if tamil_stem and len(w) >= _STEM_LEN and is_tamil_char(w[0]):
            out.append("~" + w[:_STEM_LEN])
    return out


def chunk_text(text: str, chunk_chars: int = 600, overlap: int = 100) -> list[str]:
    """Greedy sentence-aware chunking with character overlap."""
    sents = [s.strip() for s in _SENT_RE.split(text) if s and s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sents:
        while len(s) > chunk_chars:  # oversized sentence: hard split
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:chunk_chars])
            s = s[chunk_chars - overlap:] if overlap < chunk_chars else s[chunk_chars:]
        if cur and len(cur) + 1 + len(s) > chunk_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail + " " + s).strip() if tail else s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []

    def add(self, tokens: list[str]) -> int:
        doc_id = len(self.doc_len)
        self.doc_len.append(len(tokens))
        for term, tf in Counter(tokens).items():
            self.postings[term].append((doc_id, tf))
        return doc_id

    def search(self, tokens: list[str], k: int = 5) -> list[tuple[int, float]]:
        n = len(self.doc_len)
        if n == 0:
            return []
        avg = (sum(self.doc_len) / n) or 1.0
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokens):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = math.log(1.0 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for doc_id, tf in plist:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / avg)
                scores[doc_id] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


@dataclass
class Hit:
    text: str
    source: str
    score: float


class KnowledgeBase:
    """In-memory document store with BM25 search and optional dense re-ranking.

    ``embedder`` maps ``list[str] -> array (n, d)`` (e.g. ``TamilAI.embed``); when given,
    BM25 and cosine rankings are merged with reciprocal-rank fusion.
    """

    def __init__(self, chunk_chars: int = 600, overlap: int = 100, tamil_stem: bool = True,
                 embedder: Optional[Callable[[list[str]], object]] = None):
        self.chunk_chars, self.overlap, self.tamil_stem = chunk_chars, overlap, tamil_stem
        self.embedder = embedder
        self.chunks: list[tuple[str, str]] = []   # (text, source)
        self.index = BM25Index()
        self._vecs: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add_text(self, text: str, source: str = "") -> int:
        pieces = chunk_text(text, self.chunk_chars, self.overlap)
        for p in pieces:
            self.chunks.append((p, source))
            self.index.add(analyze(p, self.tamil_stem))
        if self.embedder is not None and pieces:
            v = np.asarray(self.embedder(pieces), dtype=np.float32)
            self._vecs.extend(v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-8, None))
        return len(pieces)

    def add_file(self, path: str) -> int:
        n = 0
        low = path.lower()
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            if low.endswith((".jsonl", ".ndjson")):
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        n += self.add_text(rec.get("text", ""), rec.get("source", os.path.basename(path)))
            else:
                n += self.add_text(f.read(), os.path.basename(path))
        return n

    def search(self, query: str, k: int = 4) -> list[Hit]:
        bm = self.index.search(analyze(query, self.tamil_stem), max(k * 3, 10))
        if self.embedder is None or not self._vecs:
            return [Hit(self.chunks[i][0], self.chunks[i][1], s) for i, s in bm[:k]]
        q = np.asarray(self.embedder([query]), dtype=np.float32)[0]
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        sims = np.stack(self._vecs) @ q
        dense = list(np.argsort(-sims)[: max(k * 3, 10)])
        fused: dict[int, float] = defaultdict(float)
        for rank, (i, _) in enumerate(bm):
            fused[i] += 1.0 / (60 + rank)
        for rank, i in enumerate(dense):
            fused[int(i)] += 1.0 / (60 + rank)
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [Hit(self.chunks[i][0], self.chunks[i][1], s) for i, s in top]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for text, src in self.chunks:
                f.write(json.dumps({"text": text, "source": src}, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str, **kw) -> "KnowledgeBase":
        kb = cls(**kw)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    kb.chunks.append((rec["text"], rec.get("source", "")))
        kb.index = BM25Index()
        for text, _ in kb.chunks:
            kb.index.add(analyze(text, kb.tamil_stem))
        if kb.embedder is not None and kb.chunks:
            v = np.asarray(kb.embedder([t for t, _ in kb.chunks]), dtype=np.float32)
            kb._vecs = list(v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-8, None))
        return kb
