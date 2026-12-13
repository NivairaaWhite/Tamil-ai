"""BPE training (pure Python, deterministic, heap + incremental pair counts)."""

from __future__ import annotations

import heapq
import unicodedata
from collections import Counter, defaultdict
from typing import Callable, Iterable, Optional

from .. import constants as C
from .pretokenize import chunk_to_base_ids, pretokenize
from .tokenizer import TamilTokenizer


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 32000,
    min_frequency: int = 2,
    normalize: Optional[str] = "NFC",
    log: Optional[Callable[[str], None]] = None,
) -> TamilTokenizer:
    """Learn BPE merges from ``texts``.

    The resulting vocabulary is ``416 + #merges``; fewer merges than requested
    are returned when the corpus runs out of pairs with ``>= min_frequency``
    occurrences (typical for tiny corpora).
    """
    if vocab_size < C.MERGE_OFFSET:
        raise ValueError(f"vocab_size must be >= {C.MERGE_OFFSET} (specials + bytes + Tamil block)")
    n_merges = vocab_size - C.MERGE_OFFSET

    word_freq: Counter = Counter()
    for t in texts:
        if normalize:
            t = unicodedata.normalize(normalize, t)
        word_freq.update(pretokenize(t))
    if log:
        log(f"tokenizer: {len(word_freq):,} distinct chunks, {sum(word_freq.values()):,} total")

    words: list[list[int]] = []
    freqs: list[int] = []
    for w, f in word_freq.items():
        words.append(chunk_to_base_ids(w))
        freqs.append(f)
    del word_freq

    pair_counts: dict = defaultdict(int)
    pair_words: dict = defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for pair in zip(w, w[1:]):
            pair_counts[pair] += f
            pair_words[pair].add(wi)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[tuple[int, int]] = []

    while len(merges) < n_merges:
        cur = 0
        pair = None
        while heap:
            negc, cand = heapq.heappop(heap)
            c = pair_counts.get(cand, 0)
            if c <= 0:
                continue
            if c != -negc:  # stale entry: re-queue with the live count
                heapq.heappush(heap, (-c, cand))
                continue
            pair, cur = cand, c
            break
        if pair is None or cur < min_frequency:
            break

        new_id = C.MERGE_OFFSET + len(merges)
        merges.append(pair)
        a, b = pair
        touched = set()
        for wi in pair_words.pop(pair, ()):
            w, f = words[wi], freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
            merged, i, n = [], 0, len(w)
            while i < n:
                if i < n - 1 and w[i] == a and w[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(w[i])
                    i += 1
            words[wi] = merged
            for p in zip(merged, merged[1:]):
                pair_counts[p] += f
                pair_words[p].add(wi)
                touched.add(p)
        pair_counts.pop(pair, None)
        for p in touched:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
        if log and len(merges) % 1000 == 0:
            log(f"tokenizer: {len(merges):,}/{n_merges:,} merges")

    if log:
        log(f"tokenizer: finished with {len(merges):,} merges (vocab {C.MERGE_OFFSET + len(merges):,})")
    return TamilTokenizer(merges, normalize=normalize)
