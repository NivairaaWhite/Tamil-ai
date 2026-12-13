"""Script-aware pre-tokenisation.

Text is split into chunks *before* BPE so merges never cross word boundaries.
The splitter is Tamil-aware: a run of Tamil-block characters (consonants,
vowel signs, pulli, digits) is one chunk, so combining marks are never torn
away from their base letter.  `"".join(pretokenize(s)) == s` always holds.
"""

from __future__ import annotations

import unicodedata

from .. import constants as C

SPACE, TAMIL, LETTER, DIGIT, OTHER = range(5)
_ZW = ("‌", "‍")  # ZWNJ / ZWJ occur inside Tamil words
_CONTRACTIONS = ("re", "ve", "ll", "s", "t", "d", "m")


def is_tamil_char(ch: str) -> bool:
    return C.TAMIL_START <= ord(ch) <= C.TAMIL_END


def classify(ch: str) -> int:
    o = ord(ch)
    if C.TAMIL_START <= o <= C.TAMIL_END:
        return TAMIL
    if ch.isspace():
        return SPACE
    if o < 128:
        if ch.isalpha():
            return LETTER
        if ch.isdigit():
            return DIGIT
        return OTHER
    cat = unicodedata.category(ch)
    if cat[0] in "LM":  # letters and combining marks of other scripts
        return LETTER
    if cat == "Nd":
        return DIGIT
    return OTHER


def pretokenize(text: str) -> list[str]:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        start = i
        ch = text[i]
        # a single leading space is glued to the following word / symbol run
        if ch == " " and i + 1 < n and not text[i + 1].isspace():
            i += 1
            ch = text[i]
        cls = classify(ch)

        if cls == SPACE:
            j = i
            while j < n and text[j].isspace():
                j += 1
            if j < n and j - i > 1 and text[j - 1] == " ":
                j -= 1  # leave the last space for the next word
            out.append(text[start:j])
            i = j
            continue

        if cls in (TAMIL, LETTER):
            j = i + 1
            while j < n:
                c = text[j]
                if c in _ZW or classify(c) == cls:
                    j += 1
                else:
                    break
            out.append(text[start:j])
            i = j
            continue

        if cls == DIGIT:  # digits are split one by one (better for arithmetic)
            out.append(text[start : i + 1])
            i += 1
            continue

        # OTHER: punctuation / symbols / emoji
        if ch in "'’":
            low = text[i + 1 : i + 4].lower()
            matched = None
            for suf in _CONTRACTIONS:
                end = i + 1 + len(suf)
                if low.startswith(suf) and not (end < n and text[end].isalpha()):
                    matched = suf
                    break
            if matched:
                j = i + 1 + len(matched)
                out.append(text[start:j])
                i = j
                continue
        j = i + 1
        while j < n and classify(text[j]) == OTHER:
            j += 1
        out.append(text[start:j])
        i = j
    return out


def chunk_to_base_ids(chunk: str) -> list[int]:
    """Map a chunk to base symbols: Tamil code points stay atomic, everything
    else falls back to UTF-8 bytes."""
    ids: list[int] = []
    for ch in chunk:
        o = ord(ch)
        if C.TAMIL_START <= o <= C.TAMIL_END:
            ids.append(C.TAMIL_OFFSET + o - C.TAMIL_START)
        else:
            ids.extend(C.BYTE_OFFSET + b for b in ch.encode("utf-8", "replace"))
    return ids


def word_tokens(text: str) -> list[str]:
    """Lower-cased word tokens for retrieval; keeps Tamil combining marks
    (Python's ``\\w`` would split Tamil words at every vowel sign)."""
    words: list[str] = []
    buf: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in "LMN" or ch in _ZW:
            buf.append(ch)
        elif buf:
            words.append("".join(buf).lower())
            buf = []
    if buf:
        words.append("".join(buf).lower())
    return words
