"""TamilTokenizer: lossless byte-fallback BPE with atomic Tamil code points."""

from __future__ import annotations

import codecs
import json
import os
import re
import unicodedata
from typing import Iterable, Optional, Sequence

from .. import constants as C
from .chat import content_to_text, format_tools_prompt, render_tool_call
from .pretokenize import chunk_to_base_ids, pretokenize

_FORMAT = "tamil-ai-bpe"
_VERSION = 1


class TamilTokenizer:
    def __init__(self, merges: Sequence[Sequence[int]] = (), normalize: Optional[str] = "NFC"):
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.normalize = normalize
        self.vocab_size = C.MERGE_OFFSET + len(self.merges)
        self._ranks = {pair: r for r, pair in enumerate(self.merges)}

        tb: list[bytes] = [b""] * self.vocab_size
        for i, s in enumerate(C.SPECIAL_TOKENS):
            tb[i] = s.encode("utf-8")
        for b in range(256):
            tb[C.BYTE_OFFSET + b] = bytes([b])
        for k in range(C.TAMIL_SIZE):
            tb[C.TAMIL_OFFSET + k] = chr(C.TAMIL_START + k).encode("utf-8")
        for r, (a, b) in enumerate(self.merges):
            if a >= C.MERGE_OFFSET + r or b >= C.MERGE_OFFSET + r:
                raise ValueError(f"merge {r} refers to a token that does not exist yet")
            tb[C.MERGE_OFFSET + r] = tb[a] + tb[b]
        self.token_bytes = tb

        self._cache: dict[str, tuple[int, ...]] = {}
        self._special_re = re.compile(
            "(" + "|".join(re.escape(s) for s in sorted(C.SPECIAL_TOKENS, key=len, reverse=True)) + ")"
        )
        self._nl = self._encode_ordinary("\n")

    # ------------------------------------------------------------------ encode
    def _bpe(self, ids: list[int]) -> list[int]:
        ranks = self._ranks
        while len(ids) > 1:
            best_rank = None
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
            if best_rank is None:
                break
            a, b = self.merges[best_rank]
            new = C.MERGE_OFFSET + best_rank
            out, i, n = [], 0, len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        hit = self._cache.get(chunk)
        if hit is None:
            hit = tuple(self._bpe(chunk_to_base_ids(chunk)))
            if len(self._cache) > 200_000:
                self._cache.clear()
            self._cache[chunk] = hit
        return hit

    def _encode_ordinary(self, text: str) -> list[int]:
        if self.normalize:
            text = unicodedata.normalize(self.normalize, text)
        ids: list[int] = []
        for chunk in pretokenize(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False,
               allow_special: bool = False) -> list[int]:
        """Encode text.  Special-token strings such as ``<|end|>`` are treated as
        plain text unless ``allow_special=True`` (so user input can never inject
        control tokens)."""
        ids: list[int] = [C.BOS_ID] if add_bos else []
        if allow_special:
            for part in self._special_re.split(text):
                if part in C.SPECIAL_ID:
                    ids.append(C.SPECIAL_ID[part])
                elif part:
                    ids.extend(self._encode_ordinary(part))
        else:
            ids.extend(self._encode_ordinary(text))
        if add_eos:
            ids.append(C.EOS_ID)
        return ids

    def encode_batch(self, texts: Iterable[str], **kw) -> list[list[int]]:
        return [self.encode(t, **kw) for t in texts]

    # ------------------------------------------------------------------ decode
    def decode_bytes(self, ids: Iterable[int], skip_special: bool = True) -> bytes:
        tb, n = self.token_bytes, self.vocab_size
        parts = []
        for i in ids:
            i = int(i)
            if i < 0 or i >= n or (skip_special and i < C.N_SPECIAL):
                continue
            parts.append(tb[i])
        return b"".join(parts)

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        return self.decode_bytes(ids, skip_special).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.token_bytes[i].decode("utf-8", errors="replace")

    def stream_decoder(self) -> "StreamDecoder":
        return StreamDecoder(self)

    # -------------------------------------------------------------- chat format
    def encode_chat(self, messages: Sequence[dict], add_generation_prompt: bool = False,
                    tools: Optional[Sequence[dict]] = None, add_bos: bool = True,
                    return_mask: bool = False):
        """Render ``messages`` with the Tamil AI chat template.

        Returns ids, or ``(ids, trainable_mask)`` when ``return_mask`` is true.
        The mask marks assistant content, tool calls and the closing ``<|end|>``:
        exactly what supervised fine-tuning should learn.
        """
        ids: list[int] = []
        mask: list[bool] = []

        def add(seg: Sequence[int], train: bool = False):
            ids.extend(seg)
            mask.extend([train] * len(seg))

        nl = self._nl
        msgs = [dict(m) for m in messages]
        if tools:
            tp = format_tools_prompt(list(tools))
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = content_to_text(msgs[0].get("content")) + "\n\n" + tp
            else:
                msgs.insert(0, {"role": "system", "content": tp})

        if add_bos:
            add([C.BOS_ID])
        markers = {"system": C.SYSTEM_ID, "user": C.USER_ID, "assistant": C.ASSISTANT_ID, "tool": C.TOOL_ID}
        for m in msgs:
            role = m.get("role")
            if role not in markers:
                raise ValueError(f"unknown role {role!r}; expected one of {sorted(markers)}")
            is_assistant = role == "assistant"
            add([markers[role]] + nl)
            content = m.get("content")
            if isinstance(content, list):
                for part in content:
                    self._add_part(part, add, train=is_assistant)
            elif content is not None and content != "":
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                add(self._encode_ordinary(text), is_assistant)
            for call in m.get("tool_calls") or []:
                add([C.TOOL_CALL_ID], True)
                add(self._encode_ordinary(render_tool_call(call)), True)
                add([C.TOOL_CALL_END_ID], True)
            add([C.END_ID], is_assistant)
            add(nl)
        if add_generation_prompt:
            add([C.ASSISTANT_ID] + nl)
        return (ids, mask) if return_mask else ids

    def _add_part(self, part, add, train: bool):
        kind = part.get("type", "text")
        if kind == "text":
            add(self._encode_ordinary(part.get("text", "")), train)
        elif kind in ("image", "audio"):
            n = int(part.get("num_tokens", 0))
            if n <= 0:
                raise ValueError(f"{kind} part needs 'num_tokens' (use MultimodalProcessor)")
            if kind == "image":
                add([C.IMAGE_ID] + [C.IMAGE_PAD_ID] * n + [C.IMAGE_END_ID])
            else:
                add([C.AUDIO_ID] + [C.AUDIO_PAD_ID] * n + [C.AUDIO_END_ID])
        else:
            raise ValueError(f"unknown content part type {kind!r}")

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {
            "format": _FORMAT,
            "version": _VERSION,
            "normalize": self.normalize,
            "layout": {"n_special": C.N_SPECIAL, "byte_offset": C.BYTE_OFFSET,
                       "tamil_offset": C.TAMIL_OFFSET, "merge_offset": C.MERGE_OFFSET},
            "specials": C.SPECIAL_TOKENS,
            "merges": [list(m) for m in self.merges],
        }

    def save(self, path: str) -> str:
        """Save to ``path`` (a directory or a ``.json`` file)."""
        if not path.endswith(".json"):
            os.makedirs(path, exist_ok=True)
            path = os.path.join(path, "tokenizer.json")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
        os.replace(tmp, path)
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "TamilTokenizer":
        if d.get("format") != _FORMAT:
            raise ValueError(f"not a Tamil AI tokenizer file (format={d.get('format')!r})")
        lay = d.get("layout", {})
        if lay.get("merge_offset") != C.MERGE_OFFSET or d.get("specials") != C.SPECIAL_TOKENS:
            raise ValueError("tokenizer vocabulary layout does not match this version of tamil_ai")
        return cls(d["merges"], d.get("normalize", "NFC"))

    @classmethod
    def load(cls, path: str) -> "TamilTokenizer":
        if os.path.isdir(path):
            path = os.path.join(path, "tokenizer.json")
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    # ------------------------------------------------------------------- stats
    def fertility(self, text: str) -> dict:
        """Tokens per whitespace word and UTF-8 bytes per token (higher bytes/token
        and lower tokens/word mean a more efficient tokenizer for this text)."""
        words = max(1, len(text.split()))
        toks = max(1, len(self.encode(text)))
        return {"tokens": toks, "words": words, "tokens_per_word": toks / words,
                "bytes_per_token": len(text.encode("utf-8")) / toks}

    def __len__(self) -> int:
        return self.vocab_size


class StreamDecoder:
    """Incremental decoder: feed token ids, get text as soon as complete UTF-8
    characters are available (multi-byte characters can span several tokens)."""

    def __init__(self, tok: TamilTokenizer, skip_special: bool = True):
        self.tok = tok
        self.skip_special = skip_special
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        if token_id < 0 or token_id >= self.tok.vocab_size:
            return ""
        if self.skip_special and token_id < C.N_SPECIAL:
            return ""
        return self._dec.decode(self.tok.token_bytes[token_id], final=False)

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)
