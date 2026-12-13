"""Grammar-constrained decoding: guarantee syntactically valid JSON.

A character-level JSON pushdown automaton (``step``) is lifted to the token level:
for each automaton state the set of tokens whose text keeps the output a valid JSON
prefix is computed once and cached.  Tokens that are not valid UTF-8 on their own
(partial multi-byte characters) are excluded while constrained.
"""

from __future__ import annotations

from typing import Optional

import torch

from .. import constants as C

MAX_DEPTH = 24
# Between JSON tokens, whitespace is capped at this many consecutive characters (enough for a newline plus
# deep indentation).  Without a cap, a model that falls into a newline loop can spend its entire budget
# between two tokens and end with a truncated, unusable document.  The cap is soft by up to one token's
# length, since a token holding several whitespace characters is accepted whole.
MAX_WS_RUN = 24
_WS = " \t\n\r"
_STRUCTURAL = frozenset(("top_obj", "value", "arr_first", "obj_first", "obj_key", "colon", "after"))
_HEX = frozenset("0123456789abcdefABCDEF")
_DIGITS = "0123456789"
_TERMINAL_NUM = ("zero", "int", "frac", "exp")

State = tuple  # (stack: tuple[str, ...], mode: str, aux)


def initial_state(require_object: bool = True) -> State:
    return ((), "top_obj" if require_object else "value", None)


def _start_value(stack, ch) -> Optional[State]:
    if ch == '"':
        return (stack, "str", False)
    if ch == "{":
        return (stack + ("o",), "obj_first", None) if len(stack) < MAX_DEPTH else None
    if ch == "[":
        return (stack + ("a",), "arr_first", None) if len(stack) < MAX_DEPTH else None
    if ch == "-":
        return (stack, "num", "minus")
    if ch == "0":
        return (stack, "num", "zero")
    if ch in "123456789":
        return (stack, "num", "int")
    if ch == "t":
        return (stack, "lit", "rue")
    if ch == "f":
        return (stack, "lit", "alse")
    if ch == "n":
        return (stack, "lit", "ull")
    return None


def _num_step(state: State, ch: str) -> Optional[State]:
    stack, _, sub = state
    nxt = None
    if sub == "minus":
        nxt = "zero" if ch == "0" else "int" if ch in "123456789" else None
    elif sub == "zero":
        nxt = "dot" if ch == "." else "e" if ch in "eE" else "END"
    elif sub == "int":
        nxt = "int" if ch in _DIGITS else "dot" if ch == "." else "e" if ch in "eE" else "END"
    elif sub == "dot":
        nxt = "frac" if ch in _DIGITS else None
    elif sub == "frac":
        nxt = "frac" if ch in _DIGITS else "e" if ch in "eE" else "END"
    elif sub == "e":
        nxt = "esign" if ch in "+-" else "exp" if ch in _DIGITS else None
    elif sub == "esign":
        nxt = "exp" if ch in _DIGITS else None
    elif sub == "exp":
        nxt = "exp" if ch in _DIGITS else "END"
    if nxt is None:
        return None
    if nxt == "END":
        if sub not in _TERMINAL_NUM:
            return None
        return step((stack, "after", None), ch)  # number ended; ch belongs to what follows
    return (stack, "num", nxt)


def step(state: State, ch: str) -> Optional[State]:
    """Advance the automaton by one character; ``None`` if ``ch`` is invalid here."""
    stack, mode, aux = state
    if mode == "str":
        if ch == '"':
            return (stack, "colon" if aux else "after", None)
        if ch == "\\":
            return (stack, "esc", aux)
        return None if ord(ch) < 0x20 else state
    if mode == "esc":
        if ch in '"\\/bfnrt':
            return (stack, "str", aux)
        return (stack, "hex", (aux, 4)) if ch == "u" else None
    if mode == "hex":
        is_key, n = aux
        if ch not in _HEX:
            return None
        return (stack, "str", is_key) if n == 1 else (stack, "hex", (is_key, n - 1))
    if mode == "lit":
        if ch != aux[0]:
            return None
        rest = aux[1:]
        return (stack, "after", None) if not rest else (stack, "lit", rest)
    if mode == "num":
        return _num_step(state, ch)

    if ch in _WS:
        return state
    if mode == "top_obj":
        return (("o",), "obj_first", None) if ch == "{" else None
    if mode == "value":
        return _start_value(stack, ch)
    if mode == "arr_first":
        return (stack[:-1], "after", None) if ch == "]" else _start_value(stack, ch)
    if mode == "obj_first":
        if ch == "}":
            return (stack[:-1], "after", None)
        return (stack, "str", True) if ch == '"' else None
    if mode == "obj_key":
        return (stack, "str", True) if ch == '"' else None
    if mode == "colon":
        return (stack, "value", None) if ch == ":" else None
    if mode == "after":
        if not stack:
            return None
        top = stack[-1]
        if ch == ",":
            return (stack, "obj_key" if top == "o" else "value", None)
        if (ch == "}" and top == "o") or (ch == "]" and top == "a"):
            return (stack[:-1], "after", None)
        return None
    return None  # pragma: no cover


def is_complete(state: State) -> bool:
    stack, mode, aux = state
    return not stack and (mode == "after" or (mode == "num" and aux in _TERMINAL_NUM))


def feed(state: Optional[State], text: str) -> Optional[State]:
    for ch in text:
        if state is None:
            return None
        state = step(state, ch)
    return state


class JSONConstraint:
    """Token-level JSON constraint bound to a tokenizer; share one instance across
    requests so the per-state masks are computed only once."""

    def __init__(self, tokenizer, model_vocab_size: int, require_object: bool = True):
        self.require_object = require_object
        self.V = model_vocab_size
        self.strs: list[Optional[str]] = [None] * tokenizer.vocab_size
        for i in range(C.N_SPECIAL, tokenizer.vocab_size):
            try:
                s = tokenizer.token_bytes[i].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.strs[i] = s or None
        self._masks: dict[State, torch.Tensor] = {}
        self.ws_start = torch.zeros(model_vocab_size, dtype=torch.bool)      # tokens that begin with whitespace
        for i, tok_str in enumerate(self.strs):
            if tok_str is not None and tok_str[0] in _WS:
                self.ws_start[i] = True

    def initial(self) -> State:
        return initial_state(self.require_object)

    def mask(self, state: State, ws_run: int = 0) -> torch.Tensor:
        """Boolean (V,) tensor: True where the token may come next.  ``ws_run`` is the number of
        consecutive whitespace characters just emitted between tokens (see :meth:`next_ws_run`); once it
        reaches :data:`MAX_WS_RUN`, tokens that begin with whitespace are no longer allowed."""
        base = self._base_mask(state)
        if ws_run >= MAX_WS_RUN and state[1] in _STRUCTURAL:
            capped = base & ~self.ws_start
            if capped.any():
                return capped
        return base

    def next_ws_run(self, state: State, ws_run: int, token_id: int) -> int:
        """Whitespace run after ``token_id`` is emitted in ``state``.  Whitespace inside a string is
        content and never counts; any other character resets the run."""
        text = self.strs[token_id] if token_id < len(self.strs) else None
        if text is None:
            return ws_run
        for ch in text:
            structural = state[1] in _STRUCTURAL
            nxt = step(state, ch)
            if nxt is None:
                return ws_run
            ws_run = ws_run + 1 if (structural and ch in _WS) else 0
            state = nxt
        return ws_run

    def _base_mask(self, state: State) -> torch.Tensor:
        hit = self._masks.get(state)
        if hit is not None:
            return hit
        m = torch.zeros(self.V, dtype=torch.bool)
        if is_complete(state):
            m[C.END_ID] = m[C.EOS_ID] = True
        else:
            for i, s in enumerate(self.strs):
                if s is not None and feed(state, s) is not None:
                    m[i] = True
            if not m.any():  # dead end: let the model stop rather than emit junk
                m[C.END_ID] = m[C.EOS_ID] = True
        if len(self._masks) > 4096:
            self._masks.clear()
        self._masks[state] = m
        return m

    def advance(self, state: State, token_id: int) -> State:
        if token_id in (C.END_ID, C.EOS_ID) or token_id >= len(self.strs) or self.strs[token_id] is None:
            return state
        new = feed(state, self.strs[token_id])
        return state if new is None else new
