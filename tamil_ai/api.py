"""High-level Python API: load a model directory and chat, stream, embed or run agents."""

from __future__ import annotations

import os
from dataclasses import fields
from typing import Iterator, Optional, Sequence

import torch

from . import constants as C
from .agent import Agent, Completion, ToolRegistry, default_tools
from .generation import Generator, SamplingParams
from .model import Transformer, load_pretrained
from .multimodal import MultimodalProcessor
from .tokenizer import TamilTokenizer, parse_tool_calls

_SAMPLING_FIELDS = {f.name for f in fields(SamplingParams)}


def _split_kwargs(kw: dict) -> tuple[SamplingParams, dict]:
    s = {k: v for k, v in kw.items() if k in _SAMPLING_FIELDS}
    return SamplingParams(**s), {k: v for k, v in kw.items() if k not in _SAMPLING_FIELDS}


class TamilAI:
    def __init__(self, model: Transformer, tokenizer: TamilTokenizer, system_prompt: Optional[str] = C.DEFAULT_SYSTEM_PROMPT):
        if model.cfg.vocab_size < tokenizer.vocab_size:
            raise ValueError(f"model vocab ({model.cfg.vocab_size}) is smaller than tokenizer vocab ({tokenizer.vocab_size})")
        self.model, self.tokenizer, self.system_prompt = model.eval(), tokenizer, system_prompt
        self.generator = Generator(model, tokenizer)
        self.processor = MultimodalProcessor(model.cfg)

    # ----------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str, device: str = "auto", dtype: str = "auto", **kw) -> "TamilAI":
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype == "auto":
            dtype = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.startswith("cuda") else "fp32"
        td = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        model = load_pretrained(path, device=device, dtype=td)
        tok_dir = path if os.path.isfile(os.path.join(path, "tokenizer.json")) else None
        if tok_dir is None:
            raise FileNotFoundError(f"{path} has no tokenizer.json")
        return cls(model, TamilTokenizer.load(tok_dir), **kw)

    # ----------------------------------------------------------------- internals
    def _normalize(self, messages) -> list[dict]:
        msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else [dict(m) for m in messages]
        if not msgs:
            raise ValueError("messages must not be empty")
        if self.system_prompt and msgs[0].get("role") != "system":
            msgs.insert(0, {"role": "system", "content": self.system_prompt})
        return msgs

    def _prepare_ex(self, messages, tools, max_new_tokens: Optional[int] = None):
        """-> ``(ids, images, audios, dropped_turns)``.

        A conversation that does not fit the context window loses its **oldest whole turns** (a user
        message and the replies that follow it), never its system prompt, tool definitions or latest
        message.  Cutting the token stream instead would delete the beginning of the chat template and
        leave a half turn at the start.  If even the latest turn alone is too long, the generator's own
        left-truncation applies and ``Completion.prompt_truncated`` says so."""
        msgs = self._normalize(messages)
        max_new = SamplingParams().max_new_tokens if max_new_tokens is None else max_new_tokens
        budget = self.generator.prompt_budget(max_new)
        dropped = 0
        while True:
            processed, images, audios = self.processor.process(msgs)
            ids = self.tokenizer.encode_chat(processed, add_generation_prompt=True, tools=tools)
            users = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
            if len(ids) <= budget or len(users) < 2:
                return ids, images, audios, dropped
            msgs = msgs[:users[0]] + msgs[users[1]:]            # drop the oldest turn
            dropped += 1

    def _prepare(self, messages, tools, max_new_tokens: Optional[int] = None):
        return self._prepare_ex(messages, tools, max_new_tokens)[:3]

    # --------------------------------------------------------------------- chat
    def complete(self, messages, tools: Optional[Sequence[dict]] = None, params: Optional[SamplingParams] = None) -> Completion:
        """Full result of one assistant turn: text, parsed tool calls and token usage."""
        ids, images, audios, dropped = self._prepare_ex(messages, tools, params.max_new_tokens if params else None)
        res = self.generator.generate(ids, params, images=images, audios=audios)
        content, calls, errors = parse_tool_calls(res.raw_text)
        if not calls and not errors:
            content = res.text
        return Completion(content=content, tool_calls=calls, parse_errors=errors,
                          finish_reason="tool_calls" if calls else res.finish_reason,
                          prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
                          prompt_truncated=res.prompt_truncated or dropped > 0)

    def chat(self, messages, tools: Optional[Sequence[dict]] = None, **kw) -> str:
        """Reply text for a user string or a list of chat messages.  Keyword arguments are
        sampling options (``temperature``, ``top_p``, ``max_new_tokens``, ``stop``, ``json_mode`` ...)."""
        params, _ = _split_kwargs(kw)
        return self.complete(messages, tools, params).content

    def stream(self, messages, **kw) -> Iterator[str]:
        params, _ = _split_kwargs(kw)
        ids, images, audios = self._prepare(messages, None, params.max_new_tokens)
        for d in self.generator.stream(ids, params, images=images, audios=audios):
            if d.text:
                yield d.text

    def generate(self, prompt: str, add_bos: bool = True, **kw) -> str:
        """Plain text continuation (no chat template)."""
        params, _ = _split_kwargs(kw)
        return self.generator.generate(self.tokenizer.encode(prompt, add_bos=add_bos), params).text

    # ----------------------------------------------------------------- utilities
    def embed(self, texts) -> torch.Tensor:
        texts = [texts] if isinstance(texts, str) else list(texts)
        return self.generator.embed([self.tokenizer.encode(t, add_bos=True) for t in texts]).cpu()

    def agent(self, tools: Optional[ToolRegistry] = None, max_steps: int = 6, params: Optional[SamplingParams] = None,
              **tool_kw) -> Agent:
        """An :class:`Agent` bound to this model; ``tool_kw`` go to :func:`default_tools`."""
        return Agent(self, tools if tools is not None else default_tools(**tool_kw),
                     system_prompt=self.system_prompt, max_steps=max_steps, params=params)

    def info(self) -> dict:
        from .config import humanize
        c = self.model.cfg
        n = self.model.num_parameters()
        return {"parameters": n, "parameters_h": humanize(n), "dim": c.dim, "layers": c.n_layers,
                "heads": c.n_heads, "kv_heads": c.n_kv_heads, "context": c.max_seq_len,
                "vocab": self.tokenizer.vocab_size, "moe": bool(c.moe_every),
                "vision": c.vision is not None, "audio": c.audio is not None,
                "device": str(next(self.model.parameters()).device)}
