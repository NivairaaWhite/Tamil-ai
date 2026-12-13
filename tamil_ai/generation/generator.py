"""Text generation engine: KV-cached decoding, streaming, batching, constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import torch

from .. import constants as C
from .constrained import JSONConstraint
from .sampling import SamplingParams, StopChecker, sample_next


@dataclass
class GenerationResult:
    token_ids: list[int]
    text: str                  # decoded, special tokens removed
    raw_text: str              # decoded with special tokens (for tool-call parsing)
    finish_reason: str         # "stop" | "length"
    prompt_tokens: int
    completion_tokens: int
    prompt_truncated: bool = False


@dataclass
class Delta:
    text: str
    token_id: Optional[int] = None
    finish_reason: Optional[str] = None


class Generator:
    def __init__(self, model, tokenizer, device=None):
        self.model = model.eval()
        self.tok = tokenizer
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.V = model.cfg.vocab_size
        self._json: dict[bool, JSONConstraint] = {}
        allowed = torch.ones(self.V, dtype=torch.bool)
        allowed[min(tokenizer.vocab_size, self.V):] = False   # padding rows of the embedding matrix
        for i in C.FORBIDDEN_OUTPUT_IDS:
            if i < self.V:
                allowed[i] = False
        self._allowed = allowed.to(self.device)

    # --------------------------------------------------------------- helpers
    def prompt_budget(self, max_new: int) -> int:
        """Most prompt tokens that still leave room for ``max_new`` generated ones in the context window."""
        limit = self.model.cfg.max_seq_len
        return max(1, limit - min(max_new, limit - 1))

    def _fit(self, prompt_ids: Sequence[int], max_new: int) -> tuple[list[int], bool]:
        limit = self.model.cfg.max_seq_len
        ids = list(prompt_ids)
        if not ids:
            ids = [C.BOS_ID]
        truncated = False
        keep = self.prompt_budget(max_new)
        if len(ids) > keep:
            ids, truncated = ids[-keep:], True
        return ids, truncated

    def _constraint(self) -> JSONConstraint:
        if True not in self._json:
            self._json[True] = JSONConstraint(self.tok, self.V, require_object=True)
        return self._json[True]

    def _rng(self, seed: Optional[int]) -> Optional[torch.Generator]:
        if seed is None:
            return None
        g = torch.Generator(device=self.device)
        g.manual_seed(int(seed))
        return g

    # ---------------------------------------------------------------- stream
    @torch.inference_mode()
    def stream(self, prompt_ids: Sequence[int], params: Optional[SamplingParams] = None,
               images: Optional[torch.Tensor] = None, audios=None) -> Iterator[Delta]:
        p = params or SamplingParams()
        cfg = self.model.cfg
        ids, truncated = self._fit(prompt_ids, p.max_new_tokens)
        max_new = min(p.max_new_tokens, cfg.max_seq_len - len(ids))
        if max_new <= 0:
            yield Delta("", None, "length")
            return

        dev = self.device
        cache = self.model.new_cache(1, len(ids) + max_new)
        out = self.model(input_ids=torch.tensor([ids], device=dev), cache=cache,
                         images=None if images is None else images.to(dev),
                         audios=None if audios is None else [a.to(dev) for a in audios],
                         last_only=True)
        logits = out.logits[:, -1]

        counts = None
        if p.uses_history:
            counts = torch.zeros(1, self.V, device=dev)
            counts[0].index_add_(0, torch.tensor(ids, device=dev), torch.ones(len(ids), device=dev))
        stop_ids = set(p.stop_token_ids if p.stop_token_ids is not None else C.DEFAULT_STOP_IDS)
        constraint = self._constraint() if p.json_mode else None
        cstate = constraint.initial() if constraint else None
        ws_run = 0
        gen = self._rng(p.seed)
        dec = self.tok.stream_decoder()
        stopper = StopChecker(p.stop)
        finish = "length"
        n_out = 0

        for step in range(max_new):
            allowed = self._allowed
            if constraint is not None:
                allowed = allowed & constraint.mask(cstate, ws_run).to(dev)
            if step < p.min_new_tokens:
                allowed = allowed.clone()
                for s in stop_ids:
                    allowed[s] = False
            lg = logits.float().masked_fill(~allowed, float("-inf"))
            if not bool(torch.isfinite(lg).any()):
                finish = "stop"
                break
            tok = int(sample_next(lg, counts, p, gen)[0])
            if tok in stop_ids:
                finish = "stop"
                break
            n_out += 1
            if constraint is not None:
                ws_run = constraint.next_ws_run(cstate, ws_run, tok)
                cstate = constraint.advance(cstate, tok)
            if counts is not None:
                counts[0, tok] += 1
            emit, done = stopper.feed(dec.push(tok))
            if done:
                yield Delta(emit, tok, "stop")
                return
            yield Delta(emit, tok)
            if step == max_new - 1:
                break
            logits = self.model(input_ids=torch.tensor([[tok]], device=dev), cache=cache, last_only=True).logits[:, -1]

        tail, _ = stopper.feed(dec.flush())
        yield Delta(tail + stopper.flush(), None, finish)

    # --------------------------------------------------------------- generate
    def generate(self, prompt_ids: Sequence[int], params: Optional[SamplingParams] = None,
                 images: Optional[torch.Tensor] = None, audios=None) -> GenerationResult:
        p = params or SamplingParams()
        ids, truncated = self._fit(prompt_ids, p.max_new_tokens)
        toks: list[int] = []
        pieces: list[str] = []
        finish = "length"
        for d in self.stream(prompt_ids, p, images=images, audios=audios):
            if d.token_id is not None:
                toks.append(d.token_id)
            if d.text:
                pieces.append(d.text)
            if d.finish_reason:
                finish = d.finish_reason
        return GenerationResult(
            token_ids=toks, text="".join(pieces), raw_text=self.tok.decode(toks, skip_special=False),
            finish_reason=finish, prompt_tokens=len(ids), completion_tokens=len(toks),
            prompt_truncated=truncated,
        )

    # ------------------------------------------------------------------ batch
    @torch.inference_mode()
    def generate_batch(self, prompts: Sequence[Sequence[int]],
                       params: Optional[SamplingParams] = None) -> list[GenerationResult]:
        """Generate for several prompts at once (left-padded).  Stop strings are
        applied after generation; JSON mode is only available in ``generate``."""
        p = params or SamplingParams()
        if p.json_mode:
            raise ValueError("json_mode is not supported in generate_batch; use generate()")
        cfg, dev = self.model.cfg, self.device
        fitted = [self._fit(x, p.max_new_tokens) for x in prompts]
        B = len(fitted)
        L = max(len(f[0]) for f in fitted)
        max_new = min(p.max_new_tokens, cfg.max_seq_len - L)
        if max_new <= 0:
            raise ValueError("longest prompt leaves no room to generate")
        inp = torch.full((B, L), C.PAD_ID, dtype=torch.long)
        att = torch.zeros(B, L, dtype=torch.long)
        for i, (ids, _) in enumerate(fitted):
            inp[i, L - len(ids):] = torch.tensor(ids)
            att[i, L - len(ids):] = 1
        inp, att = inp.to(dev), att.to(dev)

        cache = self.model.new_cache(B, L + max_new)
        logits = self.model(input_ids=inp, attention_mask=att, cache=cache, last_only=True).logits[:, -1]
        counts = None
        if p.uses_history:
            counts = torch.zeros(B, self.V, device=dev)
            counts.scatter_add_(1, inp, att.float())
            counts[:, C.PAD_ID] = 0
        stop_ids = torch.tensor(sorted(p.stop_token_ids if p.stop_token_ids is not None else C.DEFAULT_STOP_IDS),
                                device=dev)
        gen = self._rng(p.seed)
        out = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=dev)

        for step in range(max_new):
            allowed = self._allowed.unsqueeze(0).expand(B, -1)
            if step < p.min_new_tokens:
                allowed = allowed.clone()
                allowed[:, stop_ids] = False
            lg = logits.float().masked_fill(~allowed, float("-inf"))
            tok = sample_next(lg, counts, p, gen)
            tok = torch.where(done, torch.full_like(tok, C.PAD_ID), tok)
            hit_stop = torch.isin(tok, stop_ids) & ~done
            for i in range(B):
                if not bool(done[i]) and not bool(hit_stop[i]):
                    out[i].append(int(tok[i]))
            if counts is not None:
                counts[torch.arange(B, device=dev), tok] += (~done & ~hit_stop).float()
            done = done | hit_stop
            if bool(done.all()):
                break
            att = torch.cat([att, torch.ones(B, 1, dtype=torch.long, device=dev)], dim=1)
            logits = self.model(input_ids=tok.unsqueeze(1), attention_mask=att, cache=cache,
                                last_only=True).logits[:, -1]

        results = []
        for i, (ids, trunc) in enumerate(fitted):
            text = self.tok.decode(out[i])
            finish = "stop" if len(out[i]) < max_new else "length"
            cut = min((j for j in (text.find(s) for s in p.stop) if j >= 0), default=-1)
            if cut >= 0:
                text, finish = text[:cut], "stop"
            results.append(GenerationResult(out[i], text, self.tok.decode(out[i], skip_special=False), finish,
                                            len(ids), len(out[i]), trunc))
        return results

    # ------------------------------------------------------------- scoring
    @torch.inference_mode()
    def loglikelihood(self, context_ids: Sequence[int], continuation_ids: Sequence[int]) -> tuple[float, bool]:
        """Sum of log-probabilities of ``continuation_ids`` given ``context_ids`` and
        whether the continuation is also the greedy decoding."""
        ids = list(context_ids) + list(continuation_ids)
        ids = ids[-self.model.cfg.max_seq_len:]
        n_cont = min(len(continuation_ids), len(ids) - 1)
        x = torch.tensor([ids], device=self.device)
        logits = self.model(input_ids=x).logits[0, :-1].float()
        logp = torch.log_softmax(logits, dim=-1)
        tgt = x[0, 1:]
        sel = logp[-n_cont:].gather(-1, tgt[-n_cont:].unsqueeze(-1)).squeeze(-1)
        greedy = bool((logp[-n_cont:].argmax(-1) == tgt[-n_cont:]).all())
        return float(sel.sum()), greedy

    @torch.inference_mode()
    def embed(self, token_lists: Sequence[Sequence[int]]) -> torch.Tensor:
        """Mean-pooled, L2-normalised final hidden states, one row per input."""
        rows = []
        for ids in token_lists:
            ids = list(ids)[-self.model.cfg.max_seq_len:] or [C.BOS_ID]
            h = self.model(input_ids=torch.tensor([ids], device=self.device), return_hidden=True).hidden[0].float()
            v = h.mean(0)
            rows.append(v / v.norm().clamp(min=1e-8))
        return torch.stack(rows)
