"""Direct Preference Optimisation (Rafailov et al., 2023)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from ..model import Transformer, disable_lora, has_lora


def sequence_logps(model, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum of log-probabilities of the labelled (non -100) tokens, per sequence."""
    logits = model(input_ids=input_ids).logits[:, :-1].float()
    lab = labels[:, 1:]
    mask = lab != -100
    logp = torch.log_softmax(logits, dim=-1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1)


def _pad_cat(a: torch.Tensor, b: torch.Tensor, pad: int):
    L = max(a.shape[1], b.shape[1])
    pa = F.pad(a, (0, L - a.shape[1]), value=pad)
    pb = F.pad(b, (0, L - b.shape[1]), value=pad)
    return torch.cat([pa, pb], 0)


def make_dpo_loss_fn(beta: float = 0.1, label_smoothing: float = 0.0, ref_model: Optional[Transformer] = None):
    """Build a ``loss_fn`` for :class:`Trainer`.

    The reference policy is ``ref_model`` if given, otherwise the same network with its
    LoRA adapters switched off (no extra memory).  ``ref_model`` is frozen and kept in eval mode.
    """
    if ref_model is not None:
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
    state = {"moved": False}

    def loss_fn(trainer, batch):
        raw = trainer.raw_model
        if ref_model is None and not has_lora(raw):
            raise ValueError("DPO needs a reference model: pass ref_model=... or fine-tune with LoRA (--lora-r)")
        if ref_model is not None and not state["moved"]:
            ref_model.to(trainer.device)
            state["moved"] = True
        ids = _pad_cat(batch["chosen_ids"], batch["rejected_ids"], 0)
        lab = _pad_cat(batch["chosen_labels"], batch["rejected_labels"], -100)
        policy = sequence_logps(trainer.model, ids, lab)
        with torch.no_grad():
            if ref_model is not None:
                ref = sequence_logps(ref_model, ids, lab)
            else:
                with disable_lora(raw):
                    ref = sequence_logps(raw, ids, lab)
        pc, pr = policy.chunk(2)
        rc, rr = ref.chunk(2)
        margin = beta * ((pc - pr) - (rc - rr))
        loss = (-(1 - label_smoothing) * F.logsigmoid(margin) - label_smoothing * F.logsigmoid(-margin)).mean()
        metrics = {"reward_acc": float((margin > 0).float().mean()), "reward_margin": float(margin.mean().detach() / beta),
                   "chosen_logp": float(pc.mean().detach())}
        return loss, metrics

    return loss_fn
