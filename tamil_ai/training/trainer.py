"""One robust training loop for pretraining, SFT, LoRA and DPO.

Features: gradient accumulation, bf16/fp16 autocast, DDP via ``torchrun``, cosine/WSD
schedules, non-finite-gradient guard, validation with best-model export, atomic
checkpoints with exact resume, JSONL logging.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..model import Transformer, has_lora, lora_state_dict, load_lora_state_dict, merge_lora, save_pretrained
from .utils import (
    DistInfo,
    atomic_torch_save,
    build_optimizer,
    load_checkpoint,
    lr_at,
    reduce_mean,
    resolve_device,
    resolve_dtype,
    setup_distributed,
)


@dataclass
class TrainConfig:
    out_dir: str = "runs/tamil-ai"
    max_steps: int = 1000
    batch_size: int = 8            # micro-batch per process
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    schedule: str = "cosine"       # cosine | linear | wsd | constant
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_iters: int = 20
    save_interval: int = 500
    log_interval: int = 10
    dtype: str = "auto"            # auto | fp32 | bf16 | fp16
    compile: bool = False
    seed: int = 1337
    resume: bool = True
    device: str = "auto"
    max_nonfinite_steps: int = 5
    merge_lora_at_end: bool = True


def lm_loss_fn(trainer: "Trainer", batch: dict):
    out = trainer.model(**batch)
    metrics = {"lm_loss": float(out.lm_loss.detach())}
    if out.aux_loss is not None:
        metrics["moe_aux"] = float(out.aux_loss.detach())
    return out.loss, metrics


class Trainer:
    """``source.get_batch(split, step, rank, world, micro, batch_size, accum)`` supplies
    batches; ``loss_fn(trainer, batch) -> (loss, metrics)`` computes the objective."""

    def __init__(self, model: Transformer, cfg: TrainConfig, source, loss_fn: Callable = lm_loss_fn,
                 tokenizer=None, log: Optional[Callable[[str], None]] = None):
        self.cfg, self.source, self.loss_fn, self.tokenizer = cfg, source, loss_fn, tokenizer
        self.info: DistInfo = setup_distributed(cfg.device)
        self.device = resolve_device(cfg.device)
        if self.device.type == "cuda":
            self.device = torch.device("cuda", self.info.local_rank)
        self.amp_dtype = resolve_dtype(cfg.dtype, self.device)
        self.raw_model = model.to(self.device)
        self.log = log or (print if self.info.is_main else (lambda *_: None))

        self.optimizer = build_optimizer(self.raw_model, cfg.lr, cfg.weight_decay, cfg.betas)
        self.scaler = torch.amp.GradScaler("cuda") if self.amp_dtype == torch.float16 and self.device.type == "cuda" else None
        self.step = 0
        self.best_val = float("inf")
        self.tokens_seen = 0
        self._has_val: Optional[bool] = None
        os.makedirs(cfg.out_dir, exist_ok=True)
        self._ckpt_path = os.path.join(cfg.out_dir, "checkpoint.pt")
        if cfg.resume and os.path.isfile(self._ckpt_path):
            self._resume()

        fwd = self.raw_model
        if cfg.compile:
            try:
                fwd = torch.compile(fwd)
            except Exception as e:  # pragma: no cover - platform dependent
                self.log(f"torch.compile unavailable ({e}); continuing eagerly")
        if self.info.distributed:
            mc = self.raw_model.cfg
            fwd = DDP(fwd, device_ids=[self.info.local_rank] if self.device.type == "cuda" else None,
                      find_unused_parameters=bool(mc.moe_every or mc.vision or mc.audio))
        self.model = fwd

    # ------------------------------------------------------------ checkpointing
    def _resume(self) -> None:
        ck = load_checkpoint(self._ckpt_path)
        if ck.get("lora"):
            load_lora_state_dict(self.raw_model, ck["model"])
        else:
            self.raw_model.load_state_dict(ck["model"], strict=True)
        self.optimizer.load_state_dict(ck["optimizer"])
        if self.scaler is not None and ck.get("scaler"):
            self.scaler.load_state_dict(ck["scaler"])
        self.step, self.best_val, self.tokens_seen = ck["step"], ck["best_val"], ck.get("tokens_seen", 0)
        self.log(f"resumed from {self._ckpt_path} at step {self.step}")

    def _save(self, final: bool = False) -> None:
        if not self.info.is_main:
            return
        lora = has_lora(self.raw_model)
        state = lora_state_dict(self.raw_model) if lora else {k: v.detach().cpu() for k, v in self.raw_model.state_dict().items()}
        atomic_torch_save({"model": state, "lora": lora, "optimizer": self.optimizer.state_dict(),
                           "scaler": self.scaler.state_dict() if self.scaler else None, "step": self.step,
                           "best_val": self.best_val, "tokens_seen": self.tokens_seen,
                           "train_config": asdict(self.cfg)}, self._ckpt_path)
        if lora:
            from safetensors.torch import save_file
            d = os.path.join(self.cfg.out_dir, "adapter")
            os.makedirs(d, exist_ok=True)
            save_file({k: v.contiguous() for k, v in lora_state_dict(self.raw_model).items()},
                      os.path.join(d, "adapter.safetensors"))
        else:
            save_pretrained(self.raw_model, os.path.join(self.cfg.out_dir, "model"), self.tokenizer)

    def _log_json(self, rec: dict) -> None:
        if self.info.is_main:
            with open(os.path.join(self.cfg.out_dir, "train_log.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    # --------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self) -> Optional[float]:
        if self._has_val is None:
            self._has_val = self._source_has_val()
            if not self._has_val:
                self.log("no usable validation data (missing, or shorter than the sequence length): "
                         "skipping validation and best-model tracking")
        if not self._has_val:
            return None
        self.raw_model.eval()
        losses = []
        for i in range(self.cfg.eval_iters):
            batch = self._to_device(self.source.get_batch("val", i, self.info.rank, self.info.world, 0,
                                                          self.cfg.batch_size, 1))
            with self._autocast():
                loss, _ = self.loss_fn(self, batch)
            losses.append(float(loss))
        self.raw_model.train()
        return reduce_mean(sum(losses) / len(losses), self.device, self.info)

    def _source_has_val(self) -> bool:
        try:
            self.source.get_batch("val", 0, 0, 1, 0, 1, 1)
            return True
        except (ValueError, FileNotFoundError, AttributeError):
            return False

    def _autocast(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _to_device(self, batch: dict) -> dict:
        return {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    # ------------------------------------------------------------------- train
    def train(self, until: Optional[int] = None) -> dict:
        """Train to ``cfg.max_steps`` (or pause at ``until``; the LR schedule still spans
        ``max_steps``, so a paused run resumes exactly where it left off)."""
        cfg = self.cfg
        stop = min(until, cfg.max_steps) if until else cfg.max_steps
        torch.manual_seed(cfg.seed + self.info.rank)
        self.raw_model.train()
        n_params = self.raw_model.num_parameters()
        n_train = self.raw_model.num_parameters(trainable_only=True)
        self.log(f"training {n_train:,}/{n_params:,} params on {self.device} "
                 f"(amp={self.amp_dtype}, world={self.info.world}, step {self.step}/{cfg.max_steps})")
        params = [p for p in self.raw_model.parameters() if p.requires_grad]
        nonfinite, last_val, t0, last_t, last = 0, None, time.time(), time.time(), {}

        while self.step < stop:
            lr = lr_at(self.step, cfg.lr, cfg.min_lr_ratio, cfg.warmup_steps, cfg.max_steps, cfg.schedule)
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            self.optimizer.zero_grad(set_to_none=True)
            total, agg, n_tok = 0.0, {}, 0
            for micro in range(cfg.grad_accum):
                batch = self._to_device(self.source.get_batch("train", self.step, self.info.rank, self.info.world,
                                                              micro, cfg.batch_size, cfg.grad_accum))
                sync = self.info.distributed and micro < cfg.grad_accum - 1
                with (self.model.no_sync() if sync else nullcontext()):
                    with self._autocast():
                        loss, metrics = self.loss_fn(self, batch)
                    scaled = loss / cfg.grad_accum
                    (self.scaler.scale(scaled) if self.scaler else scaled).backward()
                total += float(loss.detach()) / cfg.grad_accum
                for k, v in metrics.items():
                    agg[k] = agg.get(k, 0.0) + v / cfg.grad_accum
                ids = batch.get("input_ids", batch.get("chosen_ids"))
                n_tok += int(ids.numel()) if ids is not None else 0

            if self.scaler:
                self.scaler.unscale_(self.optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else 1e9))
            if gnorm != gnorm or gnorm in (float("inf"), float("-inf")):
                nonfinite += 1
                self.log(f"step {self.step}: non-finite gradient (loss={total}); skipping update "
                         f"[{nonfinite}/{cfg.max_nonfinite_steps}]")
                if nonfinite >= cfg.max_nonfinite_steps:
                    raise FloatingPointError(
                        f"training diverged: {nonfinite} non-finite steps (last at step {self.step}); "
                        f"the last good checkpoint is in {cfg.out_dir}. Lower --lr or enable grad clipping.")
                if self.scaler:
                    self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            else:
                nonfinite = 0
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

            self.step += 1
            self.tokens_seen += n_tok * self.info.world
            last = {"step": self.step, "loss": reduce_mean(total, self.device, self.info), "lr": lr,
                    "grad_norm": gnorm, **{k: reduce_mean(v, self.device, self.info) for k, v in agg.items()}}

            if self.step % cfg.log_interval == 0 or self.step == cfg.max_steps:
                now = time.time()
                last["tokens_per_s"] = n_tok * self.info.world * cfg.log_interval / max(now - last_t, 1e-9)
                last_t = now
                self.log(f"step {self.step:>6}/{cfg.max_steps} loss {last['loss']:.4f} lr {lr:.2e} "
                         f"gnorm {gnorm:.2f} {last['tokens_per_s']:.0f} tok/s")
                self._log_json(dict(last))
            if cfg.eval_interval and (self.step % cfg.eval_interval == 0 or self.step == cfg.max_steps):
                val = self.evaluate()
                if val is not None:
                    last_val = val
                    self.log(f"step {self.step:>6} val_loss {val:.4f}")
                    self._log_json({"step": self.step, "val_loss": val})
                    if val < self.best_val:
                        self.best_val = val
                        if self.info.is_main and not has_lora(self.raw_model):
                            save_pretrained(self.raw_model, os.path.join(cfg.out_dir, "best"), self.tokenizer)
            if cfg.save_interval and self.step % cfg.save_interval == 0:
                self._save()
            if self.info.distributed:
                dist.barrier()

        self._save(final=True)
        if self.step >= cfg.max_steps and has_lora(self.raw_model) and cfg.merge_lora_at_end and self.info.is_main:
            merge_lora(self.raw_model)
            save_pretrained(self.raw_model, os.path.join(cfg.out_dir, "model"), self.tokenizer)
            self.log(f"merged LoRA adapters into the base weights -> {cfg.out_dir}/model")
        return {"steps": self.step, "final_loss": last.get("loss"), "val_loss": last_val,
                "best_val": None if self.best_val == float("inf") else self.best_val,
                "tokens_seen": self.tokens_seen, "seconds": time.time() - t0}
