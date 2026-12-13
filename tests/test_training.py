import copy
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import seed_texts
from tamil_ai import constants as C
from tamil_ai.config import get_preset
from tamil_ai.data import (
    PreferenceData,
    SFTData,
    iter_documents,
    load_jsonl,
    open_split,
    prepare_pretraining_data,
    seed_path,
    tokenize_chat_records,
)
from tamil_ai.data.memmap import MemmapTokens
from tamil_ai.model import Transformer, apply_lora, has_lora, load_pretrained, merge_lora
from tamil_ai.training import PretrainSource, TrainConfig, Trainer, lm_loss_fn, lr_at, make_dpo_loss_fn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def corpus_files(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir(exist_ok=True)
    for i, t in enumerate(seed_texts()):
        (d / f"{i:02d}.txt").write_text(t, encoding="utf-8")
    return str(d)


@pytest.fixture()
def pre_data(tmp_path, tok):
    out = str(tmp_path / "data")
    prepare_pretraining_data([corpus_files(tmp_path)], tok, out, val_fraction=0.1, min_val_tokens=300)
    tok.save(out)
    return out


def tiny(tok, seed=0, **kw):
    torch.manual_seed(seed)
    return Transformer(get_preset("tiny", tok.vocab_size, **kw))


def tcfg(out, **kw):
    base = dict(out_dir=str(out), max_steps=8, batch_size=4, lr=3e-3, warmup_steps=2, eval_interval=0,
                save_interval=0, log_interval=100, device="cpu", resume=False)
    base.update(kw)
    return TrainConfig(**base)


def quiet(*_):
    pass


# ------------------------------------------------------------------------- data
def test_lr_schedules():
    kw = dict(lr=1.0, min_lr_ratio=0.1, warmup=10, max_steps=110)
    assert lr_at(0, **kw) == pytest.approx(0.1) and lr_at(9, **kw) == pytest.approx(1.0)
    assert lr_at(10, **kw) == pytest.approx(1.0) and lr_at(110, **kw) == pytest.approx(0.1)
    assert 0.1 < lr_at(60, **kw) < 1.0
    assert lr_at(50, schedule="constant", **kw) == 1.0
    # WSD: stable until 80% of the post-warmup steps, then linear decay (progress 0.9 -> halfway down)
    assert lr_at(70, schedule="wsd", **kw) == 1.0
    assert lr_at(100, schedule="wsd", **kw) == pytest.approx(0.55)
    assert lr_at(110, schedule="wsd", **kw) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        lr_at(50, schedule="nope", **kw)


def test_prepare_data_roundtrip_and_split(pre_data, tok):
    meta = json.load(open(os.path.join(pre_data, "meta.json")))
    tr, va = open_split(pre_data, "train"), open_split(pre_data, "val")
    assert len(tr) == meta["train_tokens"] and len(va) == meta["val_tokens"] > 0
    assert meta["vocab_size"] == tok.vocab_size and meta["dtype"] == "uint16"
    assert int(np.max(tr.data)) < tok.vocab_size and int((np.array(tr.data) == C.EOS_ID).sum()) > 0
    # documents are stripped by iter_documents and each ends with one <|eos|>
    total = sum(len(tok.encode(t.strip())) + 1 for t in seed_texts() if t.strip())
    assert meta["train_tokens"] + meta["val_tokens"] == total


def test_validation_never_starves_on_tiny_corpus(tmp_path, tok):
    """Regression: a flat val fraction on a small corpus used to leave validation empty."""
    import warnings

    # Larger single document: the requested amount is held out, silently.
    big = tmp_path / "big.txt"
    big.write_text(" ".join(seed_texts()), encoding="utf-8")
    total = len(tok.encode(big.read_text(encoding="utf-8").strip())) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        meta = prepare_pretraining_data([str(big)], tok, str(tmp_path / "d1"), val_fraction=0.01, min_val_tokens=200)
    assert meta["val_tokens"] == 200 and meta["tail_moved_to_val"] == 200
    assert meta["train_tokens"] + meta["val_tokens"] == total

    # Tiny single document: capped at 20% of the stream, and the shortfall is reported.
    small = tmp_path / "small.txt"
    small.write_text(" ".join(seed_texts()[:6]), encoding="utf-8")
    total = len(tok.encode(small.read_text(encoding="utf-8").strip())) + 1
    with pytest.warns(UserWarning, match="validation tokens"):
        meta = prepare_pretraining_data([str(small)], tok, str(tmp_path / "d2"), val_fraction=0.01, min_val_tokens=200)
    assert 0 < meta["val_tokens"] <= total // 5 and meta["val_tokens"] < 200
    assert meta["train_tokens"] + meta["val_tokens"] == total

    # A log callback receives the warning instead of the warnings module.
    messages = []
    prepare_pretraining_data([str(small)], tok, str(tmp_path / "d3"), val_fraction=0.01, min_val_tokens=200, log=messages.append)
    assert any("validation" in m and "warning" in m for m in messages)


def test_hash_split_is_stable(tmp_path, tok):
    a = prepare_pretraining_data([corpus_files(tmp_path)], tok, str(tmp_path / "a"), val_fraction=0.3, min_val_tokens=0)
    b = prepare_pretraining_data([corpus_files(tmp_path)], tok, str(tmp_path / "b"), val_fraction=0.3, min_val_tokens=0)
    assert a == b


def test_too_small_corpus_gives_actionable_error(tmp_path):
    p = tmp_path / "t.bin"
    np.arange(10, dtype=np.uint16).tofile(p)
    with pytest.raises(ValueError, match="seq_len"):
        MemmapTokens(str(p), "uint16").sample(2, 64, np.random.default_rng(0))


def test_iter_documents_formats_and_errors(tmp_path):
    (tmp_path / "a.txt").write_text("one\n\ntwo", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text('{"text": "x"}\n{"other": 1}\n\n{"text": "y"}\n', encoding="utf-8")
    assert list(iter_documents([str(tmp_path / "a.txt")])) == ["one\n\ntwo"]
    assert list(iter_documents([str(tmp_path / "a.txt")], split_paragraphs=True)) == ["one", "two"]
    assert list(iter_documents([str(tmp_path / "b.jsonl")])) == ["x", "y"]
    (tmp_path / "bad.jsonl").write_text('{"text": "x"}\n{oops\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        list(iter_documents([str(tmp_path / "bad.jsonl")]))
    with pytest.raises(FileNotFoundError):
        list(iter_documents([str(tmp_path / "missing")]))


def test_pretrain_batches_are_deterministic_and_rank_distinct(pre_data):
    src = PretrainSource(pre_data, seq_len=16)
    a = src.get_batch("train", 3, 0, 2, 0, 4)["input_ids"]
    b = src.get_batch("train", 3, 0, 2, 0, 4)["input_ids"]
    c = src.get_batch("train", 3, 1, 2, 0, 4)["input_ids"]
    d = src.get_batch("train", 4, 0, 2, 0, 4)["input_ids"]
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, d)


def test_sft_masking_and_epoch_coverage(tok):
    recs = load_jsonl(seed_path("sft_seed.jsonl"))
    ex, dropped = tokenize_chat_records(recs, tok, max_len=1024)
    assert len(ex) == len(recs) and dropped == 0
    ids, labels = ex[0]
    trained = [i for i, l in zip(ids, labels) if l != -100]
    assert trained[-1] == C.END_ID and tok.decode(trained).strip() == recs[0]["messages"][1]["content"]
    # tool example: tool calls are trained, tool output and tools prompt are not
    tool_ids, tool_labels = next(e for e, r in zip(ex, recs) if "tools" in r)
    t = [i for i, l in zip(tool_ids, tool_labels) if l != -100]
    assert C.TOOL_CALL_ID in t and C.TOOL_CALL_END_ID in t
    # epoch coverage: every example seen exactly once per epoch
    data = SFTData(ex, val_fraction=0.0)
    seen = []
    n = len(data.train)
    for step in range(math.ceil(n / 2)):
        b = data.get_batch("train", step, 0, 1, 0, 2)
        seen += [tuple(r[:8].tolist()) for r in b["input_ids"]]
    first_epoch = seen[:n]
    assert len(set(first_epoch)) == len({tuple(e[0][:8]) for e in data.train})
    assert torch.equal(data.get_batch("train", 2, 0, 1, 0, 2)["input_ids"], data.get_batch("train", 2, 0, 1, 0, 2)["input_ids"])


def test_overlong_sft_examples_are_dropped_not_truncated(tok):
    """Regression: right-truncation used to cut tool-call examples before <|/tool_call|> and <|end|>."""
    recs = load_jsonl(seed_path("sft_seed.jsonl"))
    full, _ = tokenize_chat_records(recs, tok, max_len=4096)
    longest = max(len(e[0]) for e in full)
    ex, dropped = tokenize_chat_records(recs, tok, max_len=longest - 1)
    assert dropped >= 1 and len(ex) == len(recs) - dropped
    assert all(len(e[0]) <= longest - 1 for e in ex)
    for ids, labels in ex:                       # every kept example is a complete conversation
        trained = [i for i, l in zip(ids, labels) if l != -100]
        assert trained[-1] == C.END_ID
        assert trained.count(C.TOOL_CALL_ID) == trained.count(C.TOOL_CALL_END_ID)
    cut, dropped2 = tokenize_chat_records(recs, tok, max_len=longest - 1, truncate=True)
    assert dropped2 == 0 and len(cut) == len(recs) and max(len(e[0]) for e in cut) == longest - 1


def test_sft_drops_unusable_records(tok):
    ex, dropped = tokenize_chat_records([{"messages": [{"role": "user", "content": "hi"}]}, {"foo": 1}], tok, 64)
    assert ex == [] and dropped == 2
    with pytest.raises(ValueError):
        SFTData([])


# ---------------------------------------------------------------------- trainer
def test_pretraining_reduces_loss_and_writes_deployable_model(tmp_path, tok, pre_data):
    out = tmp_path / "run"
    cfg = tcfg(out, max_steps=60, eval_interval=30, eval_iters=3, save_interval=30, log_interval=20)
    tr = Trainer(tiny(tok), cfg, PretrainSource(pre_data, 32), tokenizer=tok, log=quiet)
    first = float(tr.loss_fn(tr, tr._to_device(tr.source.get_batch("train", 0, 0, 1, 0, 4)))[0])
    summary = tr.train()
    assert summary["steps"] == 60 and summary["final_loss"] < first - 1.0
    assert summary["val_loss"] is not None and summary["best_val"] <= summary["val_loss"] + 1e-9
    for p in ("model/model.safetensors", "model/tokenizer.json", "best/model.safetensors", "checkpoint.pt", "train_log.jsonl"):
        assert (out / p).exists(), p
    m = load_pretrained(str(out / "model"))
    x = torch.tensor([tok.encode("வணக்கம்")])
    with torch.no_grad():
        assert torch.allclose(m(input_ids=x).logits, tr.raw_model.eval()(input_ids=x).logits, atol=1e-5)
    rows = [json.loads(l) for l in open(out / "train_log.jsonl")]
    assert any("val_loss" in r for r in rows) and any("loss" in r for r in rows)


def test_resume_is_exact(tmp_path, tok, pre_data):
    src = lambda: PretrainSource(pre_data, 32)  # noqa: E731
    a = Trainer(tiny(tok), tcfg(tmp_path / "a"), src(), log=quiet)
    a.train()
    b1 = Trainer(tiny(tok), tcfg(tmp_path / "b", resume=True), src(), log=quiet)
    b1.train(until=4)
    assert b1.step == 4
    b2 = Trainer(tiny(tok, seed=99), tcfg(tmp_path / "b", resume=True), src(), log=quiet)   # different init, resumed
    assert b2.step == 4
    b2.train()
    for (n, pa), (_, pb) in zip(a.raw_model.named_parameters(), b2.raw_model.named_parameters()):
        assert torch.allclose(pa, pb, atol=1e-6), n


class FixedSource:
    def __init__(self, rows):
        self.rows = rows

    def get_batch(self, split, step, rank, world, micro, batch_size, accum=1):
        base = step * batch_size * accum + micro * batch_size
        x = self.rows[base: base + batch_size]
        return {"input_ids": x, "labels": x.clone()}


def test_gradient_accumulation_matches_large_batch(tmp_path, tok):
    rows = torch.randint(40, 300, (8, 24))
    a = Trainer(tiny(tok), tcfg(tmp_path / "a", max_steps=1, batch_size=4, grad_accum=1, warmup_steps=0), FixedSource(rows), log=quiet)
    b = Trainer(tiny(tok), tcfg(tmp_path / "b", max_steps=1, batch_size=2, grad_accum=2, warmup_steps=0), FixedSource(rows), log=quiet)
    a.train(); b.train()
    for (n, pa), (_, pb) in zip(a.raw_model.named_parameters(), b.raw_model.named_parameters()):
        assert torch.allclose(pa, pb, atol=2e-5), n


def test_nonfinite_gradients_are_skipped_then_abort(tmp_path, tok, pre_data):
    def nan_loss(trainer, batch):
        loss, m = lm_loss_fn(trainer, batch)
        return loss * float("nan"), m

    model = tiny(tok)
    before = {n: p.clone() for n, p in model.named_parameters()}
    tr = Trainer(model, tcfg(tmp_path / "n", max_nonfinite_steps=3), PretrainSource(pre_data, 32), loss_fn=nan_loss, log=quiet)
    with pytest.raises(FloatingPointError, match="diverged"):
        tr.train()
    for n, p in tr.raw_model.named_parameters():
        assert torch.equal(p, before[n]), "weights must not change on non-finite steps"


def test_sft_learns_assistant_replies(tmp_path, tok):
    recs = load_jsonl(seed_path("sft_seed.jsonl"))
    ex, dropped = tokenize_chat_records(recs, tok, max_len=640)
    assert len(ex) >= 15
    data = SFTData(ex, val_fraction=0.1)
    model = Transformer(get_preset("tiny", tok.vocab_size, max_seq_len=640))
    tr = Trainer(model, tcfg(tmp_path / "s", max_steps=80, batch_size=4, lr=3e-3, eval_interval=40, eval_iters=2),
                 data, tokenizer=tok, log=quiet)
    first = float(tr.loss_fn(tr, tr._to_device(data.get_batch("train", 0, 0, 1, 0, 4)))[0])
    s = tr.train()
    assert s["final_loss"] < first - 1.0 and s["val_loss"] is not None


def test_lora_training_freezes_base_and_merges(tmp_path, tok, pre_data):
    model = tiny(tok)
    snapshot = {n: p.clone() for n, p in model.named_parameters()}
    apply_lora(model, r=4, alpha=8)
    cfg = tcfg(tmp_path / "l", max_steps=10, lr=5e-3, merge_lora_at_end=False)
    tr = Trainer(model, cfg, PretrainSource(pre_data, 32), tokenizer=tok, log=quiet)
    tr.train()
    assert (tmp_path / "l" / "adapter" / "adapter.safetensors").exists()
    for n, p in tr.raw_model.named_parameters():
        base_name = n.replace(".base", "")
        if "lora_" not in n:
            assert torch.equal(p, snapshot[base_name]), f"{n} changed"
    assert any(float(p.abs().sum()) > 0 for n, p in tr.raw_model.named_parameters() if "lora_B" in n)
    # merged final model
    model2 = tiny(tok)
    apply_lora(model2, r=4, alpha=8)
    tr2 = Trainer(model2, tcfg(tmp_path / "l2", max_steps=4, merge_lora_at_end=True), PretrainSource(pre_data, 32), tokenizer=tok, log=quiet)
    tr2.train()
    assert not has_lora(tr2.raw_model) and (tmp_path / "l2" / "model" / "model.safetensors").exists()
    load_pretrained(str(tmp_path / "l2" / "model"))


# -------------------------------------------------------------------------- DPO
def pref_records():
    good = ["வணக்கம்! நான் உங்களுக்கு உதவ முடியும்.", "Happy to help with that.", "நன்றி, மீண்டும் சந்திப்போம்.", "Sure, here you go."]
    bad = ["zzzz zzzz zzzz", "...", "qqqq qqqq", "!!!! ????"]
    prompts = ["வணக்கம்", "Can you help me?", "நன்றி", "Give me an example."]
    return [{"prompt": p, "chosen": g, "rejected": b} for p, g, b in zip(prompts * 3, good * 3, bad * 3)]


@pytest.mark.parametrize("use_lora", [True, False])
def test_dpo_starts_at_ln2_and_learns_preferences(tmp_path, tok, use_lora):
    data = PreferenceData(pref_records(), tok, max_len=200)
    model = tiny(tok)
    ref = None
    if use_lora:
        apply_lora(model, r=8, alpha=16)
    else:
        ref = copy.deepcopy(model)
    loss_fn = make_dpo_loss_fn(beta=0.5, ref_model=ref)
    tr = Trainer(model, tcfg(tmp_path / "d", max_steps=40, batch_size=4, lr=4e-3, warmup_steps=0, merge_lora_at_end=False),
                 data, loss_fn=loss_fn, tokenizer=tok, log=quiet)
    batch = tr._to_device(data.get_batch("train", 0, 0, 1, 0, 4))
    loss0, _ = loss_fn(tr, batch)
    assert float(loss0) == pytest.approx(math.log(2), abs=1e-4)      # policy == reference
    tr.train()
    loss1, metrics = loss_fn(tr, batch)
    assert float(loss1) < 0.4 and metrics["reward_acc"] == 1.0


def test_dpo_without_reference_or_lora_is_an_error(tmp_path, tok):
    data = PreferenceData(pref_records(), tok, max_len=200)
    tr = Trainer(tiny(tok), tcfg(tmp_path / "e"), data, loss_fn=make_dpo_loss_fn(), log=quiet)
    with pytest.raises(ValueError, match="reference"):
        tr.train()


# -------------------------------------------------------------------------- DDP
@pytest.mark.parametrize("variant", ["dense", "moe", "mm"])
def test_ddp_two_processes_stay_in_sync(tmp_path, tok, pre_data, variant):
    out = tmp_path / f"ddp_{variant}"
    out.mkdir()
    from PIL import Image
    Image.new("RGB", (32, 32), (220, 30, 30)).save(out / "red.png")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": ROOT}
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
         os.path.join(ROOT, "tests", "ddp_worker.py"), pre_data, str(out), variant, str(out)],
        capture_output=True, text=True, timeout=420, env=env, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-2500:]
    r0, r1 = (open(out / f"rank{r}.txt").read().split() for r in (0, 1))
    assert r0[0] == r1[0], "ranks diverged: DDP did not synchronise gradients"
    assert r0[2] == "2" and math.isfinite(float(r0[1]))
    assert (out / "model" / "model.safetensors").exists()
