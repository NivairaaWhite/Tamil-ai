"""Command-line interface: the real pipeline, run in-process with captured output."""

import contextlib
import io
import json
import math
import os

import pytest

from tamil_ai.cli import build_parser, main
from tamil_ai.data import seed_path


def run(*argv):
    """-> (exit_code, stdout, stderr).  SystemExit is returned as its code, tracebacks propagate."""
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main([str(a) for a in argv])
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def last_json(stdout: str):
    return json.loads([ln for ln in stdout.strip().splitlines() if ln.startswith("{")][-1])


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """tokenizer -> init -> prepare -> pretrain, each through the CLI, on the bundled seed text."""
    root = tmp_path_factory.mktemp("cli")
    corpus = root / "corpus.txt"
    corpus.write_text("\n\n".join(open(seed_path(n), encoding="utf-8").read()
                                  for n in ("tamil_seed.txt", "english_seed.txt")), encoding="utf-8")
    p = {"root": root, "corpus": corpus, "tok": root / "tok", "model": root / "model", "data": root / "data",
         "trained": root / "train"}
    steps = {}
    steps["tokenizer"] = run("tokenizer", "--input", corpus, "--out", p["tok"], "--vocab-size", 500)
    steps["init"] = run("init", "--tokenizer", p["tok"], "--size", "tiny", "--out", p["model"], "--max-seq-len", 128)
    steps["prepare"] = run("prepare", "--tokenizer", p["tok"], "--input", corpus, "--out", p["data"],
                           "--split-paragraphs", "--min-val-tokens", 256)
    steps["train"] = run("train", "--mode", "pretrain", "--model", p["model"], "--data", p["data"], "--out", p["trained"],
                         "--steps", 4, "--batch-size", 2, "--seq-len", 64, "--warmup", 1, "--eval-interval", 2,
                         "--eval-iters", 2, "--save-interval", 4, "--log-interval", 1, "--device", "cpu",
                         "--dtype", "fp32")
    p["steps"] = steps
    return p


def test_every_pipeline_stage_succeeds_and_leaves_its_artifacts(pipeline):
    for name, (code, _, err) in pipeline["steps"].items():
        assert code == 0, f"{name} failed: {err}"
    assert (pipeline["tok"] / "tokenizer.json").is_file()
    for f in ("config.json", "model.safetensors", "tokenizer.json"):
        assert (pipeline["model"] / f).is_file(), f
    for f in ("train.bin", "val.bin", "meta.json"):
        assert (pipeline["data"] / f).is_file(), f
    assert (pipeline["trained"] / "model" / "model.safetensors").is_file()


def test_init_reports_the_real_parameter_count_including_encoders(pipeline, tmp_path):
    """Regression: `init --multimodal` used to print the decoder-only estimate (about half the real size)."""
    from tamil_ai.config import humanize
    from tamil_ai.model import load_pretrained
    code, out, _ = run("init", "--tokenizer", pipeline["tok"], "--size", "tiny", "--out", tmp_path, "--multimodal")
    real = load_pretrained(str(tmp_path)).num_parameters()
    assert code == 0 and f"{humanize(real)} parameters" in out and "encoders" in out
    plain = run("init", "--tokenizer", pipeline["tok"], "--size", "tiny", "--out", tmp_path / "p")[1]
    assert "encoders" not in plain


def test_prepare_reports_its_counts(pipeline):
    meta = last_json(pipeline["steps"]["prepare"][1])
    assert meta["train_tokens"] > 0 and meta["val_tokens"] > 0


def test_training_summary_has_a_finite_loss(pipeline):
    summary = last_json(pipeline["steps"]["train"][1])
    losses = [v for k, v in summary.items() if "loss" in k and isinstance(v, (int, float))]
    assert losses and all(math.isfinite(v) for v in losses), summary


def test_info_prints_model_details_as_json(pipeline):
    code, out, _ = run("info", "--model", pipeline["trained"] / "model", "--device", "cpu")
    info = json.loads(out)
    assert code == 0 and info["parameters"] > 0 and info["device"] == "cpu" and info["context"] == 128
    assert "decoder_parameters_h" in info


def test_eval_reports_loss_and_matching_perplexity(pipeline):
    code, out, _ = run("eval", "--model", pipeline["trained"] / "model", "--data", pipeline["data"], "--iters", 3,
                       "--batch-size", 2, "--seq-len", 64, "--device", "cpu")
    r = last_json(out)
    assert code == 0 and r["split"] == "val" and r["batches"] == 3
    assert r["perplexity"] == pytest.approx(math.exp(r["loss"]), rel=1e-2)


def test_eval_of_a_missing_split_is_a_clean_error(pipeline):
    code, _, err = run("eval", "--model", pipeline["trained"] / "model", "--data", pipeline["data"],
                       "--split", "nope", "--device", "cpu")
    assert code == 2 and err.startswith("error:") and "Traceback" not in err


def test_generate_is_deterministic_with_a_seed_and_supports_chat_mode(pipeline):
    args = ("generate", "வணக்கம்", "--model", pipeline["trained"] / "model", "--device", "cpu",
            "--max-new-tokens", 8, "--seed", 3)
    a, b = run(*args), run(*args)
    assert a[0] == 0 and a[1] == b[1] and a[1].strip()
    assert run(*args, "--chat", "--temperature", 0)[0] == 0


def test_chat_loop_handles_reset_blank_lines_and_exit(pipeline, monkeypatch):
    script = iter(["வணக்கம்", "", "/reset", "hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *_: next(script))
    code, out, _ = run("chat", "--model", pipeline["trained"] / "model", "--device", "cpu", "--max-new-tokens", 6)
    assert code == 0 and out.count("ai> ") == 2 and "(chat cleared)" in out
    assert next(script, None) is None, "the loop stopped before consuming all input"


def test_chat_loop_ends_cleanly_on_eof(pipeline, monkeypatch):
    def eof(*_):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    assert run("chat", "--model", pipeline["trained"] / "model", "--device", "cpu")[0] == 0


def test_sft_through_the_cli_keeps_examples_and_writes_a_model(pipeline, tmp_path):
    big = tmp_path / "big"
    assert run("init", "--tokenizer", pipeline["tok"], "--size", "tiny", "--out", big, "--max-seq-len", 640)[0] == 0
    code, out, err = run("train", "--mode", "sft", "--model", big, "--data", seed_path("sft_seed.jsonl"),
                         "--out", tmp_path / "sft", "--steps", 3, "--batch-size", 2, "--seq-len", 640, "--warmup", 1,
                         "--eval-interval", 3, "--eval-iters", 1, "--save-interval", 3, "--device", "cpu",
                         "--dtype", "fp32", "--val-fraction", 0.2)
    assert code == 0, err
    assert " examples (" in out and "skipped" in out
    assert (tmp_path / "sft" / "model" / "model.safetensors").is_file()


def test_lora_sft_through_the_cli_ends_with_a_merged_deployable_model(pipeline, tmp_path):
    from tamil_ai.model import has_lora, load_pretrained
    base = tmp_path / "base"
    assert run("init", "--tokenizer", pipeline["tok"], "--size", "tiny", "--out", base, "--max-seq-len", 640)[0] == 0
    code, out, err = run("train", "--mode", "sft", "--model", base, "--data", seed_path("sft_seed.jsonl"),
                         "--out", tmp_path / "lora", "--steps", 3, "--batch-size", 2, "--seq-len", 640, "--warmup", 1,
                         "--eval-interval", 3, "--eval-iters", 1, "--save-interval", 3, "--device", "cpu",
                         "--dtype", "fp32", "--lora-r", 4, "--val-fraction", 0.2)
    assert code == 0, err
    assert "LoRA rank 4" in out
    merged = load_pretrained(str(tmp_path / "lora" / "model"))
    assert not has_lora(merged) and not any("lora" in k for k in merged.state_dict()), "adapters must be folded in"
    assert (tmp_path / "lora" / "adapter" / "adapter.safetensors").is_file()


# ---------------------------------------------------------------- failure modes
@pytest.mark.parametrize("argv", [
    ("info", "--model", "/definitely/not/here"),
    ("generate", "hi", "--model", "/definitely/not/here"),
    ("init", "--tokenizer", "/definitely/not/here", "--out", "x"),
    ("prepare", "--tokenizer", "/definitely/not/here", "--input", "x", "--out", "y"),
])
def test_missing_paths_give_a_one_line_error_not_a_traceback(argv):
    code, _, err = run(*argv)
    assert code == 2 and err.startswith("error:") and "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_tokenizer_command_with_no_documents_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    code, _, err = run("tokenizer", "--input", tmp_path / "empty", "--out", tmp_path / "t")
    assert code == 2 and "no documents" in err


@pytest.mark.parametrize("argv", [
    (), ("nonsense",), ("init", "--tokenizer", "t", "--out", "o", "--size", "gigantic"),
    ("train", "--mode", "pretrain"), ("generate", "--model", "m"),
])
def test_bad_arguments_exit_with_usage_error(argv):
    assert run(*argv)[0] == 2


@pytest.mark.parametrize("name", sorted(build_parser()._subparsers._group_actions[0].choices))
def test_every_command_documents_itself(name):
    code, out, _ = run(name, "--help")
    assert code == 0 and "usage:" in out


# ---------------------------------------------------------------- serve wiring
@pytest.fixture()
def captured_server(monkeypatch):
    import uvicorn
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    return seen


def test_serve_on_a_public_interface_without_a_key_warns(pipeline, captured_server, monkeypatch):
    monkeypatch.delenv("TAMIL_AI_API_KEY", raising=False)
    code, _, err = run("serve", "--model", pipeline["trained"] / "model", "--device", "cpu", "--host", "0.0.0.0", "--port", 9)
    assert code == 0 and "without --api-key" in err
    assert captured_server["host"] == "0.0.0.0" and captured_server["port"] == 9


def test_serve_on_loopback_does_not_warn(pipeline, captured_server, monkeypatch):
    monkeypatch.delenv("TAMIL_AI_API_KEY", raising=False)
    assert "warning" not in run("serve", "--model", pipeline["trained"] / "model", "--device", "cpu")[2]


def test_serve_reads_the_api_key_from_the_environment(pipeline, captured_server, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("TAMIL_AI_API_KEY", "s3cret")
    run("serve", "--model", pipeline["trained"] / "model", "--device", "cpu")
    c = TestClient(captured_server["app"])
    assert c.get("/v1/models").status_code == 401
    assert c.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200, "health must stay open for load balancers"


def test_serve_indexes_documents_for_retrieval(pipeline, captured_server, tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("Kolam is a drawing made with rice flour.\n\nThe Kaveri river flows through Tamil Nadu.", encoding="utf-8")
    code, out, _ = run("serve", "--model", pipeline["trained"] / "model", "--device", "cpu", "--docs", doc)
    assert code == 0 and "indexed" in out and "passages" in out


# ---------------------------------------------------------------- demo
def test_demo_trains_end_to_end_and_the_result_loads(tmp_path):
    from tamil_ai.api import TamilAI
    from tamil_ai.demo import run_demo
    path = run_demo(str(tmp_path), pretrain_steps=2, sft_steps=2, log=None)
    assert os.path.isfile(os.path.join(path, "model.safetensors"))
    assert isinstance(TamilAI.load(path, device="cpu").chat("வணக்கம்!", temperature=0, max_new_tokens=6), str)
