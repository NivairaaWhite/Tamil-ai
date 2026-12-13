"""High-level Python API (tamil_ai.api.TamilAI)."""

import json

import pytest
import torch

from tamil_ai import constants as C
from tamil_ai.api import TamilAI
from tamil_ai.config import get_preset
from tamil_ai.generation import SamplingParams
from tamil_ai.model import Transformer, save_pretrained


@pytest.fixture(scope="module")
def ai(tok):
    torch.manual_seed(0)
    return TamilAI(Transformer(get_preset("tiny", tok.vocab_size)).eval(), tok)


GREEDY = dict(temperature=0, max_new_tokens=12)


def test_string_and_message_list_are_equivalent(ai):
    a = ai.chat("வணக்கம்", **GREEDY)
    b = ai.chat([{"role": "user", "content": "வணக்கம்"}], **GREEDY)
    assert a == b and isinstance(a, str)


def test_default_system_prompt_is_prepended_exactly_once(ai):
    msgs = ai._normalize("hi")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == C.DEFAULT_SYSTEM_PROMPT
    own = ai._normalize([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}])
    assert [m["content"] for m in own] == ["be brief", "hi"]


def test_system_prompt_can_be_disabled(tok):
    bare = TamilAI(Transformer(get_preset("tiny", tok.vocab_size)).eval(), tok, system_prompt=None)
    assert [m["role"] for m in bare._normalize("hi")] == ["user"]


def test_normalize_does_not_mutate_the_callers_messages(ai):
    original = [{"role": "user", "content": "hi"}]
    ai._normalize(original)
    assert original == [{"role": "user", "content": "hi"}]


def test_empty_message_list_is_rejected(ai):
    with pytest.raises(ValueError, match="empty"):
        ai.chat([])


def test_greedy_decoding_is_deterministic(ai):
    assert ai.chat("வணக்கம்", **GREEDY) == ai.chat("வணக்கம்", **GREEDY)


def test_seeded_sampling_is_reproducible_and_seed_matters(ai):
    kw = dict(temperature=1.2, max_new_tokens=24)
    a, b = ai.chat("hello", seed=7, **kw), ai.chat("hello", seed=7, **kw)
    assert a == b
    assert any(ai.chat("hello", seed=s, **kw) != a for s in range(8, 16)), "seed has no effect"


def test_stream_pieces_join_to_the_non_streaming_reply(ai):
    pieces = list(ai.stream("வணக்கம்", **GREEDY))
    assert pieces and all(isinstance(p, str) and p for p in pieces)
    assert "".join(pieces) == ai.chat("வணக்கம்", **GREEDY)


def test_max_new_tokens_is_honoured_and_usage_is_reported(ai):
    c = ai.complete("hi", params=SamplingParams(temperature=0, max_new_tokens=5))
    assert 0 < c.completion_tokens <= 5
    assert c.prompt_tokens > 0
    assert c.finish_reason in ("length", "stop")


def test_unknown_keyword_arguments_are_ignored_not_fatal(ai):
    assert ai.chat("hi", not_a_sampling_option=1, **GREEDY) == ai.chat("hi", **GREEDY)


def test_json_mode_yields_complete_json_objects_and_never_corrupt_ones(ai):
    """A random model under constrained decoding: every output that finished must parse, and at
    least some must finish (otherwise the constraint would be vacuous)."""
    complete = 0
    for seed in range(8):
        c = ai.complete("give me data", params=SamplingParams(json_mode=True, temperature=1.0, max_new_tokens=160, seed=seed))
        if c.finish_reason != "length":
            assert isinstance(json.loads(c.content), dict), c.content
            complete += 1
    assert complete >= 1


def test_raw_generate_continues_text_without_chat_template(ai):
    out = ai.generate("தமிழ்", temperature=0, max_new_tokens=8)
    assert isinstance(out, str)
    assert C.DEFAULT_SYSTEM_PROMPT not in out


def test_embeddings_are_unit_length_and_input_sensitive(ai):
    e = ai.embed(["வணக்கம்", "hello world", "வணக்கம்"])
    assert e.shape == (3, ai.model.cfg.dim)
    assert torch.allclose(e.norm(dim=1), torch.ones(3), atol=1e-4)
    assert torch.allclose(e[0], e[2], atol=1e-5)
    assert not torch.allclose(e[0], e[1], atol=1e-3)
    assert ai.embed("one string").shape == (1, ai.model.cfg.dim)


def test_info_describes_the_model(ai):
    i = ai.info()
    assert i["parameters"] == ai.model.num_parameters() > 0
    assert i["vision"] is False and i["audio"] is False
    assert i["vocab"] == ai.tokenizer.vocab_size and i["context"] == ai.model.cfg.max_seq_len
    json.dumps(i)                                  # must be serialisable: the server returns it


def test_model_smaller_than_tokenizer_is_rejected(tok):
    cfg = get_preset("tiny", tok.vocab_size)
    cfg.vocab_size = tok.vocab_size - 1
    with pytest.raises(ValueError, match="vocab"):
        TamilAI(Transformer(cfg), tok)


def test_save_and_load_roundtrip_gives_identical_greedy_output(ai, tmp_path):
    save_pretrained(ai.model, str(tmp_path), tokenizer=ai.tokenizer)
    loaded = TamilAI.load(str(tmp_path), device="cpu")
    assert loaded.info()["parameters"] == ai.info()["parameters"]
    assert loaded.chat("வணக்கம்", **GREEDY) == ai.chat("வணக்கம்", **GREEDY)


def test_load_without_a_tokenizer_fails_clearly(ai, tmp_path):
    save_pretrained(ai.model, str(tmp_path))       # weights + config only
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        TamilAI.load(str(tmp_path), device="cpu")


def test_agent_has_safe_default_tools_and_dangerous_ones_are_opt_in(ai):
    assert ai.agent(max_steps=2).tools.names() == ["calculator", "get_datetime", "remember", "recall"]
    opted_in = ai.agent(enable_python=True, enable_web=True).tools.names()
    assert {"python", "web_search", "web_fetch"} <= set(opted_in)


# ------------------------------------------------------------------ long conversations
def long_history(turns=12):
    """About 42 tokens per turn; the default system prompt alone is 133 of the tiny model's 256."""
    msgs = []
    for i in range(turns):
        msgs.append({"role": "user", "content": f"TURN{i:02d} alpha beta gamma delta"})
        msgs.append({"role": "assistant", "content": f"REPLY{i:02d} ok"})
    msgs.append({"role": "user", "content": "FINALQUESTION what now"})
    return msgs


def test_overflowing_history_loses_whole_old_turns_but_keeps_system_and_latest(ai):
    hist = long_history()
    full = ai.tokenizer.encode_chat(ai._normalize(hist), add_generation_prompt=True)
    budget = ai.generator.prompt_budget(16)
    assert len(full) > budget, "fixture must overflow the context"
    ids, images, audios, dropped = ai._prepare_ex(hist, None, max_new_tokens=16)
    text = ai.tokenizer.decode(ids, skip_special=False)
    assert len(ids) <= budget and dropped > 0
    assert ids[:2] == [C.BOS_ID, C.SYSTEM_ID] and C.DEFAULT_SYSTEM_PROMPT in text, "system prompt must survive"
    assert "FINALQUESTION" in text and "TURN00" not in text, "newest kept, oldest dropped"
    kept = sorted(int(t) for t in __import__("re").findall(r"TURN(\d\d)", text))
    assert kept == list(range(kept[0], 12)), "turns are dropped oldest-first, never from the middle"
    for i in kept:
        assert f"REPLY{i:02d}" in text, "a user message is never kept without its reply"


def test_conversations_that_fit_are_left_exactly_alone(ai):
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "bye"}]
    ids, _, _, dropped = ai._prepare_ex(hist, None, max_new_tokens=32)
    assert dropped == 0 and ids == ai.tokenizer.encode_chat(ai._normalize(hist), add_generation_prompt=True)


def test_a_larger_generation_budget_leaves_less_room_for_history(ai):
    hist = long_history()
    small = ai._prepare_ex(hist, None, max_new_tokens=16)       # budget 240 -> room for ~2 turns
    large = ai._prepare_ex(hist, None, max_new_tokens=64)       # budget 192 -> room for ~1
    assert large[3] > small[3] and len(large[0]) < len(small[0])


def test_completion_reports_when_history_was_trimmed(ai):
    p = SamplingParams(temperature=0, max_new_tokens=8)
    assert ai.complete(long_history(), params=p).prompt_truncated is True
    assert ai.complete("hi", params=p).prompt_truncated is False


def test_one_oversized_message_falls_back_to_cutting_instead_of_failing(ai):
    huge = [{"role": "user", "content": "alpha beta gamma " * 400}]
    c = ai.complete(huge, params=SamplingParams(temperature=0, max_new_tokens=8))
    assert c.prompt_truncated is True and c.prompt_tokens <= ai.generator.prompt_budget(8)


def test_dropping_a_turn_also_drops_its_images(tok):
    torch.manual_seed(0)
    mm = TamilAI(Transformer(get_preset("tiny", tok.vocab_size, multimodal=True)).eval(), tok)
    import numpy as np
    pic = np.zeros((16, 16, 3), dtype=np.uint8)
    hist = [{"role": "user", "content": [{"type": "image", "image": pic}, {"type": "text", "text": "OLDIMAGE alpha"}]},
            {"role": "assistant", "content": "seen"}] + long_history(turns=6)
    with_media = mm._prepare_ex(hist[:2] + [{"role": "user", "content": "now"}], None, max_new_tokens=16)
    assert with_media[1] is not None and with_media[3] == 0, "the image is kept while it fits"
    ids, images, audios, dropped = mm._prepare_ex(hist, None, max_new_tokens=16)
    assert dropped > 0 and images is None and C.IMAGE_PAD_ID not in ids, "image tensors must follow their turn out"
    mm.chat(hist, temperature=0, max_new_tokens=4)                    # and the model accepts what is left
