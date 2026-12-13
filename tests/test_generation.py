import json
import math

import pytest
import torch

from tamil_ai import constants as C
from tamil_ai.generation import Generator, JSONConstraint, SamplingParams, StopChecker, sample_next
from tamil_ai.generation.constrained import feed, initial_state, is_complete


@pytest.fixture()
def gen(tiny_model, tok):
    return Generator(tiny_model, tok)


def prompt(tok, text="வணக்கம்"):
    return tok.encode(text, add_bos=True)


# ---------------------------------------------------------------- sampling math
def test_top_k_restricts_support():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]]).repeat(2000, 1)
    g = torch.Generator().manual_seed(0)
    out = sample_next(logits, None, SamplingParams(temperature=1.0, top_k=2, top_p=1.0), g)
    assert set(out.tolist()) <= {0, 1} and len(set(out.tolist())) == 2


def test_top_p_keeps_smallest_nucleus():
    probs = torch.tensor([[0.6, 0.3, 0.07, 0.03]])
    logits = probs.log().repeat(1500, 1)
    g = torch.Generator().manual_seed(0)
    out = sample_next(logits, None, SamplingParams(temperature=1.0, top_k=0, top_p=0.5), g)
    assert set(out.tolist()) == {0}
    out = sample_next(logits, None, SamplingParams(temperature=1.0, top_k=0, top_p=0.85), g)
    assert set(out.tolist()) == {0, 1}


def test_min_p_filters_relative_to_max():
    probs = torch.tensor([[0.6, 0.3, 0.07, 0.03]])
    logits = probs.log().repeat(1500, 1)
    g = torch.Generator().manual_seed(0)
    out = sample_next(logits, None, SamplingParams(temperature=1.0, top_k=0, top_p=1.0, min_p=0.4), g)
    assert set(out.tolist()) == {0, 1}   # 0.3 >= 0.4 * 0.6 = 0.24 ; 0.07 is cut


def test_greedy_and_penalties():
    logits = torch.tensor([[2.0, 1.9, -1.0]])
    assert int(sample_next(logits, None, SamplingParams(temperature=0))[0]) == 0
    counts = torch.tensor([[3.0, 0.0, 0.0]])
    assert int(sample_next(logits, counts, SamplingParams(temperature=0, repetition_penalty=2.0))[0]) == 1
    assert int(sample_next(logits, counts, SamplingParams(temperature=0, frequency_penalty=1.0))[0]) == 1
    assert int(sample_next(logits, counts, SamplingParams(temperature=0, presence_penalty=0.5))[0]) == 1
    assert int(sample_next(logits, None, SamplingParams(temperature=0, logit_bias={2: 10.0}))[0]) == 2


def test_neg_inf_logits_never_sampled():
    logits = torch.full((500, 6), float("-inf"))
    logits[:, 3] = 0.0
    out = sample_next(logits, None, SamplingParams(temperature=1.5, top_k=0, top_p=1.0), torch.Generator().manual_seed(1))
    assert set(out.tolist()) == {3}


def test_params_validation():
    for kw in ({"top_p": 1.5}, {"min_p": -0.1}, {"top_k": -1}, {"repetition_penalty": 0}, {"max_new_tokens": -1}):
        with pytest.raises(ValueError):
            SamplingParams(**kw)


# ------------------------------------------------------------------ stop strings
def test_stop_checker_holds_back_partial_matches():
    sc = StopChecker(["END"])
    out, done = sc.feed("hello E")
    assert (out, done) == ("hello ", False)
    out, done = sc.feed("N")
    assert (out, done) == ("", False)
    out, done = sc.feed("Dxyz")
    assert (out, done) == ("", True)
    sc = StopChecker(["END"])
    sc.feed("aE")
    out, done = sc.feed("x")      # "Ex" can no longer become "END"
    assert out == "Ex" and not done


def test_stop_checker_earliest_of_many_and_flush():
    sc = StopChecker(["bb", "a"])
    out, done = sc.feed("xxabb")
    assert (out, done) == ("xx", True)
    sc = StopChecker(["stop"])
    sc.feed("st")
    assert sc.flush() == "st"


# --------------------------------------------------------------------- generator
def test_greedy_is_deterministic_and_seeded_sampling_reproducible(gen, tok):
    p = prompt(tok)
    a = gen.generate(p, SamplingParams(temperature=0, max_new_tokens=10))
    b = gen.generate(p, SamplingParams(temperature=0, max_new_tokens=10))
    assert a.token_ids == b.token_ids
    s1 = gen.generate(p, SamplingParams(seed=7, max_new_tokens=10, temperature=1.0))
    s2 = gen.generate(p, SamplingParams(seed=7, max_new_tokens=10, temperature=1.0))
    s3 = gen.generate(p, SamplingParams(seed=8, max_new_tokens=10, temperature=1.0))
    assert s1.token_ids == s2.token_ids and s1.token_ids != s3.token_ids


def test_top_k_one_equals_greedy(gen, tok):
    p = prompt(tok)
    g = gen.generate(p, SamplingParams(temperature=0, max_new_tokens=8))
    k = gen.generate(p, SamplingParams(temperature=1.0, top_k=1, max_new_tokens=8, seed=3))
    assert g.token_ids == k.token_ids


def test_length_limit_and_usage(gen, tok):
    r = gen.generate(prompt(tok), SamplingParams(max_new_tokens=5, temperature=0, min_new_tokens=5))
    assert r.completion_tokens == 5 and r.finish_reason == "length"
    assert r.prompt_tokens == len(prompt(tok))
    assert gen.generate(prompt(tok), SamplingParams(max_new_tokens=0)).completion_tokens == 0


def test_never_emits_forbidden_or_out_of_vocab_tokens(gen, tok):
    r = gen.generate(prompt(tok), SamplingParams(max_new_tokens=200, temperature=3.0, top_k=0, top_p=1.0,
                                                 seed=0, min_new_tokens=200))
    bad = set(C.FORBIDDEN_OUTPUT_IDS)
    assert not (set(r.token_ids) & bad)
    assert all(t < tok.vocab_size for t in r.token_ids)


def test_overlong_prompt_is_truncated_not_crashing(gen, tok):
    long_prompt = [C.BOS_ID] + [40] * 1000
    r = gen.generate(long_prompt, SamplingParams(max_new_tokens=16, temperature=0))
    assert r.prompt_truncated and r.prompt_tokens + r.completion_tokens <= gen.model.cfg.max_seq_len


def test_logit_bias_forces_tokens_and_stop_strings_cut_output(gen, tok):
    x = tok.encode("x")[0]
    r = gen.generate(prompt(tok), SamplingParams(max_new_tokens=12, temperature=0, logit_bias={x: 100.0}))
    assert r.text == "x" * 12
    r = gen.generate(prompt(tok), SamplingParams(max_new_tokens=12, temperature=0, logit_bias={x: 100.0}, stop=["xxx"]))
    assert r.text == "" and r.finish_reason == "stop"
    r = gen.generate(prompt(tok), SamplingParams(max_new_tokens=12, temperature=0, logit_bias={x: 100.0}, stop=["xyx"]))
    assert r.text == "x" * 12   # partial matches are flushed once they cannot complete


def test_stop_token_id_terminates(gen, tok):
    forced = C.END_ID
    r = gen.generate(prompt(tok), SamplingParams(max_new_tokens=12, temperature=0, logit_bias={forced: 100.0}))
    assert r.finish_reason == "stop" and r.completion_tokens == 0


def test_stream_concatenation_equals_generate(gen, tok):
    p = prompt(tok, "Hello தமிழ்")
    params = SamplingParams(seed=5, max_new_tokens=25, temperature=1.0)
    full = gen.generate(p, params)
    streamed = "".join(d.text for d in gen.stream(p, params))
    assert streamed == full.text
    last = list(gen.stream(p, params))[-1]
    assert last.finish_reason in ("stop", "length")


def test_batch_greedy_matches_single(gen, tok):
    prompts = [prompt(tok, "வணக்கம்"), prompt(tok, "What is the capital of Tamil Nadu? Chennai"), prompt(tok, "a")]
    params = SamplingParams(temperature=0, max_new_tokens=12, min_new_tokens=12)
    batch = gen.generate_batch(prompts, params)
    for p, b in zip(prompts, batch):
        assert gen.generate(p, params).token_ids == b.token_ids


def test_loglikelihood_matches_manual(gen, tok):
    ctx, cont = prompt(tok, "வணக்கம்"), tok.encode(" நன்றி")
    ll, greedy = gen.loglikelihood(ctx, cont)
    ids = torch.tensor([ctx + cont])
    with torch.no_grad():
        logp = torch.log_softmax(gen.model(input_ids=ids).logits[0].float(), -1)
    want = sum(float(logp[len(ctx) - 1 + i, t]) for i, t in enumerate(cont))
    assert math.isclose(ll, want, rel_tol=1e-4, abs_tol=1e-4) and isinstance(greedy, bool)


def test_embeddings_are_unit_norm_and_text_dependent(gen, tok):
    e = gen.embed([tok.encode("வணக்கம்"), tok.encode("Hello world"), tok.encode("வணக்கம்")])
    assert torch.allclose(e.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(e[0], e[2], atol=1e-6) and not torch.allclose(e[0], e[1], atol=1e-3)


# --------------------------------------------------------------------- JSON mode
GOOD = ['{}', '{"a": 1}', '{"a": [1, 2.5e-3, true, null, "x\\u00e9\\n"], "b": {"c": -0}}', ' { "தமிழ்" : "வணக்கம்" } ']
BAD = ['[]', '{"a": }', '{"a" 1}', '{"a": 01}', '{"a": 1,}', '{a: 1}', '{"a": tru}', '{"a": "x\ty"}', '{"a": 1.}', '{"a": -}']


def test_json_automaton_accepts_and_rejects():
    for s in GOOD:
        st = feed(initial_state(), s)
        assert st is not None and is_complete(st), s
    for s in BAD:
        st = feed(initial_state(), s)
        assert st is None or not is_complete(st), s


def test_json_automaton_agrees_with_json_loads_fuzz():
    import random
    rng = random.Random(0)
    alphabet = list('{}[]":,.-+eE0123456789 tfnrulsa\\\n')
    for _ in range(20000):
        t = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 14)))
        st = feed(initial_state(), t)
        ok_auto = st is not None and is_complete(st)
        try:
            ok_json = isinstance(json.loads(t), dict)
        except ValueError:
            ok_json = False
        assert ok_auto == ok_json, repr(t)


def test_constrained_generation_is_always_valid_json_prefix(gen, tok):
    cons = JSONConstraint(tok, gen.V)
    closing = tok.encode("}")[0]
    completed = 0
    for seed in range(8):
        r = gen.generate(prompt(tok), SamplingParams(seed=seed, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=160,
                                                      json_mode=True, logit_bias={closing: 4.0}))
        text = r.text
        state = feed(cons.initial(), text)
        assert state is not None, f"invalid JSON prefix: {text!r}"
        if r.finish_reason == "stop":
            completed += 1
            assert isinstance(json.loads(text), dict), text
            assert is_complete(state)
    assert completed >= 3


def test_json_mode_rejected_in_batch(gen, tok):
    with pytest.raises(ValueError):
        gen.generate_batch([prompt(tok)], SamplingParams(json_mode=True))


# ---------------------------------------------------------------- whitespace inside JSON
def _longest_whitespace_run_outside_strings(text: str) -> int:
    """Longest run of JSON whitespace between tokens (whitespace inside a string is content)."""
    state, run, best = initial_state(), 0, 0
    for ch in text:
        structural = state[1] not in ("str", "esc", "hex")
        state = feed(state, ch)
        run = run + 1 if (structural and ch in " \t\n\r") else 0
        best = max(best, run)
    return best


def test_json_mode_cannot_be_stalled_by_endless_whitespace(gen, tok):
    """A model that loves newlines used to be able to spend its whole budget on whitespace between
    JSON tokens, ending with a truncated, unusable document."""
    from tamil_ai.generation.constrained import MAX_WS_RUN
    newline = tok.encode("\n")[0]
    r = gen.generate(prompt(tok), SamplingParams(seed=0, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=200,
                                                  json_mode=True, logit_bias={newline: 60.0}))
    assert feed(initial_state(), r.text) is not None, "output must stay a valid JSON prefix"
    assert _longest_whitespace_run_outside_strings(r.text) <= 2 * MAX_WS_RUN, repr(r.text[:120])


def test_whitespace_cap_applies_only_between_tokens_not_inside_strings(tok):
    from tamil_ai.generation.constrained import MAX_WS_RUN
    cons = JSONConstraint(tok, tok.vocab_size)
    space = tok.encode(" ")[0]
    structural = feed(initial_state(), "{")
    assert bool(cons.mask(structural, ws_run=0)[space]), "ordinary whitespace is allowed"
    assert not bool(cons.mask(structural, ws_run=MAX_WS_RUN)[space]), "but not past the cap"
    assert bool(cons.mask(structural, ws_run=MAX_WS_RUN)[tok.encode('"')[0]]), "real tokens still are"
    inside_string = feed(initial_state(), '{"a')
    assert bool(cons.mask(inside_string, ws_run=MAX_WS_RUN)[space]), "spaces in string content are never capped"


def test_whitespace_run_counting(tok):
    cons = JSONConstraint(tok, tok.vocab_size)
    nl, sp, q = tok.encode("\n")[0], tok.encode(" ")[0], tok.encode('"')[0]
    s, run = initial_state(), 0
    for t in (tok.encode("{")[0], nl, sp, sp):
        run, s = cons.next_ws_run(s, run, t), cons.advance(s, t)
    assert run == 3, "newline + two spaces after the brace"
    run, s = cons.next_ws_run(s, run, q), cons.advance(s, q)
    assert run == 0, "a real token resets the run"
    for t in (tok.encode("a")[0], sp, sp, sp):
        run, s = cons.next_ws_run(s, run, t), cons.advance(s, t)
    assert run == 0, "whitespace inside a string does not count"
