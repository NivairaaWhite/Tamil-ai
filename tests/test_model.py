import copy
import math

import pytest
import torch

from tamil_ai import constants as C
from tamil_ai.config import AudioConfig, ModelConfig, VisionConfig, estimate_params, get_preset, preset_names
from tamil_ai.model import (
    Transformer,
    apply_lora,
    disable_lora,
    has_lora,
    load_lora_state_dict,
    load_pretrained,
    lora_state_dict,
    merge_lora,
    save_pretrained,
)


def make(**kw):
    base = dict(vocab_size=128, dim=64, n_layers=3, n_heads=4, n_kv_heads=2, max_seq_len=64)
    base.update(kw)
    torch.manual_seed(1)
    return Transformer(ModelConfig(**base)).eval()


def ids(b=2, t=12, v=128):
    g = torch.Generator().manual_seed(3)
    return torch.randint(32, v, (b, t), generator=g)


@pytest.mark.parametrize("kw", [{}, {"tie_embeddings": False}, {"moe_every": 2, "n_experts": 4},
                                {"moe_every": 1, "moe_shared_expert": False}, {"qk_norm": False, "n_kv_heads": 4}])
def test_param_estimate_matches_real_count(kw):
    m = make(**kw)
    assert m.num_parameters() == estimate_params(m.cfg)["total"]


def test_all_presets_construct_and_estimates_are_sane():
    for name in preset_names():
        cfg = get_preset(name, 32000)
        assert cfg.vocab_size % 64 == 0
        assert estimate_params(cfg)["total"] > 0
    assert 1.0e9 < estimate_params(get_preset("large", 32000))["total"] < 1.4e9
    assert 5.0e9 < estimate_params(get_preset("xl", 32000))["total"] < 6.5e9
    moe = estimate_params(get_preset("base", 32000, moe=True))
    assert moe["active_per_token"] < moe["total"]


def test_invalid_configs_rejected():
    # dim not divisible by heads | kv heads not dividing heads | odd head_dim (RoPE needs even)
    for kw in ({"dim": 65}, {"n_kv_heads": 3}, {"dim": 20}, {"moe_every": 1, "moe_top_k": 9},
               {"rope_scaling": {"type": "bogus", "factor": 2}}):
        with pytest.raises(ValueError):
            ModelConfig(**{"vocab_size": 64, "dim": 64, "n_layers": 1, "n_heads": 4, "n_kv_heads": 2, **kw})
    with pytest.raises(ValueError):
        VisionConfig(image_size=100, patch_size=16)


def test_initial_loss_is_log_vocab():
    m = make(vocab_size=512)
    x = ids(4, 32, 512)
    loss = float(m(input_ids=x, labels=x).loss.detach())
    assert abs(loss - math.log(512)) < 0.15


def test_model_is_causal():
    m = make()
    x = ids()
    y = x.clone()
    y[:, 8:] = (y[:, 8:] + 5) % 96 + 32
    with torch.no_grad():
        a, b = m(input_ids=x).logits, m(input_ids=y).logits
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)
    assert not torch.allclose(a[:, 8:], b[:, 8:], atol=1e-3)


@pytest.mark.parametrize("kw", [{}, {"moe_every": 2}, {"sliding_window": 4},
                                {"rope_scaling": {"type": "linear", "factor": 2.0}},
                                {"rope_scaling": {"type": "ntk", "factor": 2.0}}])
def test_kv_cache_equals_full_forward(kw):
    m = make(**kw)
    x = ids(2, 20)
    with torch.no_grad():
        full = m(input_ids=x).logits
        cache = m.new_cache(2, 20)
        parts = [m(input_ids=x[:, :9], cache=cache).logits]
        parts += [m(input_ids=x[:, t:t + 1], cache=cache).logits for t in range(9, 20)]
    assert torch.allclose(full, torch.cat(parts, 1), atol=1e-4)
    assert cache.length == 20


def test_left_padded_batch_matches_unpadded():
    m = make()
    a, b = ids(1, 10)[0], ids(1, 6)[0] + 1
    L = 10
    batch = torch.full((2, L), C.PAD_ID)
    mask = torch.zeros(2, L, dtype=torch.long)
    batch[0], mask[0] = a, 1
    batch[1, L - 6:], mask[1, L - 6:] = b, 1
    with torch.no_grad():
        got = m(input_ids=batch, attention_mask=mask, last_only=True).logits[:, -1]
        want_a = m(input_ids=a[None], last_only=True).logits[:, -1]
        want_b = m(input_ids=b[None], last_only=True).logits[:, -1]
    assert torch.allclose(got[0], want_a[0], atol=1e-4)
    assert torch.allclose(got[1], want_b[0], atol=1e-4)
    assert torch.isfinite(got).all()


def test_sliding_window_limits_receptive_field():
    m = make(n_layers=1, sliding_window=3)
    x = ids(1, 12)
    y = x.clone()
    y[0, 0] = (y[0, 0] + 7) % 96 + 32
    with torch.no_grad():
        a, b = m(input_ids=x).logits, m(input_ids=y).logits
    assert torch.allclose(a[:, 5:], b[:, 5:], atol=1e-5)   # position 0 is outside window for t >= 3
    assert not torch.allclose(a[:, 1], b[:, 1], atol=1e-4)


def test_gradients_are_finite_and_reach_every_parameter():
    m = make(moe_every=2, moe_shared_expert=True).train()
    x = ids(4, 16)
    out = m(input_ids=x, labels=x)
    out.loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert out.aux_loss is not None and float(out.aux_loss.detach()) > 0


def test_all_masked_labels_give_zero_loss_not_nan():
    m = make()
    x = ids()
    out = m(input_ids=x, labels=torch.full_like(x, -100))
    assert float(out.loss.detach()) == 0.0


def test_gradient_checkpointing_matches():
    m = make().train()
    x = ids(2, 16)
    m(input_ids=x, labels=x).loss.backward()
    g1 = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad()
    m.cfg.gradient_checkpointing = True
    m(input_ids=x, labels=x).loss.backward()
    for n, p in m.named_parameters():
        assert torch.allclose(g1[n], p.grad, atol=1e-5), n


def test_position_beyond_context_is_an_error():
    m = make(max_seq_len=16)
    with pytest.raises(ValueError, match="max_seq_len"):
        m(input_ids=ids(1, 20))


@pytest.mark.parametrize("tied", [True, False])
def test_save_load_roundtrip(tmp_path, tied, tok):
    m = make(tie_embeddings=tied)
    save_pretrained(m, str(tmp_path / "m"), tok)
    m2 = load_pretrained(str(tmp_path / "m"))
    x = ids()
    with torch.no_grad():
        assert torch.equal(m(input_ids=x).logits, m2(input_ids=x).logits)
    assert (tmp_path / "m" / "tokenizer.json").exists()
    assert m2.lm_head.weight.data_ptr() == m2.tok_emb.weight.data_ptr() if tied else True


def test_load_rejects_missing_or_mismatched(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pretrained(str(tmp_path))
    m = make()
    save_pretrained(m, str(tmp_path / "m"))
    cfg = ModelConfig.load(str(tmp_path / "m" / "config.json"))
    cfg.n_layers = 5
    cfg.save(str(tmp_path / "m" / "config.json"))
    with pytest.raises(ValueError, match="does not match"):
        load_pretrained(str(tmp_path / "m"))


def test_lora_zero_init_merge_and_disable(tmp_path):
    m = make()
    x = ids()
    with torch.no_grad():
        base = m(input_ids=x).logits.clone()
    n_trainable = apply_lora(m, r=4, alpha=8)
    assert has_lora(m) and n_trainable == sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert all("lora_" in n for n, p in m.named_parameters() if p.requires_grad)
    with torch.no_grad():
        assert torch.allclose(m(input_ids=x).logits, base, atol=1e-6)   # B = 0 -> identity
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.add_(torch.randn_like(p) * 0.05)
        tuned = m(input_ids=x).logits.clone()
        with disable_lora(m):
            assert torch.allclose(m(input_ids=x).logits, base, atol=1e-6)
        assert torch.allclose(m(input_ids=x).logits, tuned, atol=1e-6)
    with pytest.raises(ValueError, match="merge_lora"):
        save_pretrained(m, str(tmp_path / "x"))
    state = lora_state_dict(m)
    assert state and all("lora_" in k for k in state)
    assert merge_lora(m) > 0 and not has_lora(m)
    with torch.no_grad():
        assert torch.allclose(m(input_ids=x).logits, tuned, atol=1e-4)
    assert all(p.requires_grad for p in m.parameters())


def test_lora_adapter_save_load():
    a, b = make(), make()
    b.load_state_dict(a.state_dict())
    apply_lora(a, r=2)
    apply_lora(b, r=2)
    with torch.no_grad():
        for n, p in a.named_parameters():
            if "lora_B" in n:
                p.add_(0.1)
    load_lora_state_dict(b, lora_state_dict(a))
    x = ids()
    with torch.no_grad():
        assert torch.allclose(a(input_ids=x).logits, b(input_ids=x).logits, atol=1e-6)


def test_multimodal_forward_and_error_paths(tok):
    cfg = get_preset("tiny", 128, multimodal=True)
    m = Transformer(cfg).eval()
    n_img, n_aud = cfg.vision.num_tokens, cfg.audio.num_tokens(16000)
    seq = [C.BOS_ID, C.IMAGE_ID] + [C.IMAGE_PAD_ID] * n_img + [C.IMAGE_END_ID, C.AUDIO_ID] \
        + [C.AUDIO_PAD_ID] * n_aud + [C.AUDIO_END_ID, 40, 41]
    x = torch.tensor([seq])
    img = torch.randn(1, 3, cfg.vision.image_size, cfg.vision.image_size)
    wav = [torch.randn(16000).clamp(-1, 1)]
    with torch.no_grad():
        out = m(input_ids=x, images=img, audios=wav).logits
        assert out.shape == (1, len(seq), cfg.vocab_size) and torch.isfinite(out).all()
        # the media actually influences the output
        out2 = m(input_ids=x, images=img * -1, audios=wav).logits
        assert not torch.allclose(out, out2, atol=1e-4)
    with pytest.raises(ValueError, match="no images"):
        m(input_ids=x, audios=wav)
    with pytest.raises(ValueError, match="do not match"):
        m(input_ids=x, images=torch.cat([img, img]), audios=wav)
    text_only = make()
    with pytest.raises(ValueError, match="vision"):
        text_only(input_ids=torch.tensor([[C.IMAGE_PAD_ID, 40]]), images=img)


def test_audio_token_count_matches_encoder_for_all_lengths():
    cfg = get_preset("tiny", 128, multimodal=True)
    m = Transformer(cfg).eval()
    with torch.no_grad():
        for n in (1, 100, 160, 200, 201, 399, 1599, 16000, 16001, 40000, 200000):
            out = m.audio([torch.randn(n).clamp(-1, 1)])[0]
            assert out.shape[0] == cfg.audio.num_tokens(n) and torch.isfinite(out).all(), n


def test_mel_filterbank_properties():
    from tamil_ai.model import mel_filterbank
    fb = mel_filterbank(40, 400, 16000)
    assert fb.shape == (40, 201) and (fb >= 0).all() and (fb.sum(-1) > 0).all()


def test_config_roundtrip_with_modalities(tmp_path):
    cfg = get_preset("small", 1000, multimodal=True, moe=True)
    cfg.save(str(tmp_path / "c.json"))
    back = ModelConfig.load(str(tmp_path / "c.json"))
    assert back == cfg and isinstance(back.vision, VisionConfig) and isinstance(back.audio, AudioConfig)
