"""Image / audio loading and prompt preprocessing."""

import base64
import io
import struct
import wave

import numpy as np
import pytest
import torch

from tamil_ai.config import AudioConfig, VisionConfig, get_preset
from tamil_ai.multimodal import MultimodalProcessor, load_audio, load_image

V = VisionConfig(image_size=64, patch_size=16, dim=32, n_layers=1, n_heads=2, merge=2)
A = AudioConfig(dim=32, n_layers=1, n_heads=2)


def wav_bytes(samples, rate=16000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels); w.setsampwidth(width); w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def png_bytes(size=(40, 30), color=(200, 30, 30)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ images
def test_image_is_resized_and_normalised_to_minus_one_one():
    t = load_image(np.full((10, 20, 3), 255, dtype=np.uint8), V)
    assert t.shape == (3, 64, 64) and t.dtype == torch.float32
    assert torch.allclose(t, torch.ones_like(t))
    black = load_image(np.zeros((8, 8, 3), dtype=np.uint8), V)
    assert torch.allclose(black, -torch.ones_like(black))


def test_grayscale_arrays_and_tensors_become_three_channels():
    assert load_image(np.zeros((12, 12), dtype=np.uint8), V).shape == (3, 64, 64)
    assert load_image(torch.rand(1, 20, 20), V).shape == (3, 64, 64)
    assert load_image(torch.rand(3, 20, 20), V).shape == (3, 64, 64)


def test_alpha_channel_is_dropped():
    assert load_image(np.zeros((9, 9, 4), dtype=np.uint8), V).shape == (3, 64, 64)


def test_bad_tensor_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        load_image(torch.rand(2, 8, 8), V)


def test_image_from_bytes_data_uri_base64_and_path_agree(tmp_path):
    raw = png_bytes()
    path = tmp_path / "x.png"
    path.write_bytes(raw)
    b64 = base64.b64encode(raw).decode()
    ref = load_image(raw, V)
    for src in ("data:image/png;base64," + b64, b64, str(path)):
        assert torch.allclose(load_image(src, V), ref)
    # the image really is red, so the decoder did not just return noise
    assert ref[0].mean() > 0.5 and ref[1].mean() < -0.5


def test_remote_urls_are_never_fetched():
    with pytest.raises(ValueError, match="never fetched"):
        load_image("https://example.com/cat.png", V)
    with pytest.raises(ValueError, match="never fetched"):
        load_image("http://169.254.169.254/latest/meta-data", V)


def test_garbage_string_is_a_clear_error_not_a_crash():
    with pytest.raises(ValueError, match="not a file"):
        load_image("definitely not an image!!", V)


def test_unsupported_object_type_is_rejected():
    with pytest.raises(TypeError, match="unsupported"):
        load_image(object(), V)


# ------------------------------------------------------------------ audio
def test_wav_is_decoded_to_unit_range_mono():
    tone = (np.sin(np.linspace(0, 200, 16000)) * 16000).astype("<i2")
    w = load_audio(wav_bytes(tone), A)
    assert w.ndim == 1 and w.numel() == 16000
    assert w.abs().max() <= 1.0 and 0.4 < w.abs().max() < 0.6


def test_stereo_is_averaged_and_other_rates_are_resampled():
    left = np.full(8000, 16384, dtype="<i2")
    stereo = np.stack([left, -left], axis=1).reshape(-1)               # opposite channels cancel
    w = load_audio(wav_bytes(stereo, rate=8000, channels=2), A)
    assert w.abs().max() < 1e-3
    assert abs(w.numel() - 16000) <= 1                                 # 1 s at 8 kHz -> 1 s at 16 kHz


def test_8bit_and_32bit_wavs_are_supported():
    assert load_audio(wav_bytes(np.full(1600, 255, dtype=np.uint8), width=1), A).max() > 0.9
    assert load_audio(wav_bytes(np.full(1600, 2**30, dtype="<i4"), width=4), A).max() == pytest.approx(0.5, abs=1e-3)


def test_long_clips_are_capped_to_max_seconds():
    cfg = AudioConfig(dim=32, n_layers=1, n_heads=2, max_seconds=1.0)
    assert load_audio(torch.zeros(48000) + 0.1, cfg).numel() == 16000


def test_empty_and_non_wav_audio_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        load_audio(torch.zeros(0), A)
    with pytest.raises(ValueError, match="WAV"):
        load_audio(b"ID3\x03\x00 this is not a wav file", A)


def test_audio_arrays_are_treated_as_already_at_the_model_rate():
    w = load_audio(np.zeros(1234, dtype=np.float32) + 0.25, A)
    assert w.numel() == 1234 and float(w[0]) == pytest.approx(0.25)


@pytest.mark.parametrize("n", [1, 99, 160, 321, 1600, 16000, 99999])
def test_declared_audio_token_count_matches_what_the_encoder_produces(n):
    """The placeholder count in the prompt must equal the encoder's output length, or the
    scatter into the embedding sequence silently misaligns every later token."""
    from tamil_ai.model.encoders import AudioEncoder
    enc = AudioEncoder(A, out_dim=32).eval()
    with torch.no_grad():
        out = enc([torch.randn(n).clamp(-1, 1)])
    assert out[0].shape[0] == A.num_tokens(n)


# ------------------------------------------------------------------ processor
def mm_cfg(tok):
    cfg = get_preset("tiny", tok.vocab_size, multimodal=True)
    cfg.vision, cfg.audio = V, A
    return cfg


def test_processor_expands_parts_and_collects_tensors(tok):
    p = MultimodalProcessor(mm_cfg(tok))
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "image": png_bytes()},
        {"type": "audio", "audio": wav_bytes(np.zeros(3200, dtype="<i2"))},
    ]}]
    out, images, audios = p.process(msgs)
    kinds = [x["type"] for x in out[0]["content"]]
    assert kinds == ["text", "image", "audio"]
    assert images.shape == (1, 3, 64, 64) and len(audios) == 1
    assert out[0]["content"][1]["num_tokens"] == V.num_tokens
    assert out[0]["content"][2]["num_tokens"] == A.num_tokens(3200)
    assert msgs[0]["content"][1] == {"type": "image", "image": msgs[0]["content"][1]["image"]}   # input untouched


def test_processor_accepts_openai_shaped_parts(tok):
    p = MultimodalProcessor(mm_cfg(tok))
    uri = "data:image/png;base64," + base64.b64encode(png_bytes()).decode()
    out, images, _ = p.process([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}])
    assert images.shape[0] == 1 and out[0]["content"][0]["type"] == "image"
    _, _, audios = p.process([{"role": "user", "content": [{"type": "input_audio", "input_audio": {
        "data": base64.b64encode(wav_bytes(np.zeros(1600, dtype="<i2"))).decode(), "format": "wav"}}]}])
    assert audios and audios[0].numel() == 1600


def test_processor_rejects_non_wav_openai_audio(tok):
    with pytest.raises(ValueError, match="WAV"):
        MultimodalProcessor(mm_cfg(tok)).process([{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}}]}])


def test_plain_text_messages_pass_through_untouched(tok):
    p = MultimodalProcessor(mm_cfg(tok))
    msgs = [{"role": "user", "content": "hello"}]
    out, images, audios = p.process(msgs)
    assert out == msgs and images is None and audios is None


def test_text_only_model_refuses_images_and_audio_with_an_actionable_message(tok):
    p = MultimodalProcessor(get_preset("tiny", tok.vocab_size))
    with pytest.raises(ValueError, match="no vision encoder"):
        p.process([{"role": "user", "content": [{"type": "image", "image": png_bytes()}]}])
    with pytest.raises(ValueError, match="no audio encoder"):
        p.process([{"role": "user", "content": [{"type": "audio", "audio": torch.zeros(160)}]}])
