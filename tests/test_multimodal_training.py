"""Training on images and audio: records -> tokens -> batches -> gradients -> a model that reads them."""

import json
import math
import wave

import numpy as np
import pytest
import torch

from tamil_ai import constants as C
from tamil_ai.api import TamilAI
from tamil_ai.config import get_preset
from tamil_ai.data import SFTData, tokenize_chat_records
from tamil_ai.model import Transformer
from tamil_ai.multimodal import MultimodalProcessor
from tamil_ai.training import Trainer, TrainConfig

from test_cli import run                                    # in-process CLI runner


@pytest.fixture(scope="module")
def cfg(tok):
    return get_preset("tiny", tok.vocab_size, multimodal=True)


@pytest.fixture(scope="module")
def proc(cfg):
    return MultimodalProcessor(cfg)


def write_png(path, rgb):
    from PIL import Image
    Image.new("RGB", (40, 30), rgb).save(path)


def write_wav(path, hz, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    x = (np.sin(2 * math.pi * hz * t) * 12000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())


def image_record(ref, answer, question="Colour?"):
    return {"messages": [{"role": "user", "content": [{"type": "image", "image": ref}, {"type": "text", "text": question}]},
                         {"role": "assistant", "content": answer}]}


def audio_record(ref, answer, question="Pitch?"):
    return {"messages": [{"role": "user", "content": [{"type": "audio", "audio": ref}, {"type": "text", "text": question}]},
                         {"role": "assistant", "content": answer}]}


@pytest.fixture()
def media(tmp_path):
    write_png(tmp_path / "red.png", (220, 30, 30))
    write_png(tmp_path / "blue.png", (30, 30, 220))
    write_wav(tmp_path / "low.wav", 200)
    write_wav(tmp_path / "high.wav", 2000)
    return tmp_path


# ------------------------------------------------------------------ tokenisation
def test_media_records_are_sized_masked_and_keep_lazy_references(tok, proc, cfg, media):
    ex, dropped = tokenize_chat_records([image_record("red.png", "red"), audio_record("low.wav", "low")], tok,
                                        cfg.max_seq_len, processor=proc, media_root=str(media))
    assert dropped == 0 and len(ex) == 2
    (img_ids, img_labels, img_media), (aud_ids, aud_labels, aud_media) = ex
    assert img_ids.count(C.IMAGE_PAD_ID) == cfg.vision.num_tokens and img_ids.count(C.AUDIO_PAD_ID) == 0
    assert aud_ids.count(C.AUDIO_PAD_ID) == cfg.audio.num_tokens(16000)
    assert img_media == [("image", str(media / "red.png"))] and aud_media == [("audio", str(media / "low.wav"))]
    for ids, labels in ((img_ids, img_labels), (aud_ids, aud_labels)):
        trained = [i for i, l in zip(ids, labels) if l != -100]
        assert all(l == i for i, l in zip(ids, labels) if l != -100)
        assert not {C.IMAGE_PAD_ID, C.AUDIO_PAD_ID, C.IMAGE_ID, C.AUDIO_ID} & set(trained), "media is a prompt, never a target"
        assert C.END_ID in trained and 0 < len(trained) < 10


def test_openai_shaped_parts_work_in_training_records_too(tok, proc, cfg, media):
    rec = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "red.png"}}]},
                        {"role": "assistant", "content": "red"}]}
    ex, _ = tokenize_chat_records([rec], tok, cfg.max_seq_len, processor=proc, media_root=str(media))
    assert ex[0][2] == [("image", str(media / "red.png"))]


def test_bad_references_fail_at_tokenisation_naming_the_record(tok, proc, cfg, media):
    recs = [image_record("red.png", "red"), image_record("nope.png", "red")]
    with pytest.raises(ValueError, match=r"record 2: .*nope\.png"):
        tokenize_chat_records(recs, tok, cfg.max_seq_len, processor=proc, media_root=str(media))
    with pytest.raises(ValueError, match="never fetched"):
        tokenize_chat_records([image_record("https://example.com/x.png", "red")], tok, cfg.max_seq_len, processor=proc)


def test_media_records_for_a_text_only_model_are_refused(tok, cfg, media):
    with pytest.raises(ValueError, match=r"record 1.*--multimodal"):
        tokenize_chat_records([image_record("red.png", "red")], tok, 256, processor=None, media_root=str(media))
    text_only = MultimodalProcessor(get_preset("tiny", tok.vocab_size))
    with pytest.raises(ValueError, match="no vision encoder"):
        tokenize_chat_records([image_record("red.png", "red")], tok, 256, processor=text_only, media_root=str(media))


def test_over_long_media_examples_are_dropped_and_never_truncated(tok, proc, cfg, media):
    recs = [image_record("red.png", "red")]
    full, _ = tokenize_chat_records(recs, tok, 4096, processor=proc, media_root=str(media))
    n = len(full[0][0])
    for truncate in (False, True):          # cutting through an image block would orphan its placeholders
        ex, dropped = tokenize_chat_records(recs, tok, n - 1, processor=proc, media_root=str(media), truncate=truncate)
        assert ex == [] and dropped == 1


def test_sft_data_refuses_media_examples_without_a_processor(tok, proc, cfg, media):
    ex, _ = tokenize_chat_records([image_record("red.png", "red")], tok, 4096, processor=proc, media_root=str(media))
    with pytest.raises(ValueError, match="MultimodalProcessor"):
        SFTData(ex, val_fraction=0.0)


# ------------------------------------------------------------------ batches
def test_batches_decode_media_in_row_order_and_text_batches_have_none(tok, proc, cfg, media):
    recs = [image_record("red.png", "red"), image_record("blue.png", "blue"), audio_record("low.wav", "low"),
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}]
    ex, _ = tokenize_chat_records(recs, tok, 4096, processor=proc, media_root=str(media))
    data = SFTData(ex, val_fraction=0.0, processor=proc)
    batch = data._collate(ex)
    assert batch["images"].shape == (2, 3, cfg.vision.image_size, cfg.vision.image_size)
    assert batch["images"][0, 0].mean() > 0.5 > -0.5 > batch["images"][0, 2].mean(), "row 0 is the red image"
    assert batch["images"][1, 2].mean() > 0.5 > -0.5 > batch["images"][1, 0].mean(), "row 1 is the blue image"
    assert len(batch["audios"]) == 1 and batch["audios"][0].numel() == 16000
    assert int((batch["input_ids"] == C.IMAGE_PAD_ID).sum()) == 2 * cfg.vision.num_tokens
    assert set(data._collate([ex[3]])) == {"input_ids", "labels"}


def test_a_mixed_batch_runs_through_the_model_with_finite_loss(tok, proc, cfg, media):
    recs = [image_record("red.png", "red"), {"messages": [{"role": "user", "content": "hi"},
                                                            {"role": "assistant", "content": "hello"}]}]
    ex, _ = tokenize_chat_records(recs, tok, 4096, processor=proc, media_root=str(media))
    torch.manual_seed(0)
    out = Transformer(cfg)(**SFTData(ex, val_fraction=0.0, processor=proc)._collate(ex))
    assert torch.isfinite(out.loss)


# ------------------------------------------------------------------ the end-to-end proof
def test_model_learns_to_read_images_and_audio_through_the_training_path(tok, proc, cfg, media, tmp_path):
    """The question text is identical for both images (and both tones), so the only way to answer is to
    use the encoder output.  Exercises: file -> encoder -> placeholder injection -> loss -> gradients
    through the encoders -> generation."""
    recs = []
    for i in range(2):
        recs += [image_record("red.png", "red"), image_record("blue.png", "blue"),
                 audio_record("low.wav", "low"), audio_record("high.wav", "high")]
    ex, dropped = tokenize_chat_records(recs, tok, cfg.max_seq_len, processor=proc, media_root=str(media))
    assert dropped == 0
    torch.manual_seed(0)
    model = Transformer(cfg)
    before = {k: v.detach().clone() for k, v in model.named_parameters() if k.startswith(("vision", "audio"))}
    # Audio converges more slowly than images (loss 0.24 after 60 steps, 0.014 after 100 on this data), so
    # train with margin and judge each modality separately: an aggregate loss would hide one of them failing.
    data = SFTData(ex, val_fraction=0.0, processor=proc)
    tcfg = TrainConfig(out_dir=str(tmp_path / "out"), max_steps=150, batch_size=4, lr=3e-3, warmup_steps=5,
                       eval_interval=0, save_interval=0, log_interval=10**6, device="cpu", resume=False)
    Trainer(model, tcfg, data, tokenizer=tok, log=lambda *_: None).train()
    model.eval()
    with torch.no_grad():
        image_loss = float(model(**data._collate([ex[0], ex[1]])).lm_loss)     # red, blue
        audio_loss = float(model(**data._collate([ex[2], ex[3]])).lm_loss)     # low, high
    assert image_loss < 0.1 and audio_loss < 0.1, (image_loss, audio_loss)    # chance would be about 0.7

    ai = TamilAI(model, tok)

    def ask(kind, name, question):
        part = {"type": kind, kind: str(media / name)}
        return ai.chat([{"role": "user", "content": [part, {"type": "text", "text": question}]}],
                       temperature=0, max_new_tokens=4).strip()

    assert ask("image", "red.png", "Colour?").startswith("red")
    assert ask("image", "blue.png", "Colour?").startswith("blu")
    assert ask("audio", "low.wav", "Pitch?").startswith("low")
    assert ask("audio", "high.wav", "Pitch?").startswith("high")
    changed = [k for k, v in before.items() if not torch.equal(v, model.get_parameter(k).detach())]
    assert len(changed) == len(before), f"encoder weights that never trained: {sorted(set(before) - set(changed))[:5]}"


# ------------------------------------------------------------------ CLI
def test_cli_trains_on_multimodal_records_and_saves_a_loadable_model(tok, media, tmp_path):
    from tamil_ai.model import load_pretrained
    tok_dir = tmp_path / "tok"
    tok.save(str(tok_dir))
    data = media / "mm.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in (image_record("red.png", "red"), image_record("blue.png", "blue"),
                                                      audio_record("low.wav", "low"), audio_record("high.wav", "high"))),
                    encoding="utf-8")
    assert run("init", "--tokenizer", tok_dir, "--size", "tiny", "--multimodal", "--out", tmp_path / "m")[0] == 0
    code, out, err = run("train", "--mode", "sft", "--model", tmp_path / "m", "--data", data, "--out", tmp_path / "t",
                         "--steps", 3, "--batch-size", 2, "--seq-len", 256, "--warmup", 1, "--eval-interval", 0,
                         "--save-interval", 3, "--device", "cpu", "--dtype", "fp32", "--val-fraction", 0)
    assert code == 0, err
    assert "4 examples (4 with images or audio; 0 skipped" in out
    assert load_pretrained(str(tmp_path / "t" / "model")).cfg.vision is not None


def test_cli_refuses_media_records_for_a_text_only_model_with_a_clear_error(tok, media, tmp_path):
    tok_dir = tmp_path / "tok"
    tok.save(str(tok_dir))
    data = media / "mm.jsonl"
    data.write_text(json.dumps(image_record("red.png", "red")), encoding="utf-8")
    assert run("init", "--tokenizer", tok_dir, "--size", "tiny", "--out", tmp_path / "m")[0] == 0
    code, _, err = run("train", "--mode", "sft", "--model", tmp_path / "m", "--data", data, "--out", tmp_path / "t",
                       "--steps", 1, "--device", "cpu")
    assert code == 2 and err.startswith("error:") and "--multimodal" in err and "Traceback" not in err
