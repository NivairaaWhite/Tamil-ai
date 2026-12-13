"""Launched by tests/test_training.py under torchrun (2 CPU processes, gloo backend)."""
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tamil_ai.config import get_preset  # noqa: E402
from tamil_ai.model import Transformer  # noqa: E402
from tamil_ai.tokenizer import TamilTokenizer  # noqa: E402
from tamil_ai.training import PretrainSource, TrainConfig, Trainer  # noqa: E402

data_dir, out_dir, variant = sys.argv[1], sys.argv[2], sys.argv[3]
moe = variant == "moe"
tok = TamilTokenizer.load(data_dir)
torch.manual_seed(0)
cfg = TrainConfig(out_dir=out_dir, max_steps=4, batch_size=2, grad_accum=2, lr=1e-3, warmup_steps=1,
                  eval_interval=0, save_interval=0, log_interval=1, device="cpu", resume=False)

if variant == "mm":
    # Worst case for DDP with modality encoders: rank 0 always trains on an image example and rank 1 only on
    # text, so the vision encoder gets gradients on one rank and none on the other.
    from tamil_ai.data import SFTData, tokenize_chat_records  # noqa: E402
    from tamil_ai.multimodal import MultimodalProcessor  # noqa: E402

    mcfg = get_preset("tiny", tok.vocab_size, multimodal=True)
    model = Transformer(mcfg)
    proc = MultimodalProcessor(mcfg)
    media_dir = sys.argv[4]
    recs = [{"messages": [{"role": "user", "content": [{"type": "image", "image": "red.png"}, {"type": "text", "text": "Colour?"}]},
                          {"role": "assistant", "content": "red"}]},
            {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]}]
    examples, _ = tokenize_chat_records(recs, tok, mcfg.max_seq_len, processor=proc, media_root=media_dir)
    data = SFTData(examples, val_fraction=0.0, processor=proc)

    class RankSplit:
        def get_batch(self, split, step, rank, world, micro, batch_size, accum=1):
            return data._collate([examples[rank % 2]] * batch_size)

    source = RankSplit()
else:
    model = Transformer(get_preset("tiny", tok.vocab_size, moe=moe))
    source = PretrainSource(data_dir, seq_len=32)

trainer = Trainer(model, cfg, source, tokenizer=tok)
summary = trainer.train()
h = hashlib.sha256()
for _, p in sorted(trainer.raw_model.named_parameters()):
    h.update(p.detach().cpu().numpy().tobytes())
with open(os.path.join(out_dir, f"rank{trainer.info.rank}.txt"), "w") as f:
    f.write(f"{h.hexdigest()} {summary['final_loss']} {trainer.info.world}")
