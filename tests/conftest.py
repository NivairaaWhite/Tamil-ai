import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

torch.manual_seed(0)

from tamil_ai.config import get_preset  # noqa: E402
from tamil_ai.data import seed_path  # noqa: E402
from tamil_ai.model import Transformer  # noqa: E402
from tamil_ai.tokenizer import train_tokenizer  # noqa: E402


def seed_texts():
    texts = []
    for name in ("tamil_seed.txt", "english_seed.txt"):
        with open(seed_path(name), encoding="utf-8") as f:
            texts.extend(f.read().split("\n\n"))
    return texts


@pytest.fixture(scope="session")
def tok():
    return train_tokenizer(seed_texts(), vocab_size=800)


@pytest.fixture(scope="session")
def tiny_cfg(tok):
    return get_preset("tiny", tok.vocab_size)


@pytest.fixture()
def tiny_model(tiny_cfg):
    torch.manual_seed(0)
    return Transformer(tiny_cfg).eval()
