import os

from .memmap import MemmapTokens, TokenWriter, dtype_for_vocab, load_meta, open_split
from .prepare import iter_documents, prepare_pretraining_data
from .sft import PreferenceData, SFTData, load_jsonl, tokenize_chat_records

SEED_DIR = os.path.join(os.path.dirname(__file__), "seed")


def seed_path(name: str) -> str:
    return os.path.join(SEED_DIR, name)


__all__ = [
    "MemmapTokens", "PreferenceData", "SEED_DIR", "SFTData", "TokenWriter", "dtype_for_vocab",
    "iter_documents", "load_jsonl", "load_meta", "open_split", "prepare_pretraining_data",
    "seed_path", "tokenize_chat_records",
]
