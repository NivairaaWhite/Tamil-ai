"""Tamil AI: a general-purpose, Tamil-first multimodal language model stack.

Importing the package is cheap; heavy modules (torch) load on first use.
"""

__version__ = "0.1.0"

_LAZY = {
    "TamilAI": ("tamil_ai.api", "TamilAI"),
    "TamilTokenizer": ("tamil_ai.tokenizer", "TamilTokenizer"),
    "train_tokenizer": ("tamil_ai.tokenizer", "train_tokenizer"),
    "ModelConfig": ("tamil_ai.config", "ModelConfig"),
    "Transformer": ("tamil_ai.model", "Transformer"),
    "SamplingParams": ("tamil_ai.generation", "SamplingParams"),
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module 'tamil_ai' has no attribute {name!r}")
