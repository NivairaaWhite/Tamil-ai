"""Fixed token-id layout shared by the tokenizer, model and generation code.

Layout of the vocabulary (never changes between tokenizers, so checkpoints,
chat templates and multimodal placeholders stay valid when merges change):

    [0, 32)      special tokens
    [32, 288)    raw bytes 0x00..0xFF (lossless fallback for any text)
    [288, 416)   the 128 code points of the Unicode Tamil block (U+0B80..U+0BFF)
    [416, ...)   learned BPE merges
"""

SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|end|>",
    "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>",
    "<|think|>", "<|/think|>",
    "<|image|>", "<|/image|>", "<|image_pad|>",
    "<|audio|>", "<|/audio|>", "<|audio_pad|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
] + [f"<|reserved_{i}|>" for i in range(8)]

N_SPECIAL = 32
assert len(SPECIAL_TOKENS) == N_SPECIAL

SPECIAL_ID = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}

PAD_ID = SPECIAL_ID["<|pad|>"]
BOS_ID = SPECIAL_ID["<|bos|>"]
EOS_ID = SPECIAL_ID["<|eos|>"]
UNK_ID = SPECIAL_ID["<|unk|>"]
SYSTEM_ID = SPECIAL_ID["<|system|>"]
USER_ID = SPECIAL_ID["<|user|>"]
ASSISTANT_ID = SPECIAL_ID["<|assistant|>"]
TOOL_ID = SPECIAL_ID["<|tool|>"]
END_ID = SPECIAL_ID["<|end|>"]
TOOL_CALL_ID = SPECIAL_ID["<|tool_call|>"]
TOOL_CALL_END_ID = SPECIAL_ID["<|/tool_call|>"]
TOOL_RESULT_ID = SPECIAL_ID["<|tool_result|>"]
TOOL_RESULT_END_ID = SPECIAL_ID["<|/tool_result|>"]
THINK_ID = SPECIAL_ID["<|think|>"]
THINK_END_ID = SPECIAL_ID["<|/think|>"]
IMAGE_ID = SPECIAL_ID["<|image|>"]
IMAGE_END_ID = SPECIAL_ID["<|/image|>"]
IMAGE_PAD_ID = SPECIAL_ID["<|image_pad|>"]
AUDIO_ID = SPECIAL_ID["<|audio|>"]
AUDIO_END_ID = SPECIAL_ID["<|/audio|>"]
AUDIO_PAD_ID = SPECIAL_ID["<|audio_pad|>"]
FIM_PREFIX_ID = SPECIAL_ID["<|fim_prefix|>"]
FIM_MIDDLE_ID = SPECIAL_ID["<|fim_middle|>"]
FIM_SUFFIX_ID = SPECIAL_ID["<|fim_suffix|>"]

# Tokens that end an assistant turn during generation.
DEFAULT_STOP_IDS = (END_ID, EOS_ID)

# Specials a model must never emit while sampling (role markers, media
# placeholders, padding).  END, EOS, tool-call, think and FIM tokens stay allowed.
FORBIDDEN_OUTPUT_IDS = tuple(
    sorted(
        {PAD_ID, BOS_ID, UNK_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID, TOOL_ID,
         TOOL_RESULT_ID, TOOL_RESULT_END_ID, IMAGE_ID, IMAGE_END_ID, IMAGE_PAD_ID,
         AUDIO_ID, AUDIO_END_ID, AUDIO_PAD_ID}
        | set(range(24, 32))
    )
)

BYTE_OFFSET = N_SPECIAL                      # 32
TAMIL_START = 0x0B80
TAMIL_END = 0x0BFF                           # inclusive
TAMIL_SIZE = TAMIL_END - TAMIL_START + 1     # 128
TAMIL_OFFSET = BYTE_OFFSET + 256             # 288
MERGE_OFFSET = TAMIL_OFFSET + TAMIL_SIZE     # 416

DEFAULT_SYSTEM_PROMPT = (
    "You are Tamil AI, a helpful, honest and careful assistant. You are fluent in "
    "Tamil (தமிழ்) and English. Reply in the language the user writes in, unless asked "
    "otherwise. If you are not sure about something, say so."
)
