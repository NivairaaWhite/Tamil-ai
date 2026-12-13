"""Write a tiny image + audio chat dataset you can fine-tune a --multimodal model on.

    python examples/make_multimodal_example.py out/
    tamil-ai init --tokenizer run/tok --size tiny --multimodal --out run/mm
    tamil-ai train --mode sft --model run/mm --data out/multimodal.jsonl --out run/mm-sft --steps 150 \
        --batch-size 4 --lr 3e-3 --warmup 5 --val-fraction 0 --device cpu

Red or blue pictures and low or high tones are the easiest possible task; the point is the file format:
`image` / `audio` parts reference files (paths are resolved next to the .jsonl) or data: URIs.
Needs Pillow for the pictures.
"""
import json
import math
import os
import sys
import wave

from PIL import Image


def main(out: str) -> None:
    os.makedirs(out, exist_ok=True)
    rows = []
    for i, (name, rgb) in enumerate([("red", (220, 30, 30)), ("blue", (30, 30, 220))] * 2):
        path = f"{name}{i}.png"
        Image.new("RGB", (64, 64), rgb).save(os.path.join(out, path))
        rows.append({"messages": [
            {"role": "user", "content": [{"type": "image", "image": path}, {"type": "text", "text": "Colour?"}]},
            {"role": "assistant", "content": name}]})
    for i, (name, hz) in enumerate([("low", 200), ("high", 2000)] * 2):
        path = f"{name}{i}.wav"
        with wave.open(os.path.join(out, path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"".join(int(12000 * math.sin(2 * math.pi * hz * t / 16000)).to_bytes(2, "little", signed=True)
                                   for t in range(16000)))
        rows.append({"messages": [
            {"role": "user", "content": [{"type": "audio", "audio": path}, {"type": "text", "text": "Pitch?"}]},
            {"role": "assistant", "content": name}]})
    with open(os.path.join(out, "multimodal.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"wrote {len(rows)} records and their media to {out}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "multimodal-example")
