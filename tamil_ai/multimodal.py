"""Image / audio loading and chat-message preprocessing for multimodal prompts."""

from __future__ import annotations

import base64
import io
import os
import wave
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import AudioConfig, ModelConfig, VisionConfig

_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
_STD = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def _bytes_from(src) -> Optional[bytes]:
    """bytes from raw bytes / data URI / base64 string / local path; None for arrays."""
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if isinstance(src, str):
        if src.startswith("data:"):
            return base64.b64decode(src.split(",", 1)[1], validate=False)
        if src.startswith(("http://", "https://")):
            raise ValueError("remote URLs are never fetched implicitly; download the file and pass bytes, "
                             "a path, or a base64 data URI")
        if os.path.isfile(src):
            with open(src, "rb") as f:
                return f.read()
        try:
            return base64.b64decode(src, validate=True)
        except Exception:
            raise ValueError(f"not a file, data URI or base64 payload: {src[:40]!r}") from None
    return None


def load_image(src, cfg: VisionConfig) -> torch.Tensor:
    """-> (3, S, S) float tensor, resized (bilinear, no aspect preservation) and normalised."""
    raw = _bytes_from(src)
    if raw is not None:
        try:
            from PIL import Image
        except ImportError:
            raise ImportError("decoding image files needs Pillow: pip install Pillow "
                              "(numpy arrays and tensors work without it)") from None
        arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
    elif isinstance(src, np.ndarray):
        a = src if src.ndim == 3 else src[..., None]
        if a.shape[-1] == 1:
            a = np.repeat(a, 3, axis=-1)
        t = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float()
        t = t / 255.0 if a.dtype == np.uint8 else t
    elif torch.is_tensor(src):
        t = src.float()
        if t.ndim != 3 or t.shape[0] not in (1, 3):
            raise ValueError("image tensor must have shape (3, H, W) or (1, H, W)")
        t = t.expand(3, -1, -1) if t.shape[0] == 1 else t
    else:
        try:  # PIL image object
            t = torch.from_numpy(np.asarray(src.convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0
        except Exception:
            raise TypeError(f"unsupported image source type {type(src).__name__}") from None
    s = cfg.image_size
    if t.shape[-2:] != (s, s):
        t = F.interpolate(t.unsqueeze(0), size=(s, s), mode="bilinear", align_corners=False, antialias=True)[0]
    return (t.clamp(0, 1) - _MEAN) / _STD


def load_audio(src, cfg: AudioConfig) -> torch.Tensor:
    """-> (n,) mono float32 waveform in [-1, 1] at ``cfg.sample_rate``."""
    raw = _bytes_from(src)
    if raw is not None:
        try:
            with wave.open(io.BytesIO(raw), "rb") as w:
                ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
                frames = w.readframes(n)
        except wave.Error as e:
            raise ValueError(f"only PCM WAV audio is supported without extra libraries ({e})") from None
        if width == 1:
            x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 4:
            x = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported WAV sample width {width * 8} bits")
        wave_t = torch.from_numpy(x.reshape(-1, ch).mean(axis=1))
    else:
        wave_t = torch.as_tensor(np.asarray(src), dtype=torch.float32) if not torch.is_tensor(src) else src.float()
        if wave_t.ndim == 2:
            wave_t = wave_t.mean(dim=0 if wave_t.shape[0] < wave_t.shape[1] else 1)
        rate = cfg.sample_rate
    if wave_t.numel() == 0:
        raise ValueError("audio clip is empty")
    if rate != cfg.sample_rate:
        new_len = max(1, int(round(wave_t.numel() * cfg.sample_rate / rate)))
        wave_t = F.interpolate(wave_t.view(1, 1, -1), size=new_len, mode="linear", align_corners=False)[0, 0]
    return wave_t.clamp(-1, 1)[: cfg.max_samples]


def normalise_part(part: dict) -> tuple[str, object]:
    """-> ``(kind, reference)`` for one content part, accepting both this library's shapes
    (``image`` / ``audio``) and OpenAI's (``image_url`` / ``input_audio``).  ``kind`` is
    ``"image"``, ``"audio"`` or ``"text"`` (reference ``None``: not media)."""
    kind = part.get("type", "text")
    if kind == "image_url":                    # {"image_url": {"url": ...}} or {"image_url": "..."}
        ref = part.get("image_url")
        return "image", ref.get("url") if isinstance(ref, dict) else ref
    if kind == "input_audio":                  # {"input_audio": {"data": <base64>, "format": "wav"}}
        ref = part.get("input_audio") or {}
        if ref.get("format", "wav") != "wav":
            raise ValueError("only WAV audio is supported")
        return "audio", ref.get("data")
    if kind == "image":
        return "image", part.get("image", part.get("data"))
    if kind == "audio":
        return "audio", part.get("audio", part.get("data"))
    return "text", None


def has_media(messages) -> bool:
    return any(isinstance(m.get("content"), list) and any(normalise_part(p)[0] != "text" for p in m["content"])
               for m in messages)


def _resolve(ref, root: Optional[str]):
    """A relative file reference is looked up next to the dataset file (``root``)."""
    if root and isinstance(ref, str) and not ref.startswith(("data:", "http://", "https://")) \
            and not os.path.isabs(ref) and os.path.isfile(os.path.join(root, ref)):
        return os.path.join(root, ref)
    return ref


class MultimodalProcessor:
    """Expands image / audio content parts into placeholder tokens and collects the tensors."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def process(self, messages: list[dict]):
        """-> ``(messages_with_token_counts, images (N,3,S,S) | None, audios list | None)``."""
        images: list[torch.Tensor] = []
        audios: list[torch.Tensor] = []
        out = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                out.append(m)
                continue
            parts = []
            for part in content:
                kind, ref = normalise_part(part)
                if kind == "image":
                    if self.cfg.vision is None:
                        raise ValueError("this model has no vision encoder; build it with --multimodal")
                    images.append(load_image(ref, self.cfg.vision))
                    parts.append({"type": "image", "num_tokens": self.cfg.vision.num_tokens})
                elif kind == "audio":
                    if self.cfg.audio is None:
                        raise ValueError("this model has no audio encoder; build it with --multimodal")
                    w = load_audio(ref, self.cfg.audio)
                    audios.append(w)
                    parts.append({"type": "audio", "num_tokens": self.cfg.audio.num_tokens(w.numel())})
                else:
                    parts.append(part)
            out.append({**m, "content": parts})
        return out, (torch.stack(images) if images else None), (audios or None)

    # ---------------------------------------------------------------- training-time use
    def plan(self, messages: list[dict], media_root: Optional[str] = None):
        """Like :meth:`process`, but images are not decoded: -> ``(messages_with_token_counts, media)``
        where ``media`` lists ``("image" | "audio", reference)`` in prompt order.  References are
        validated now, so a bad path fails when a dataset is tokenised rather than hours into
        training.  Audio is decoded once, only to count its tokens."""
        media: list[tuple[str, object]] = []
        out = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                out.append(m)
                continue
            parts = []
            for part in content:
                kind, ref = normalise_part(part)
                if kind == "image":
                    if self.cfg.vision is None:
                        raise ValueError("this model has no vision encoder; build it with --multimodal")
                    ref = _resolve(ref, media_root)
                    if not (isinstance(ref, str) and (ref.startswith("data:") or os.path.isfile(ref))):
                        _bytes_from(ref)                  # raises a clear error for bad paths and URLs
                    try:
                        import PIL  # noqa: F401
                    except ImportError:
                        raise ImportError("training on image files needs Pillow: pip install Pillow") from None
                    media.append(("image", ref))
                    parts.append({"type": "image", "num_tokens": self.cfg.vision.num_tokens})
                elif kind == "audio":
                    if self.cfg.audio is None:
                        raise ValueError("this model has no audio encoder; build it with --multimodal")
                    ref = _resolve(ref, media_root)
                    n = load_audio(ref, self.cfg.audio).numel()
                    media.append(("audio", ref))
                    parts.append({"type": "audio", "num_tokens": self.cfg.audio.num_tokens(n)})
                else:
                    parts.append(part)
            out.append({**m, "content": parts})
        return out, media

    def load_media(self, media: list[tuple[str, object]]):
        """Decode the references from :meth:`plan` -> ``(images (N,3,S,S) | None, audios list | None)``."""
        images = [load_image(r, self.cfg.vision) for k, r in media if k == "image"]
        audios = [load_audio(r, self.cfg.audio) for k, r in media if k == "audio"]
        return (torch.stack(images) if images else None), (audios or None)
