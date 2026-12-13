"""Vision and audio encoders that project into the language model's embedding space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AudioConfig, VisionConfig
from .layers import EncoderBlock, sinusoidal_positions


class VisionEncoder(nn.Module):
    """ViT: patchify, transformer, then merge ``merge x merge`` neighbouring patches
    into one token and project to the LM width."""

    def __init__(self, cfg: VisionConfig, out_dim: int):
        super().__init__()
        self.cfg = cfg
        self.patch = nn.Conv2d(cfg.in_channels, cfg.dim, cfg.patch_size, cfg.patch_size)
        n = (cfg.image_size // cfg.patch_size) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList(EncoderBlock(cfg.dim, cfg.n_heads, cfg.mlp_ratio) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.dim)
        m = cfg.merge
        self.proj = nn.Sequential(nn.Linear(cfg.dim * m * m, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (B, C, H, W) normalised floats -> (B, num_tokens, out_dim)."""
        c = self.cfg
        if pixels.shape[-2:] != (c.image_size, c.image_size):
            raise ValueError(f"expected {c.image_size}x{c.image_size} images, got {tuple(pixels.shape[-2:])}")
        x = self.patch(pixels)
        B, D, h, w = x.shape
        x = x.flatten(2).transpose(1, 2) + self.pos
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        m = c.merge
        x = x.reshape(B, h // m, m, w // m, m, D).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, (h // m) * (w // m), m * m * D)
        return self.proj(x)


def mel_filterbank(n_mels: int, n_fft: int, sample_rate: int) -> torch.Tensor:
    """Triangular mel filterbank on the HTK scale, shape (n_mels, n_fft // 2 + 1)."""
    def hz_to_mel(f):
        return 2595.0 * torch.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0, sample_rate / 2, n_freqs)
    pts = mel_to_hz(torch.linspace(float(hz_to_mel(torch.tensor(0.0))),
                                   float(hz_to_mel(torch.tensor(sample_rate / 2))), n_mels + 2))
    fb = torch.zeros(n_mels, n_freqs)
    for i in range(n_mels):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / (mid - lo).clamp(min=1e-8)
        down = (hi - freqs) / (hi - mid).clamp(min=1e-8)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def log_mel_spectrogram(wave: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
    """wave: (n,) float in [-1, 1] -> (n_mels, frames) with frames == max(1, n // hop)."""
    wave = wave[: cfg.max_samples]
    n = wave.numel()
    frames = max(1, n // cfg.hop_length)  # must match AudioConfig.num_tokens
    min_len = max(cfg.hop_length, cfg.n_fft // 2 + 1)  # center=True reflect padding needs > n_fft // 2 samples
    if n < min_len:
        wave = F.pad(wave, (0, min_len - n))
    window = torch.hann_window(cfg.n_fft, device=wave.device)
    spec = torch.stft(wave, cfg.n_fft, cfg.hop_length, window=window, center=True, return_complex=True)
    power = spec.abs().pow(2)[:, :frames]
    fb = mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sample_rate).to(wave.device)
    mel = torch.log10((fb @ power).clamp(min=1e-10))
    mel = torch.maximum(mel, mel.max() - 8.0)
    return (mel + 4.0) / 4.0


class AudioEncoder(nn.Module):
    """Log-mel -> conv stem (stride 2) -> transformer -> frame stacking -> projection."""

    def __init__(self, cfg: AudioConfig, out_dim: int):
        super().__init__()
        self.cfg = cfg
        self.conv1 = nn.Conv1d(cfg.n_mels, cfg.dim, 3, padding=1)
        self.conv2 = nn.Conv1d(cfg.dim, cfg.dim, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList(EncoderBlock(cfg.dim, cfg.n_heads) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.dim)
        self.proj = nn.Sequential(nn.Linear(cfg.dim * cfg.stack, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, waveforms: list[torch.Tensor]) -> list[torch.Tensor]:
        """One (num_tokens_i, out_dim) tensor per clip; ``num_tokens_i`` equals
        ``AudioConfig.num_tokens(len(clip))``."""
        outs = []
        dev = self.conv1.weight.device
        for wave in waveforms:
            mel = log_mel_spectrogram(wave.to(dev).float(), self.cfg).to(self.conv1.weight.dtype)
            x = F.gelu(self.conv1(mel.unsqueeze(0)))
            x = F.gelu(self.conv2(x)).transpose(1, 2)
            x = x + sinusoidal_positions(x.shape[1], x.shape[2], x.device).to(x.dtype)
            for blk in self.blocks:
                x = blk(x)
            x = self.norm(x)
            s = self.cfg.stack
            pad = (-x.shape[1]) % s
            if pad:
                x = F.pad(x, (0, 0, 0, pad))
            x = x.reshape(1, x.shape[1] // s, x.shape[2] * s)
            outs.append(self.proj(x)[0])
        return outs
