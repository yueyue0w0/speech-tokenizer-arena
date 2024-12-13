"""A trivial mu-law style codec, for sanity testing the harness.

Quantizes the waveform itself — not a learned codec, but it's complete:
encode -> decode, and bps is well-defined.
"""
from __future__ import annotations

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("mulaw")
class MuLawCodec(BaseCodec):
    """8-bit mu-law companding."""

    expected_sample_rate = 16000
    n_codebooks = 1
    codebook_size = 256

    def __init__(self, sample_rate: int = 16000, mu: int = 255, **kw):
        super().__init__(**kw)
        self.expected_sample_rate = sample_rate
        self.mu = mu
        self.frame_rate_hz = float(sample_rate)  # one code per sample

    def _encode_arr(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -1.0, 1.0)
        compressed = np.sign(x) * np.log1p(self.mu * np.abs(x)) / np.log1p(self.mu)
        return ((compressed + 1) / 2 * self.mu + 0.5).astype(np.int32)

    def _decode_arr(self, codes: np.ndarray) -> np.ndarray:
        x = codes.astype(np.float32) / self.mu * 2 - 1
        return np.sign(x) * (1 / self.mu) * (np.power(1 + self.mu, np.abs(x)) - 1)

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        if clip.sample_rate != self.expected_sample_rate:
            raise ValueError(
                f"{self.name} expects {self.expected_sample_rate} Hz, "
                f"got {clip.sample_rate}")
        codes = self._encode_arr(clip.waveform)[None, :]
        return TokenizedAudio(
            codes=codes, sample_rate=clip.sample_rate,
            frame_rate=float(clip.sample_rate),
            n_codebooks=1, codebook_size=self.codebook_size,
            raw_bits_per_second=8 * clip.sample_rate,
            meta={"name": clip.name, "codec": self.name},
        )

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        wav = self._decode_arr(tokens.codes[0])
        return AudioClip(waveform=wav.astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))
