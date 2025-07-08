"""Encodec wrapper (Meta's residual VQ codec).

Light dependency: imports happen lazily inside __init__ so the rest of
the package works without `transformers`/`encodec` installed.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("encodec")
class EncodecCodec(BaseCodec):
    """Wraps facebook/encodec via the HuggingFace transformers integration."""

    expected_sample_rate = 24000
    n_codebooks = 8     # depends on bandwidth, see __init__
    codebook_size = 1024
    frame_rate_hz = 75.0  # 24kHz / 320

    def __init__(
        self,
        model_path: str = "facebook/encodec_24khz",
        bandwidth: float = 6.0,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        try:
            import torch
            from transformers import AutoProcessor, EncodecModel
        except ImportError as e:
            raise ImportError(
                "encodec backend needs `torch` and `transformers`") from e
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = EncodecModel.from_pretrained(model_path).to(device).eval()
        self.bandwidth = bandwidth
        self.device = device
        # bandwidth -> n_codebooks lookup (24kHz model)
        bw2cb = {1.5: 2, 3.0: 4, 6.0: 8, 12.0: 16, 24.0: 32}
        self.n_codebooks = bw2cb.get(bandwidth, 8)

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        if clip.sample_rate != self.expected_sample_rate:
            raise ValueError(
                f"encodec_24khz expects 24000 Hz, got {clip.sample_rate}")
        torch = self._torch
        with torch.no_grad():
            inputs = self.processor(
                raw_audio=clip.waveform, sampling_rate=clip.sample_rate,
                return_tensors="pt",
            ).to(self.device)
            out = self.model.encode(
                inputs["input_values"], inputs["padding_mask"],
                bandwidth=self.bandwidth,
            )
        # codes: (B, n_codebooks, T) — strip the batch dim
        # audio_codes shape: (n_chunks, B, n_codebooks, T) — single chunk inference
        codes = out.audio_codes[0, 0].cpu().numpy().astype(np.int32)
        return TokenizedAudio(
            codes=codes, sample_rate=clip.sample_rate,
            frame_rate=self.frame_rate_hz,
            n_codebooks=self.n_codebooks, codebook_size=self.codebook_size,
            raw_bits_per_second=self.bandwidth * 1000,
            meta={"name": clip.name, "codec": self.name,
                  "bandwidth": self.bandwidth},
        )

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        torch = self._torch
        codes = torch.from_numpy(tokens.codes).long().unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model.decode(codes, audio_scales=[None])
        wav = out.audio_values[0, 0].cpu().numpy()
        return AudioClip(waveform=wav.astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))
