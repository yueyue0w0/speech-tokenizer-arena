"""Descript Audio Codec (DAC) wrapper.

Requires `descript-audio-codec` (https://github.com/descriptinc/descript-audio-codec).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


_SR_TO_FRAME_RATE = {16000: 50.0, 24000: 75.0, 44100: 86.0}


@register("dac")
class DACCodec(BaseCodec):
    """Wrapper for descript-audio-codec."""

    n_codebooks = 9
    codebook_size = 1024

    def __init__(
        self,
        model_type: str = "16khz",
        n_quantizers: int | None = None,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        try:
            import torch
            import dac
        except ImportError as e:
            raise ImportError(
                "DAC backend needs `dac` and `torch`. "
                "pip install descript-audio-codec") from e
        self._torch = torch

        path = dac.utils.download(model_type=model_type)
        self.model = dac.DAC.load(path).to(device).eval()
        self.device = device
        self.expected_sample_rate = self.model.sample_rate
        self.n_codebooks = (n_quantizers
                            if n_quantizers else self.model.n_codebooks)
        # DAC frame rates: 16k->50, 24k->75, 44.1k->86 (computed from compression)
        self.frame_rate_hz = _SR_TO_FRAME_RATE.get(
            self.expected_sample_rate, 50.0)
        self.n_quantizers = n_quantizers

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        torch = self._torch
        if clip.sample_rate != self.expected_sample_rate:
            raise ValueError(
                f"DAC expects {self.expected_sample_rate} Hz, "
                f"got {clip.sample_rate}")
        wav = torch.from_numpy(clip.waveform).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            z, codes, *_ = self.model.encode(
                wav, n_quantizers=self.n_quantizers)
        codes_np = codes[0].cpu().numpy().astype(np.int32)
        return TokenizedAudio(
            codes=codes_np, sample_rate=clip.sample_rate,
            frame_rate=self.frame_rate_hz,
            n_codebooks=codes_np.shape[0],
            codebook_size=self.codebook_size,
            meta={"name": clip.name, "codec": self.name},
        )

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        torch = self._torch
        codes = torch.from_numpy(tokens.codes).long().unsqueeze(0).to(self.device)
        with torch.no_grad():
            z = self.model.quantizer.from_codes(codes)[0]
            wav = self.model.decode(z)
        wav_np = wav[0, 0].cpu().numpy()
        return AudioClip(waveform=wav_np.astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))
