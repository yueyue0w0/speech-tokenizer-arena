"""Mimi (Kyutai) codec wrapper.

Source: https://huggingface.co/kyutai/mimi
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("mimi")
class MimiCodec(BaseCodec):
    expected_sample_rate = 24000
    n_codebooks = 8
    codebook_size = 2048
    frame_rate_hz = 12.5

    def __init__(self, model_path: str = "kyutai/mimi",
                 device: str = "cpu", **kw: Any):
        super().__init__(**kw)
        try:
            import torch
            from transformers import MimiModel, AutoFeatureExtractor
        except ImportError as e:
            raise ImportError("mimi wrapper needs transformers") from e
        self._torch = torch
        self.feat = AutoFeatureExtractor.from_pretrained(model_path)
        self.model = MimiModel.from_pretrained(model_path).to(device).eval()
        self.device = device

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        torch = self._torch
        inputs = self.feat(raw_audio=clip.waveform,
                           sampling_rate=clip.sample_rate,
                           return_tensors="pt").to(self.device)
        with torch.no_grad():
            codes = self.model.encode(inputs["input_values"]).audio_codes
        codes_np = codes[0].cpu().numpy().astype(np.int32)
        return TokenizedAudio(
            codes=codes_np, sample_rate=clip.sample_rate,
            frame_rate=self.frame_rate_hz,
            n_codebooks=codes_np.shape[0], codebook_size=self.codebook_size,
            meta={"name": clip.name, "codec": self.name},
        )

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        torch = self._torch
        codes = torch.from_numpy(tokens.codes).long().unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model.decode(codes)
        return AudioClip(waveform=out.audio_values[0, 0].cpu().numpy().astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))
