"""SpeechTokenizer wrapper.

Source: https://github.com/ZhangXInFD/SpeechTokenizer
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("speechtokenizer")
class SpeechTokenizerCodec(BaseCodec):
    expected_sample_rate = 16000
    n_codebooks = 8
    codebook_size = 1024
    frame_rate_hz = 50.0

    def __init__(
        self,
        config_path: str,
        ckpt_path: str,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        try:
            import torch
            from speechtokenizer import SpeechTokenizer
        except ImportError as e:
            raise ImportError(
                "SpeechTokenizer wrapper needs the `speechtokenizer` package."
            ) from e
        self._torch = torch
        self.model = SpeechTokenizer.load_from_checkpoint(
            config_path, ckpt_path).to(device).eval()
        self.device = device

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        torch = self._torch
        wav = torch.from_numpy(clip.waveform).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            codes = self.model.encode(wav)  # (n_q, B, T)
        codes = codes[:, 0, :].cpu().numpy().astype(np.int32)
        return TokenizedAudio(
            codes=codes, sample_rate=clip.sample_rate,
            frame_rate=self.frame_rate_hz,
            n_codebooks=codes.shape[0], codebook_size=self.codebook_size,
            meta={"name": clip.name, "codec": self.name},
        )

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        torch = self._torch
        codes = (torch.from_numpy(tokens.codes).long()
                 .unsqueeze(1).to(self.device))
        with torch.no_grad():
            wav = self.model.decode(codes)
        return AudioClip(waveform=wav[0, 0].cpu().numpy().astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))
