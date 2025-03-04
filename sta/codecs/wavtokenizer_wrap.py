"""WavTokenizer wrapper.

Source: https://github.com/jishengpeng/WavTokenizer
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("wavtokenizer")
class WavTokenizerCodec(BaseCodec):
    expected_sample_rate = 24000
    n_codebooks = 1
    codebook_size = 4096
    frame_rate_hz = 75.0

    def __init__(self, config_path: str, ckpt_path: str,
                 device: str = "cpu", **kwargs: Any):
        super().__init__(**kwargs)
        try:
            import torch
            from wavtokenizer.encoder.utils import convert_audio  # noqa
            from wavtokenizer.decoder.pretrained import WavTokenizer as _WT
        except ImportError as e:
            raise ImportError(
                "wavtokenizer wrapper needs the `wavtokenizer` package."
            ) from e
        self._torch = torch
        self.model = _WT.from_pretrained0802(config_path, ckpt_path).to(device).eval()
        self.device = device

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        torch = self._torch
        wav = torch.from_numpy(clip.waveform).unsqueeze(0).to(self.device)
        bandwidth_id = torch.tensor([0]).to(self.device)
        with torch.no_grad():
            _, codes = self.model.encode_infer(wav, bandwidth_id=bandwidth_id)
        codes_np = codes[0].cpu().numpy().astype(np.int32)
        if codes_np.ndim == 1:
            codes_np = codes_np[None, :]
        return TokenizedAudio(
            codes=codes_np, sample_rate=clip.sample_rate,
            frame_rate=self.frame_rate_hz,
            n_codebooks=codes_np.shape[0], codebook_size=self.codebook_size,
            meta={"name": clip.name, "codec": self.name},
        )

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        torch = self._torch
        codes = torch.from_numpy(tokens.codes).long().unsqueeze(0).to(self.device)
        bandwidth_id = torch.tensor([0]).to(self.device)
        with torch.no_grad():
            features = self.model.codes_to_features(codes)
            wav = self.model.decode(features, bandwidth_id=bandwidth_id)
        return AudioClip(waveform=wav[0].cpu().numpy().astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))
