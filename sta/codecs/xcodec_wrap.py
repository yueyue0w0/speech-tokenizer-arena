"""X-Codec wrapper.

Source: https://github.com/zhenye234/xcodec
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("xcodec")
class XCodecCodec(BaseCodec):
    expected_sample_rate = 16000
    n_codebooks = 1
    codebook_size = 1024
    frame_rate_hz = 50.0

    def __init__(self, ckpt_path: str, device: str = "cpu", **kwargs: Any):
        super().__init__(**kwargs)
        try:
            import torch
        except ImportError as e:
            raise ImportError("xcodec wrapper needs torch") from e
        self._torch = torch
        self.device = device
        # We expect the user to bring their own loader function:
        # set sta.codecs.xcodec_wrap.load_xcodec = <your loader>
        if load_xcodec is None:
            raise RuntimeError(
                "xcodec loader not registered. "
                "Set sta.codecs.xcodec_wrap.load_xcodec = your_loader_fn")
        self.model = load_xcodec(ckpt_path).to(device).eval()

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        torch = self._torch
        wav = torch.from_numpy(clip.waveform).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            codes = self.model.encode(wav)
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
        with torch.no_grad():
            wav = self.model.decode(codes)
        return AudioClip(waveform=wav[0, 0].cpu().numpy().astype(np.float32),
                         sample_rate=tokens.sample_rate,
                         name=tokens.meta.get("name", ""))


load_xcodec = None  # users plug in their own loader
