"""RepCodec wrapper.

Source: https://github.com/mct10/RepCodec

RepCodec works on hidden states from a pretrained SSL model (e.g. HuBERT, WavLM)
rather than directly on waveforms — so encoding requires both the SSL backbone
and the RepCodec quantizer. This wrapper assumes the user already has both
loaded and provides a `feat_extractor` callable.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import register
from .base import BaseCodec
from ..types import AudioClip, TokenizedAudio


@register("repcodec")
class RepCodecCodec(BaseCodec):
    expected_sample_rate = 16000
    n_codebooks = 1
    codebook_size = 1024
    frame_rate_hz = 50.0

    def __init__(
        self,
        ckpt_path: str,
        feat_extractor: Callable[[np.ndarray, int], "np.ndarray"] | None = None,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        try:
            import torch
            from repcodec.RepCodec import RepCodec
        except ImportError as e:
            raise ImportError("repcodec wrapper needs the `repcodec` package") from e
        self._torch = torch
        self.feat_extractor = feat_extractor
        if feat_extractor is None:
            raise ValueError(
                "RepCodec requires a `feat_extractor` callable that maps "
                "(waveform, sr) -> (T, D) SSL hidden states.")
        sd = torch.load(ckpt_path, map_location="cpu")
        self.model = RepCodec().to(device).eval()
        self.model.load_state_dict(sd["model"], strict=False)
        self.device = device

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        torch = self._torch
        feats = self.feat_extractor(clip.waveform, clip.sample_rate)
        x = torch.from_numpy(feats).float().unsqueeze(0).transpose(1, 2).to(self.device)
        with torch.no_grad():
            x = self.model.encoder(x)
            x = self.model.projector(x)
            _, codes, *_ = self.model.quantizer(x)
        codes_np = codes[0].cpu().numpy().astype(np.int32)
        if codes_np.ndim == 1:
            codes_np = codes_np[None, :]
        return TokenizedAudio(
            codes=codes_np, sample_rate=clip.sample_rate,
            frame_rate=self.frame_rate_hz,
            n_codebooks=codes_np.shape[0], codebook_size=self.codebook_size,
            meta={"name": clip.name, "codec": self.name},
        )
    # decode intentionally NOT implemented — RepCodec is encode-only by design
