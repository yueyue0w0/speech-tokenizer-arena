"""Base interface for codecs / tokenizers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..types import AudioClip, TokenizedAudio


class BaseCodec(ABC):
    """A codec encodes audio -> discrete tokens, and (optionally) decodes back."""

    name: str = "base"
    expected_sample_rate: int = 16000
    n_codebooks: int = 1
    codebook_size: int = 1024
    frame_rate_hz: float = 50.0  # codes per second per codebook

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    @abstractmethod
    def encode(self, clip: AudioClip) -> TokenizedAudio: ...

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        raise NotImplementedError(f"{self.name} is encode-only")

    def supports_decode(self) -> bool:
        try:
            return self.decode.__func__ is not BaseCodec.decode
        except AttributeError:
            return False

    def bits_per_second(self) -> float:
        bits_per_code = float(np.log2(self.codebook_size))
        return self.n_codebooks * self.frame_rate_hz * bits_per_code

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(name={self.name}, "
                f"bps={self.bits_per_second():.1f})")
