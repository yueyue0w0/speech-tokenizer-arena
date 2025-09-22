"""Codec registry — same pattern as the model registry in mm-reason-bench."""
from __future__ import annotations

from typing import Callable, Type

from .base import BaseCodec


_REGISTRY: dict[str, Type[BaseCodec]] = {}


def register(name: str) -> Callable[[Type[BaseCodec]], Type[BaseCodec]]:
    def deco(cls: Type[BaseCodec]) -> Type[BaseCodec]:
        if name in _REGISTRY:
            raise ValueError(f"codec '{name}' already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def build(name: str, **kw) -> BaseCodec:
    if name not in _REGISTRY:
        raise KeyError(
            f"codec '{name}' not registered. available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kw)


def list_codecs() -> list[str]:
    return sorted(_REGISTRY)


from . import mulaw  # noqa: E402,F401
from . import encodec_wrap  # noqa: E402,F401
from . import dac_wrap  # noqa: E402,F401
from . import speechtokenizer_wrap  # noqa: E402,F401
from . import xcodec_wrap  # noqa: E402,F401
from . import wavtokenizer_wrap  # noqa: E402,F401
from . import repcodec_wrap  # noqa: E402,F401
from . import mimi_wrap  # noqa: E402,F401
