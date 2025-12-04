"""Audio I/O helpers — wraps soundfile / librosa with sane defaults."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import AudioClip


def load_audio(path: str | Path, target_sr: int | None = 16000,
               mono: bool = True) -> AudioClip:
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        if mono:
            wav = wav.mean(axis=1)
        else:
            raise ValueError("multi-channel not supported in this loader; "
                             "set mono=True or pre-process upstream")
    if target_sr is not None and sr != target_sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    # peak-normalize lightly (kill clipping but don't squash dynamics)
    peak = float(np.max(np.abs(wav)))
    if peak > 1.0:
        wav = wav / peak
    return AudioClip(waveform=wav.astype(np.float32),
                     sample_rate=sr, name=Path(path).name)


def save_audio(clip: AudioClip, path: str | Path) -> None:
    import soundfile as sf
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), clip.waveform, clip.sample_rate)
