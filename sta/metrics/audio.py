"""Reconstruction-quality metrics for waveforms."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _align(ref: np.ndarray, deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(ref), len(deg))
    return ref[:n], deg[:n]


def si_sdr(ref: np.ndarray, deg: np.ndarray, eps: float = 1e-8) -> float:
    """Scale-invariant SDR in dB. Higher = better."""
    ref, deg = _align(ref, deg)
    ref = ref - ref.mean()
    deg = deg - deg.mean()
    alpha = np.dot(deg, ref) / (np.dot(ref, ref) + eps)
    target = alpha * ref
    noise = deg - target
    return 10 * np.log10((np.sum(target ** 2) + eps) /
                         (np.sum(noise ** 2) + eps))


def stft_distance(ref: np.ndarray, deg: np.ndarray, sr: int = 16000,
                  n_fft: int = 1024, hop: int = 256) -> float:
    """Mean log-magnitude L1 distance over the STFT (multi-resolution-friendly)."""
    import librosa
    ref, deg = _align(ref, deg)
    R = np.abs(librosa.stft(ref, n_fft=n_fft, hop_length=hop))
    D = np.abs(librosa.stft(deg, n_fft=n_fft, hop_length=hop))
    return float(np.mean(np.abs(np.log1p(R) - np.log1p(D))))


def mel_l1(ref: np.ndarray, deg: np.ndarray, sr: int = 16000,
           n_mels: int = 80, n_fft: int = 1024, hop: int = 256) -> float:
    """Log-mel L1 distance — correlates with perceived quality."""
    import librosa
    ref, deg = _align(ref, deg)
    rm = librosa.feature.melspectrogram(y=ref, sr=sr, n_fft=n_fft,
                                        hop_length=hop, n_mels=n_mels)
    dm = librosa.feature.melspectrogram(y=deg, sr=sr, n_fft=n_fft,
                                        hop_length=hop, n_mels=n_mels)
    return float(np.mean(np.abs(np.log1p(rm) - np.log1p(dm))))


def snr(ref: np.ndarray, deg: np.ndarray, eps: float = 1e-8) -> float:
    ref, deg = _align(ref, deg)
    noise = deg - ref
    return 10 * np.log10((np.sum(ref ** 2) + eps) /
                         (np.sum(noise ** 2) + eps))
