"""Tests for waveform metrics."""
import numpy as np

from sta.metrics import si_sdr, snr


def test_si_sdr_perfect():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(16000).astype(np.float32) * 0.1
    assert si_sdr(x, x) > 80  # essentially infinite


def test_si_sdr_scale_invariant():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(16000).astype(np.float32) * 0.1
    # scaling should not change SI-SDR
    assert abs(si_sdr(x, x * 3.0) - si_sdr(x, x)) < 1e-3


def test_snr_decreases_with_noise():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(16000).astype(np.float32) * 0.1
    y = x + 0.05 * rng.standard_normal(16000).astype(np.float32)
    assert snr(x, x) > snr(x, y)
