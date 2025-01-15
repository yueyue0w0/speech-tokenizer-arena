"""Smoke test for mu-law roundtrip."""
import numpy as np

from sta.codecs import build
from sta.types import AudioClip
from sta.metrics import si_sdr


def test_mulaw_roundtrip():
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    clip = AudioClip(waveform=wav, sample_rate=16000, name="t.wav")

    codec = build("mulaw")
    tokens = codec.encode(clip)
    assert tokens.codes.shape == (1, 16000)

    recon = codec.decode(tokens)
    assert recon.sample_rate == 16000
    # 8-bit mu-law on white noise should give >25 dB SI-SDR
    assert si_sdr(clip.waveform, recon.waveform) > 25


def test_mulaw_bps():
    codec = build("mulaw", sample_rate=16000)
    # 16k samples/sec * 8 bits = 128 kbps
    assert abs(codec.bits_per_second() - 128_000) < 1
