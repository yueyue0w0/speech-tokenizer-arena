"""Sanity test for runner using mu-law on synthetic clips."""
import numpy as np
import soundfile as sf

from sta.codecs import build
from sta.runner import benchmark


def test_runner_mulaw(tmp_path):
    sr = 16000
    rng = np.random.default_rng(0)
    paths = []
    for i in range(2):
        wav = (rng.standard_normal(sr) * 0.1).astype(np.float32)
        p = tmp_path / f"c_{i}.wav"
        sf.write(p, wav, sr)
        paths.append(p)

    codec = build("mulaw", sample_rate=sr)
    out = tmp_path / "out"
    agg = benchmark(codec, paths, target_sr=sr, out_dir=out)

    assert agg["n_clips"] == 2
    assert agg["mean_si_sdr_db"] > 25
    assert (out / "per_clip.jsonl").exists()
    assert (out / "aggregate.json").exists()
