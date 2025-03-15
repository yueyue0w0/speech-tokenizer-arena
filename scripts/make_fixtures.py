"""Generate tiny synthetic test wavs (sine + white noise mix)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    out = Path("tests/fixtures")
    out.mkdir(parents=True, exist_ok=True)
    sr = 16000
    rng = np.random.default_rng(0)
    for i, (freq, dur) in enumerate([(440, 1.0), (220, 0.5), (1000, 0.8)]):
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = 0.5 * np.sin(2 * np.pi * freq * t)
        sig = sig + 0.05 * rng.standard_normal(len(sig))
        sf.write(out / f"sine_{i:02d}.wav", sig.astype(np.float32), sr)
    print(f"wrote 3 fixtures to {out}")


if __name__ == "__main__":
    main()
