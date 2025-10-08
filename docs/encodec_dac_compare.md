# Comparing EnCodec vs DAC at matched bitrate

Goal: pick the codec that gives best reconstruction quality at a fixed
bitrate budget for downstream speech LM training.

## Setup

```bash
python scripts/make_fixtures.py    # tiny test wavs
python scripts/bench.py --codec encodec --bandwidth 6.0 \
    --audio-dir tests/fixtures --out-dir runs/encodec_6k
python scripts/bench.py --codec dac --audio-dir tests/fixtures \
    --out-dir runs/dac_default
python scripts/leaderboard.py --runs runs/
```

## What to look for

EnCodec at 6 kbps uses 8 codebooks × 1024 entries × 75 Hz. DAC at the
default 16 kHz config uses 9 codebooks × 1024 × 50 Hz.

If you only care about absolute SI-SDR, DAC tends to win on speech.
If you care about codebook utilization (which is what your downstream
LM ultimately bottlenecks on), the picture is messier — EnCodec's
deeper RVQ levels are heavily peaked, while DAC's are flatter.

The `effective_bps` metric tries to capture this — divide it by the
advertised `mean_raw_bps` to see "how much of the bitrate is real".

## Caveats

- Same SI-SDR doesn't mean same perceptual quality. Listen.
- `mean_codebook_util` over a tiny dataset is noisy. Use ≥ 1 hour.
