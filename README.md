<div align="center">

# Speech Tokenizer Arena 🎙️

**A unified arena for benchmarking neural speech codecs and tokenizers.**

[![Python](https://img.shields.io/badge/python-3.9+-blue?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE)

[Install](#install) · [Quick Start](#quick-start) · [Codecs](#supported-codecs) · [Metrics](#metrics) · [Adding a Codec](#adding-a-codec)

</div>

---

The neural-speech-codec landscape is busy: EnCodec, DAC, SpeechTokenizer, X-Codec, Mimi, RepCodec, WavTokenizer, … each one ships its own benchmark numbers, on its own clips, with its own metrics.

This repo doesn't try to add a new codec. It tries to make the existing ones easy to **compare on equal footing** — same audio, same sample rate, same metrics, same scoring code.

## Install

```bash
git clone https://github.com/yueyue0w0/speech-tokenizer-arena
cd speech-tokenizer-arena
pip install -r requirements.txt
```

For Encodec / DAC / SpeechTokenizer wrappers, install their respective packages on demand. The wrappers fail loudly with the missing-package name when you try to use them.

## Quick Start

```bash
# benchmark a codec on a directory of wav files
python scripts/bench.py \
    --codec encodec \
    --bandwidth 6.0 \
    --audio-dir data/librispeech_eval \
    --out-dir runs/encodec_6kbps
```

For a sanity check without any extra deps, use the built-in mu-law reference codec:

```bash
python scripts/bench.py \
    --codec mulaw \
    --audio-dir tests/fixtures \
    --out-dir runs/mulaw
```

Aggregate runs into a comparison table:

```bash
python scripts/leaderboard.py --runs runs/ --out results/leaderboard.csv
```

## Supported Codecs

| Codec | Backend | SR | Default bps | Decode? |
|-------|---------|-----|-----:|:-:|
| `mulaw` | numpy reference | 16k | 128 kbps | ✅ |
| `encodec` | HF transformers | 24k | 1.5 �� 24 kbps | ✅ |
| `dac` | descript-audio-codec | 16k / 24k / 44k | 0.6 – 24 kbps | ✅ |
| `speechtokenizer` | speechtokenizer | 16k | ~4 kbps | ✅ |
| `xcodec` | xcodec | 16k | ~1 kbps | ✅ |
| `wavtokenizer` | wavtokenizer | 24k | ~0.9 kbps | ✅ |
| `repcodec` | repcodec | 16k | ~0.4 kbps | ⚠️ encode-only |

Pull requests for new codecs welcome — see [Adding a Codec](#adding-a-codec).

## Metrics

The arena reports both **reconstruction-quality** metrics (when decoding is supported) and **token-quality** metrics that measure how the codec actually uses its codebook.

**Reconstruction (higher is better unless noted)**

- `si_sdr_db` — scale-invariant SDR
- `snr_db` — plain SNR
- `mel_l1` — log-mel spectrogram L1 (lower is better)
- `stft_distance` — multi-resolution STFT log-mag L1 (lower is better)

**Tokens**

- `codebook_util` — fraction of codes ever used
- `codebook_entropy_bits` — entropy of the code distribution
- `effective_bps` — `n_codebooks × frame_rate × empirical_entropy`

This last one is especially useful: it tells you how much of the *advertised* bitrate the codec is actually consuming. A 6 kbps codec that only uses 50 % of its codebook is really running at ~3.5 kbps of useful bits — and a smaller, well-utilized codec may beat it on pareto.

## Adding a Codec

Subclass `BaseCodec`, register, done:

```python
from sta.codecs import register
from sta.codecs.base import BaseCodec
from sta.types import AudioClip, TokenizedAudio


@register("mycodec")
class MyCodec(BaseCodec):
    expected_sample_rate = 16000
    n_codebooks = 4
    codebook_size = 1024
    frame_rate_hz = 50.0

    def encode(self, clip: AudioClip) -> TokenizedAudio:
        codes = my_encode(clip.waveform)        # (n_codebooks, T)
        return TokenizedAudio(codes=codes, sample_rate=clip.sample_rate,
                              frame_rate=self.frame_rate_hz,
                              n_codebooks=self.n_codebooks,
                              codebook_size=self.codebook_size)

    def decode(self, tokens: TokenizedAudio) -> AudioClip:
        wav = my_decode(tokens.codes)
        return AudioClip(waveform=wav, sample_rate=tokens.sample_rate)
```

The runner picks it up automatically.

## Project layout

```
sta/
├── codecs/         # one wrapper per codec, all behind BaseCodec
├── metrics/        # audio + token metrics
├── runner.py       # batch encode/decode/score
├── io.py           # audio loaders
└── types.py        # AudioClip / TokenizedAudio
scripts/
├── bench.py        # bench one codec
└── leaderboard.py  # aggregate runs into a comparison table
tests/              # smoke tests
```

## Status

Pre-1.0. Wrappers for `dac`, `speechtokenizer`, `xcodec`, `wavtokenizer`, and `repcodec` are partially-tested — file an issue if a wrapper breaks for your version of the underlying package.



## Citation

```bibtex
@misc{speechtokenizerarena,
  author = {Lung, Dean},
  title  = {Speech Tokenizer Arena},
  year   = {2025},
  url    = {https://github.com/yueyue0w0/speech-tokenizer-arena}
}
```

## License

MIT.
