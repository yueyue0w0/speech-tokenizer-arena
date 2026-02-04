# Changelog

## [0.3.0] - 2026-02

### Added
- Mimi (Kyutai) codec wrapper
- Downstream probes: ASR-WER and speaker-self-similarity (BYO model)
- Pareto-plot script (bps vs SI-SDR)
- Top-level `sta` CLI dispatcher

### Changed
- Clearer error on multi-channel input

## [0.2.0] - 2025-03

### Added
- Codec wrappers: EnCodec, DAC, SpeechTokenizer, X-Codec, WavTokenizer, RepCodec
- `effective_bps` metric using empirical code entropy
- Leaderboard CSV aggregator
- pytest.ini with `needs_torch` / `needs_audio` markers

## [0.1.0] - 2024-12

### Added
- BaseCodec interface + registry
- mu-law reference codec
- Audio I/O via soundfile + librosa resample
- SI-SDR, SNR, mel/STFT distance metrics
- Codebook utilization + entropy metrics
- Benchmark runner with per-clip + aggregate JSON output
