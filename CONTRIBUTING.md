# Contributing

Thanks! The single biggest contribution surface is **new codec wrappers**.

## Adding a codec wrapper

1. Create `sta/codecs/<name>_wrap.py`.
2. Subclass `BaseCodec`, decorate with `@register("<name>")`.
3. Implement `encode(clip) -> TokenizedAudio`. Implement `decode` if supported.
4. Add an import line to `sta/codecs/__init__.py`.
5. (Optional) add a smoke test using `tests/fixtures/sine_00.wav`.

## Running tests

```bash
pip install -e ".[dev]"
pytest -q
```

Heavy backends (those that need real model weights) are skipped by default.
