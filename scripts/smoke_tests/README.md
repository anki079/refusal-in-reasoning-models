# Smoke tests

Standalone scripts for verifying the runtime environment, not pytest tests.
Each script imports the relevant components and runs a minimal end-to-end
check.

- `test_data.py` — verifies dataset loaders (JailbreakBench, XSTest, Alpaca).
- `test_models.py` — verifies model loading via `transformers` for the three
  Qwen2.5-1.5B variants used in the project.
- `test_hooks.py` — verifies forward-pre-hooks for residual-stream
  intervention.

Run any of them directly with `python scripts/smoke_tests/<file>.py`.
