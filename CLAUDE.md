# CLAUDE.md — Breeze Elf working rules

Local-first realtime speech transcription, music/jianpu analysis, and voice studio (FastAPI + faster-whisper/CT2 backend, frameless PWA frontend). Traditional Chinese is the product UI language; agent docs are English.

## Document map

- `CLAUDE.md` — Hard rules & commands (this file).
- `計畫.md` — Open work only; update when tasks land.
- `TRAINING_PLAN.md` (archive target: `docs/archive/TRAINING_PLAN.md`) — Historical ALT training plan & execution log; do not renumber sections (referenced by code comments).
- `README.md` — User-facing documentation; mirror new settings and features there.

## Hard rules

1. **Offline-first & privacy.** Never download models at runtime; models point to local dirs and raise a clear error or no-op when missing. Audio, voiceprints, and transcripts stay local (Colab GPU is strictly opt-in).
2. **Inference venv stays torch-free.** Runtime uses `ctranslate2` + `onnxruntime` + `numpy`. Heavy opt-in extras (`enhance`, `translate`, `diarize`, `voice`) follow the Protocol + Null fallback + `build_*(settings)` pattern. Keep training torch in an isolated venv (cuDNN/DLL conflict risk).
3. **Licensing red line.** NC datasets/models (NLLB, MIR-1K, …) are opt-in only and labelled in `README.md`; commercial path uses Apache-2.0 / MIT / CC-BY / self-built data only.
4. **Never overwrite `models/breeze-asr-25-ct2`.** Deploy fine-tuned models to new dirs via `tools/deploy_model.py` (`models/presets.json`, hot-reloaded per request). After any HF → CT2 conversion, run a round-trip consistency check and verify word timestamps did not regress (jianpu/alignment depend on them).
5. **Single source of truth.** Hallucination filtering lives only in `breeze_elf/hallucination.py`; eval text normalization only in `tools/text_norm.py`.
6. **Web PWA cache sync.** Editing any cached asset under `web/` requires bumping its `?v=` in `web/index.html`, import specifiers, and `web/service-worker.js` (`CACHE_NAME` + `ASSETS`). Enforced by `tests/test_web_assets.py` and `tools/check_web_bump.py`.
7. **Transcript block schema (3 places).** Adding a field to a transcript block requires updating `serializeBlocksForSave`, `normalizeTranscriptBlockForRestore`, and session persist together. Derived data (speaker, translation) attaches to `final` events only.
8. **Shared inference objects need a lock** when `asr_concurrency > 1` (mirror `DeepFilterEnhancer._lock`).
9. **Tests use `unittest.TestCase`.** CI runs `unittest discover`; pytest-style module-level `def test_*` functions are skipped in CI.

## Commands

- Verify all (matches CI): `npm run verify` (`uv sync --extra dev` → `uv lock --check` → `npm run check:web` → `uv run ruff check .` → `npm run test`)
- Web syntax & unit check: `npm run check:web`
- Diagnostics: `uv run python -m breeze_elf doctor`
- Training / eval (never `uv run` — avoids overwriting pinned `tokenizers` / CUDA torch): `.venv/Scripts/python.exe tools/eval_asr.py ...`
