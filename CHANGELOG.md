# Changelog

All notable changes to this pipeline will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `docs/MODEL_CARD_TINY.md` and `docs/MODEL_CARD_BASE.md` — HuggingFace model card templates for the published checkpoints
- `docs/adding-a-language.md` — playbook for replicating the FR pipeline in ES / PT / IT / etc.
- `CONTRIBUTING.md` and `CHANGELOG.md`

### Changed
- `pipelines/finetune.py` :
  - WER metric now uses the proper `evaluate.compute()` API instead of the broken `jiwer_module.wer()` call
  - Eval split capped (default 300 clips, smoke 50) — previously full 2 426-clip MLS test was used, adding ~20 min per eval
  - `num_proc` for `datasets.map` now configurable via `MAP_NUM_PROC` env var (default 12, was hardcoded 4)
- README.md fully rewritten with narrative + engineering notes section

### Fixed
- The smoke run no longer crashes on the final `compute_metrics` call thanks to the WER API fix

## [0.1.0] - 2026-05-17 (in flight)

First public release. Initial fine-tunes of `whisper-tiny-fr` and `whisper-base-fr` trained on Multilingual LibriSpeech, INT8-quantized CoreML slim bundles published to HuggingFace.

### Pipeline

- **Fine-tune** (`pipelines/finetune.py`) : `Seq2SeqTrainer` on top of `openai/whisper-{tiny,base}` with MLS-FR, configurable via YAML
- **MLX path** (`pipelines/finetune_mlx.py`) : LoRA fine-tune via `mlx-tune` for Apple Silicon dev iteration (experimental, hallucinates on FLEURS-FR)
- **MLX → HF converter** (`pipelines/mlx_to_hf.py`) : converts merged MLX checkpoint back to HuggingFace PyTorch format (renames, Conv1d transpose, sinusoidal pos embed regen)
- **CoreML conversion** (`pipelines/convert.py`) : wraps `whisperkit-generate-model` to produce INT8 `.mlpackage` bundles
- **Benchmark** (`pipelines/benchmark.py`) : WER on 50-clip FLEURS-FR golden set, supports both HF PyTorch and CoreML bundle backends

### Models

- `eborges78/whisper-tiny-french` (HuggingFace) — PyTorch checkpoint, 39 M params, WER TBD on FLEURS-FR
- `eborges78/whisper-base-french` (HuggingFace) — PyTorch checkpoint, 74 M params, WER TBD on FLEURS-FR
- `eborges78/whisper-tiny-fr-coreml-slim` (HuggingFace) — CoreML INT8 bundle, ~77 MB, drop-in replacement for Argmax's multilingual tiny
- `eborges78/whisper-base-fr-coreml-slim` (HuggingFace) — CoreML INT8 bundle, ~150 MB, drop-in replacement for Argmax's multilingual base

### Fixtures

- 50 audio clips + reference transcripts hydrated from `google/fleurs` `fr_fr` test split, stored under `tests/fixtures/golden_fr/`

### Engineering notes captured along the way

- Pinned `transformers==4.53.*` because 5.x renames `Seq2SeqTrainer(tokenizer=...)` → `processing_class=...`
- `datasets` 4.x parquet auto-converter pulls every train shard before realizing only `1_hours` was asked — workaround in `_load_split_explicit` using `data_files=` to bypass the resolver
- `HF_HUB_DISABLE_XET=1` set unconditionally because Xet Storage hangs on certain network setups (observed on macOS 14, fixed in HF Hub ≥ 0.x)
- Set `decode=False` on `Audio()` to bypass torchcodec's ffmpeg version pin — librosa handles MLS FLAC files just fine
