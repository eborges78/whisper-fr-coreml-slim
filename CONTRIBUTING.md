# Contributing

Most contributions to this repo fall into two categories. Pick the section that fits.

---

## I want to add a new language (Spanish, German, etc.)

See [`docs/adding-a-language.md`](docs/adding-a-language.md). It's a checklist with the exact YAML diff to copy. ~80 % of the work is renting a GPU and writing the config ; the rest is paint-by-numbers.

If you ship a new language, please :
1. Open a PR with the new `configs/<lang>-tiny.yaml` and `configs/<lang>-base.yaml`
2. Update the `model-index` table in the matching `MODEL_CARD_*.md` with your measured WER
3. Update `docs/adding-a-language.md` with anything you learned that's worth saving (new dataset, new trap, new tokenizer quirk)
4. **Don't commit the trained checkpoints to git** — they go to HuggingFace, not GitHub

---

## I want to improve the FR fine-tune (recipe, data, hyperparams)

The current FR target WERs (tiny ≤ 20 %, base ≤ 10 %) are the *quality gate*, not the *ceiling*. There's room to push further. Concrete avenues that haven't been tried :

- **More data** : we cap at 30 h / 60 h to avoid speaker overfit on MLS-only. Mixing in a second corpus (FLEURS train, VoxPopuli FR) before applying the cap would diversify speakers without exceeding the hour budget.
- **Augmentation** : we enable `spec_augment` but at conservative `time_mask_param: 30, freq_mask_param: 27`. Cranking up to (50, 50) might help.
- **Longer training schedule** : we use 4 epochs for tiny. Bofeng Huang's medium recipe runs 10+ ; tiny converges faster but 5-6 epochs might extract another point of WER.
- **Distillation from a larger teacher** : `whisper-medium-fr` (Bofeng Huang's release) at ~10 % WER could be used to relabel low-confidence MLS clips. We haven't tried this.

If you try one of these and the WER moves :
1. Open a PR with the recipe change and the measured WER on `tests/fixtures/golden_fr/`
2. The CI WER regression gate (`.github/workflows/wer-regression.yml`) will run automatically — green check is required to merge
3. Document the change in `CHANGELOG.md` under `[Unreleased]`

---

## What I won't accept (mostly)

- **A new size variant** without a use case. We don't ship a `small` FR model because no current VocaRead device tier needs it. If you're targeting a different downstream consumer, fork is probably the right move.
- **Switching from MLS to something obscure** without a strong reason. MLS is stable, parquet-native, on HF, CC-BY-4.0. Walking away from it has to clear that bar.
- **Removing the quality gate** to ship a regressing model. The gate exists because a botched fine-tune that ships breaks downstream WhisperKit consumers silently. Lower the bar if needed but don't remove it.
- **Bumping the `transformers` pin without a clear win**. We pin to `4.53.*` because every minor bump in the 4.x → 5.x range broke `Seq2SeqTrainer` somewhere. If you have a reason to upgrade, run the full pipeline on a CUDA box and confirm WER is within ±0.5 pt before opening the PR.

---

## Dev setup

```bash
git clone https://github.com/eborges78/whisper-fr-coreml-slim
cd whisper-fr-coreml-slim
uv sync                                   # installs all deps incl. CUDA torch
uv sync --extra dev                       # adds pytest, ruff, mypy

# fast wiring sanity check (5 min, no GPU needed beyond inference)
uv run python pipelines/finetune.py --config configs/tiny-fr.yaml --smoke --no-push

# lint + typecheck
uv run ruff check .
uv run mypy pipelines/
```

The smoke run is the gold-standard pre-PR check : if it crashes, your change broke something. If it finishes with a non-zero WER, you're good to send the PR.

## Code style

`ruff` is the formatter and linter. Configuration is in `pyproject.toml` (line length 100, target py311). Run `uv run ruff format` before committing.

Module docstrings explain *why* the module exists (and the upstream paper / blog post if relevant). Comments inside functions explain *why this line specifically* exists — not what it does. If a comment paraphrases the code, delete it.

## License

By contributing, you agree your contribution is published under the same MIT license as the rest of the project. The model weights derived from `openai/whisper-{tiny,base}` (MIT) and Multilingual LibriSpeech (CC-BY-4.0) remain unencumbered for commercial use.
