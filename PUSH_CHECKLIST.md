# Push checklist — what goes where

Once training completes and WER numbers are filled in, here's the exact sequence of pushes you'll need to do.

**TL;DR :** 1 GitHub repo for the pipeline + 2 HF repos for the models. No model weights on GitHub. The pipeline repo also gets mirrored to GitHub for visibility but the WORKING checkpoint is on HF.

---

## 1. GitHub repo : `whisper-fr-coreml-slim` (pipeline)

**Source** : `~/Developpement/whisper-fr-coreml-slim/`
**Destination** : `https://github.com/eborges78/whisper-fr-coreml-slim`

### Files committed

```
.
├── README.md                    ← NEW (rewritten with narrative + gotchas)
├── CHANGELOG.md                 ← NEW
├── CONTRIBUTING.md              ← NEW
├── LICENSE                      ← (already exists, MIT)
├── pyproject.toml               ← (already exists)
├── uv.lock                      ← (already exists)
├── .gitignore                   ← (already exists)
├── configs/
│   ├── tiny-fr.yaml             ← (already exists)
│   ├── base-fr.yaml             ← (already exists)
│   └── tiny-fr-mlx.yaml         ← (already exists)
├── pipelines/
│   ├── finetune.py              ← PATCHED on feat/cuda-train branch (3 fixes)
│   ├── finetune_mlx.py          ← (already exists)
│   ├── mlx_to_hf.py             ← (already exists)
│   ├── convert.py               ← (already exists)
│   ├── benchmark.py             ← (already exists)
│   └── publish.sh               ← (already exists)
├── tests/
│   └── fixtures/
│       ├── README.md            ← (already exists)
│       ├── hydrate.py           ← (already exists)
│       └── golden_fr/           ← 50 × .wav + .ref.txt + manifest.json (~15 MB)
└── docs/
    ├── architecture.md          ← UPDATED (MLS + FLEURS)
    ├── adding-a-language.md     ← NEW (ES/PT/etc playbook)
    ├── MODEL_CARD_TINY.md       ← NEW (template for HF tiny repo README)
    └── MODEL_CARD_BASE.md       ← NEW (template for HF base repo README)
```

### Commands to run from `~/Developpement/whisper-fr-coreml-slim/`

```bash
# Merge the cloud-training fixes back into main first
git checkout main
git merge feat/cuda-train     # brings in the WER + eval-cap + num_proc patches

# Stage everything new
git add README.md CHANGELOG.md CONTRIBUTING.md PUSH_CHECKLIST.md
git add docs/architecture.md docs/adding-a-language.md
git add docs/MODEL_CARD_TINY.md docs/MODEL_CARD_BASE.md

# Commit (no AI attribution per your policy)
git commit -m "docs: narrative README + model cards + adding-a-language playbook"

# Create the GitHub repo (public) and push
gh repo create eborges78/whisper-fr-coreml-slim --public --source=. --remote=origin --push
```

---

## 2. HF repo : `eborges78/whisper-tiny-french` (model)

**Pre-existing** : repo already created during this session (public, empty).
**Url** : https://huggingface.co/eborges78/whisper-tiny-french

### What gets uploaded

The training script (`finetune.py` without `--no-push`) auto-pushes via `trainer.push_to_hub()` when the quality gate passes. This uploads :

- `pytorch_model.bin` (or `model.safetensors`) ← the actual weights, ~150 MB
- `config.json`
- `tokenizer.json`, `tokenizer_config.json`
- `preprocessor_config.json`
- `generation_config.json`
- `special_tokens_map.json`
- `training_args.bin`

### What you'll add manually after the auto-push

Replace the auto-generated README with the curated model card :

```bash
# from ~/Developpement/whisper-fr-coreml-slim/
huggingface-cli upload eborges78/whisper-tiny-french \
  docs/MODEL_CARD_TINY.md README.md \
  --commit-message "docs: hand-curated model card"
```

Before uploading, **edit `docs/MODEL_CARD_TINY.md` to replace `TBD` with the actual WER numbers** from `tmp/release-audit-FINAL-REPORT-*.md` or `/workspace/logs/tiny-fr-bench.json` (transferred back to the Mac).

---

## 3. HF repo : `eborges78/whisper-base-french` (model)

Same as #2 but for the `base` size. Pre-existing repo at https://huggingface.co/eborges78/whisper-base-french.

```bash
huggingface-cli upload eborges78/whisper-base-french \
  docs/MODEL_CARD_BASE.md README.md \
  --commit-message "docs: hand-curated model card"
```

---

## 4. Future : GitHub repos `whisper-tiny-french` + `whisper-base-french`

You mentioned wanting GitHub repos matching the HF names. These would be **mirror repos** holding only :
- The model card README (`MODEL_CARD_TINY.md` / `MODEL_CARD_BASE.md`)
- A pointer to the actual weights on HF
- The benchmark results JSON for that specific model

They're optional and don't need to exist before the v0.1.0 release. The HF page already serves as the canonical model home.

If you do want them, the simplest form :

```bash
# whisper-tiny-french on GitHub — README only
mkdir ~/Developpement/whisper-tiny-french
cd ~/Developpement/whisper-tiny-french
cp ~/Developpement/whisper-fr-coreml-slim/docs/MODEL_CARD_TINY.md README.md
git init && git add . && git commit -m "Initial release"
gh repo create eborges78/whisper-tiny-french --public --source=. --remote=origin --push
```

---

## 5. Sibling repos (later, when you do ES + PT)

Per `docs/adding-a-language.md` :
- Create `whisper-es-coreml-slim` and `whisper-pt-coreml-slim` GitHub repos with the same structure
- Each sibling references the same FR pipeline repo for the engineering notes
- Cross-link from this FR README's "Related" section

---

## What's NOT pushed anywhere

These stay local / get deleted :

- `/workspace/checkpoints/` on the Vast.ai box (will be torn down with the instance)
- `/workspace/hf_cache/` (MLS parquet, ~50 GB)
- `.venv-convert/` on your Mac (gitignored)
- The runtime logs in `tmp/` (gitignored per VocaRead policy)

The Vast.ai instance gets stopped after the final report — you don't keep paying $0.13/h once the work is done.

---

## Pre-push sanity check

Before pushing the GitHub pipeline repo :

```bash
cd ~/Developpement/whisper-fr-coreml-slim
git status -s                          # no surprise files (.venv, .DS_Store)
uv run python pipelines/finetune.py --config configs/tiny-fr.yaml --smoke --no-push
# ↑ if smoke crashes locally on M1, that's expected (the MPS bug). The cloud
# CUDA path is the ground truth.
```

Before pushing the HF model cards :
- WER `TBD` strings in `MODEL_CARD_*.md` should be replaced with measured numbers
- The `model-index` YAML metric value should also be updated (HF leaderboard surface)

That's everything.
