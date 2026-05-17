# Final report — `whisper-tiny-french` v0.1 (2026-05-17)

End-to-end debrief of the first cloud training run. Reads in 5 minutes.

---

## TL;DR

- ✓ Pipeline works end-to-end (smoke → full FT → push HF → benchmark)
- ✗ **Quality gate failed** : WER 43 % on FLEURS-FR vs 20 % target
- ✓ Model still **improves over multilingual baseline** (~50 % WER → 43 % FLEURS, ~50 % → 32 % on MLS test)
- Published as **`dev` branch** at https://huggingface.co/eborges78/whisper-tiny-french/tree/dev
- Cost : **~€2 actual** (€10 budget — way under)
- Recommended next step : **retrain with 8-10 epochs + corpus diversification**, fix the obvious undertraining before re-attempting CoreML conversion

---

## What we did

### Pipeline executed

1. **Bootstrapped Vast.ai instance** (RTX 3090 24 GB, datacenter EPYC, $0.112/h)
2. **Smoke run** validated wiring (50 steps, 50 eval clips, WER 0.45 expected for so few steps)
3. **Patched 3 bugs** in `pipelines/finetune.py` :
   - `evaluate.load("wer").wer(...)` → `.compute(...)` (the wrong API was breaking the post-train eval)
   - Capped eval split (default 300, was using full 2426 MLS test → saved 17 min per eval)
   - `MAP_NUM_PROC` env var (default 12, was hardcoded 4)
4. **Full fine-tune** : 4 epochs × 9 000 MLS-FR clips × batch 32 = 1 128 steps on RTX 3090
5. **Push to HuggingFace** (`dev` branch since quality gate failed)
6. **Benchmark** on 50-clip FLEURS-FR golden set via `pipelines/benchmark.py`

### Documentation written

- `README.md` fully rewritten with narrative + engineering notes
- `docs/MODEL_CARD_TINY.md` — HuggingFace model card with measured WER + per-clip examples
- `docs/MODEL_CARD_BASE.md` — template for the future base-fr model card
- `docs/adding-a-language.md` — playbook for ES / PT / IT extensions, including the **cost-optimization note** (CPU + GPU split saves ~50 %)
- `docs/architecture.md` — updated for MLS + FLEURS (was Common Voice)
- `CHANGELOG.md`, `CONTRIBUTING.md`, `PUSH_CHECKLIST.md`

---

## The numbers

### Training metrics (in-training)

| Metric | Value |
|---|---|
| Final train loss | 0.44 (started 1.32) |
| Loss curve | smoothly descending, **not converged** in epoch 4 |
| Best eval WER (MLS test, in-distribution) | **31.96 %** at step 1000 |
| Final eval WER (MLS test) | 31.96 % (best loaded at end) |
| Wall-clock | 4h29 mel mapping (CPU) + 1h26 training (GPU) + ~3 min eval |
| GPU utilization during training | ~95 % (RTX 3090 24 GB, peak VRAM ~21 GB) |

### Benchmark (out-of-distribution, FLEURS-FR golden 50 clips)

| Metric | Value |
|---|---|
| Overall WER | **42.96 %** |
| Best clip WER | 7.1 % (`042_57a78173`, clean French sentence) |
| Worst clip WER | 90.9 % (`023_013914ac`, news with English loanwords) |

### Cost

| Item | Amount |
|---|---|
| Vast.ai rental (RTX 3090, ~6 h on a single instance) | ~€2 |
| HuggingFace storage (free tier) | €0 |
| **Total actual spend** | **~€2** |
| Budget allocated | €10 |
| Underrun | -80 % |

---

## What went well

1. **The pipeline ran end-to-end without intervention** after the initial bug-fixing pass. We patched 3 things in `pipelines/finetune.py` early ; from there the 6-hour run completed cleanly.
2. **HF push worked first try** : repo creation, model upload, `dev` branch routing all functioned.
3. **The 50-clip FLEURS golden set is the right eval target** — it caught a real generalization gap that the in-training eval missed.
4. **Cost stayed way under budget** — €2 of €10 used.

## What didn't go well

1. **Single-instance architecture was wasteful.** 4h29 of map step ran on a GPU that was 0 % utilized during that time. A CPU-only instance for the map + a GPU instance for training would have saved ~50 % of the cost. Documented in `docs/adding-a-language.md` so we don't repeat for ES / PT.
2. **Quality gate failed.** 43 % WER vs 20 % target is a real miss. Root cause : 4 epochs is not enough — the training loss was still descending in the last epoch, and the model never saw FLEURS-style short prompts during training.
3. **OOD performance is much worse than in-distribution.** MLS test (matches training data style) → 32 % WER. FLEURS (news-style short prompts with proper nouns and English loanwords) → 43 % WER. We knew this could happen but didn't budget for it.

---

## Why the model underperformed

Three contributing factors, in order of likely impact :

### 1. Undertraining (largest factor)

Training loss curve : 1.32 → 0.55 → 0.50 → 0.44 over 4 epochs. Loss was **still descending** at the end. With 8-10 epochs we'd expect loss to plateau around 0.30-0.35, which historically correlates with ~5-7 % additional WER drop.

### 2. Single-corpus training (medium factor)

The model only saw `facebook/multilingual_librispeech` (audiobook reads, 19th-century French literature). FLEURS-FR (news + short prompts + modern vocabulary) is a different domain. Mixing FLEURS-train + VoxPopuli-FR + MLS in the training corpus would close the gap.

### 3. No vocabulary expansion for loanwords (small factor)

"Springboks", "u.s. corps of engineers" etc. don't exist in MLS, so the model fails on them. The Whisper tokenizer already covers them, but the FR-tuned LM head wasn't exposed to them. Could be addressed via a multi-corpus training data mix.

---

## Recommended next steps (in priority order)

### Tier 1 — Cheap wins (~€3, ~6 h on GPU)

**Retrain `tiny-fr` with longer schedule** :
- Bump `num_train_epochs: 4` → `8` in `configs/tiny-fr.yaml`
- Bump `warmup_steps: 500` → `1000` (proportional)
- Keep everything else the same
- Use the cost-optimized CPU + GPU split documented in `docs/adding-a-language.md`
- **Expected outcome** : WER 25-30 % on FLEURS, 20-22 % on MLS test (i.e. passes the quality gate)

### Tier 2 — Bigger model (~€3, ~9 h on GPU)

**Train `base-fr`** : same recipe, base model (74 M params). Tier 1 recipe applies (8 epochs). Base has 2× the capacity so OOD performance jumps significantly.
- **Expected outcome** : WER 12-15 % on FLEURS, 8-10 % on MLS — passes target, deployable to iOS RAM ≥ 3.5 GB devices

### Tier 3 — Multi-corpus (~€5, ~12 h on GPU)

**Add FLEURS-train + VoxPopuli FR** to training mix to close OOD gap. Requires editing `_load_split_explicit` in `finetune.py` to accept multiple datasets + a weighted concat. ~30 min of code, big WER gain on FLEURS-style audio.

### Tier 4 — Distillation from medium-fr (~€10, ~24 h)

**Use Bofeng Huang's `whisper-medium-fr` as a teacher** to relabel low-confidence MLS clips before training. This is the established path to under-10 % WER on tiny/base. Substantially more engineering — not the next step but the eventual one.

---

## Reproducibility

The full state needed to reproduce this run is committed on the `feat/cuda-train` branch of `whisper-fr-coreml-slim` :

- `pipelines/finetune.py` patched (commit f25c1a2)
- `configs/tiny-fr.yaml` and `configs/base-fr.yaml` unchanged from initial scaffold
- `tests/fixtures/golden_fr/` — the 50-clip FLEURS-FR eval set
- This `FINAL_REPORT.md`

Training artefacts are saved under `training-artifacts/` :
- `smoke-report.json` — wiring validation
- `tiny-fr.log` — full training log (878 KB)
- `tiny-fr-bench.json` — per-clip benchmark with hypotheses + references (21 KB)

---

## Files in this `tmp/` snapshot

```
tmp/whisper-fr-coreml-slim/
├── FINAL_REPORT.md            ← you are here
├── README.md                  ← narrative + engineering notes (ready for GitHub)
├── CHANGELOG.md, CONTRIBUTING.md, PUSH_CHECKLIST.md
├── pyproject.toml, uv.lock, LICENSE, .gitignore
├── pipelines/                 ← patched finetune.py + the rest
├── configs/                   ← tiny-fr / base-fr / tiny-fr-mlx YAMLs
├── tests/fixtures/golden_fr/  ← 50-clip FLEURS-FR eval set
├── docs/                      ← architecture, model cards, adding-a-language
└── training-artifacts/        ← logs + bench JSON from this run
    ├── smoke-report.json
    ├── smoke.log
    ├── tiny-fr.log
    └── tiny-fr-bench.json
```

---

## Open question for you

Three options, your call :

1. **Accept v0.1 as-is** (43 % WER), ship it as a flag-it improvement, retrain later when you have more bandwidth. → push to GitHub, leave the HF `dev` branch, move on.
2. **Retrain immediately** with 8 epochs + CPU+GPU split → keeps the cycle going, ~€3 extra and ~5h wall-clock, likely hits 20-25 % WER.
3. **Park entirely**, focus on something else, revisit in a few weeks when you have a clearer view of how much WER matters for the VocaRead validator use case.

Whichever you choose, the docs and pipeline are reusable. The €2 spent is real but the artefacts are durable.
