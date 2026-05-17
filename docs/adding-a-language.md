# Adding a new language

This pipeline was built FR-first but everything is parameterised. Adding Spanish, Portuguese, Italian, or any other language Whisper supports is a copy-paste-replace job — no Python edits required, just a new YAML config.

This doc captures the full checklist, the language-specific traps we already know about, and the data sources that work as of 2026-05.

## Prerequisites

- A HuggingFace account with **write** scope token (for pushing checkpoints)
- A CUDA box with ≥ 16 GB VRAM (RTX 3090, A10, T4 work ; Vast.ai is the cheapest at ~$0.13/h)
- ~100 GB free disk for the dataset cache
- This repo cloned, `uv sync` done

> **Cost optimization — split the workload**
>
> The `finetune.py` pipeline has two distinct phases :
> - **Map / mel feature extraction** : ~4 h for tiny (30 h MLS), ~5 h for base (60 h MLS). **100 % CPU**, GPU sits idle.
> - **Training + eval** : ~1.5 h for tiny, ~2 h for base. **GPU-bound** (95 % util).
>
> Running both on a single GPU instance wastes ~60-70 % of the rental fee paying for an idle GPU during map. A cheaper architecture :
>
> 1. **CPU-only instance** (€0.05-0.10/h) — DL dataset + run map step → save `hf_cache/` to disk
> 2. **Transfer** the mapped cache to a GPU instance (~5 min over 2 Gbps network)
> 3. **GPU instance** (€0.35/h) — only used for the training + eval steps
>
> For our FR run we paid ~€4.50 on a single GPU box. With the split architecture above the same work would have cost ~€2. **For ES + PT you should use the split — saves ~€2.50 per language, ~€5 total.**
>
> The `finetune.py` script supports this natively : `datasets.map` writes its output to `HF_DATASETS_CACHE`, so transferring `/workspace/hf_cache/` between instances preserves the cached mel features. After transfer, re-running `finetune.py` skips straight to training.

## Step 1 — pick a corpus

You need ≥ 100 h of clean speech audio + transcripts in the target language. As of 2026-05 the safe options are :

| Corpus | Languages | Hours | License | Notes |
|---|---|---|---|---|
| **`facebook/multilingual_librispeech`** | en, de, nl, fr, es, it, pt, pl | ~1100h FR, 917h ES, 161h PT, etc | CC-BY-4.0 | First choice. Audiobook reads. PT is **PT-PT only** (see below). |
| `google/fleurs` | 102 languages | ~10h each | CC-BY-4.0 | Too small for training, perfect for the eval split |
| `mozilla-foundation/common_voice` | 100+ | varies | CC-0 | **Mozilla pulled CV off HuggingFace in October 2025.** No longer reachable via `load_dataset`. |
| `Sileod/voxlingua107` | 107 | varies | CC-BY-4.0 | Wild speech (TV/podcasts), better for accent diversity |
| Self-hosted | any | any | any | If you have a clean corpus you trust, mirror it as a HF Dataset and point `dataset.name` to it |

For ES we recommend MLS Spanish. For PT-PT MLS works. For PT-BR you need a custom dataset since MLS is European-only — `nilc-nlp/clue-pt-br` (~30h) is one option.

## Step 2 — copy the FR config

```bash
cp configs/tiny-fr.yaml configs/tiny-es.yaml
cp configs/base-fr.yaml configs/base-es.yaml
```

Edit each to point at the new language. The minimum diff for Spanish :

```yaml
base_model: openai/whisper-tiny       # unchanged
target_language: es                    # was: fr — ISO 639-1 code
target_task: transcribe                # unchanged
output_hf_repo: eborges78/whisper-tiny-spanish  # was: whisper-tiny-french

dataset:
  name: facebook/multilingual_librispeech
  config: spanish                      # was: french
  split_train: "train"
  split_eval: "test"
  smoke_split_train: "1_hours"
  transcript_column: transcript        # unchanged for MLS
  max_train_hours: 30                  # unchanged
  sampling_rate: 16000                 # unchanged

# Everything else (training / augmentation / quality_gate) stays the same.
```

That's it for the YAML. Smoke + full FT use only these fields.

## Step 3 — pick the right quality gate

The `target_wer_max` in `quality_gate:` should be calibrated against the **multilingual baseline WER** for that language. From the Whisper paper :

| Language | tiny baseline WER | base baseline WER | Recommended `target_wer_max` (FR-fine-tune) |
|---|---|---|---|
| English | ~7 % | ~5 % | n/a (multilingual is fine) |
| French | ~50 % | ~25 % | tiny 0.20, base 0.10 |
| Spanish | ~40 % | ~20 % | tiny 0.20, base 0.10 |
| Portuguese | ~38 % | ~22 % | tiny 0.20, base 0.10 |
| Italian | ~45 % | ~25 % | tiny 0.20, base 0.12 |
| German | ~30 % | ~15 % | tiny 0.15, base 0.08 |
| Polish | ~50 % | ~28 % | tiny 0.25, base 0.15 |

Rule of thumb : target 2–3 × the multilingual base WER for tiny, 2 × for base. If you can't hit that, increase `max_train_hours` (10 h at a time) until you do, or accept the looser gate.

## Step 4 — make a golden eval set

Reuse `tests/fixtures/hydrate.py` to pull a 50-clip sample from FLEURS in your target language :

```bash
LANGUAGE=es_419 \
FIXTURES_DIR=tests/fixtures/golden_es \
uv run python tests/fixtures/hydrate.py
```

The script downloads 50 clips, writes `.wav` + `.ref.txt` + `manifest.json`. Commit the fixtures to the repo — they're small (~15 MB) and make the WER regression-testable.

FLEURS uses different language codes than ISO 639-1. The full list :

| Lang | FLEURS code |
|---|---|
| French | `fr_fr` |
| Spanish (LatAm) | `es_419` |
| Spanish (Spain) | (use es_419, same model) |
| Portuguese (BR) | `pt_br` |
| Italian | `it_it` |
| German | `de_de` |
| Polish | `pl_pl` |

## Step 5 — run the pipeline

Smoke first (validates wiring in ~5 min) :

```bash
uv run python pipelines/finetune.py --config configs/tiny-es.yaml --smoke
```

If the smoke run produces a non-zero `final_wer` and exits cleanly, you're good. Now the full thing :

```bash
uv run python pipelines/finetune.py --config configs/tiny-es.yaml
uv run python pipelines/finetune.py --config configs/base-es.yaml
```

Each takes 4-9 h on a 3090.

After both pass their quality gate, the script auto-pushes to HuggingFace. Then convert to CoreML on macOS :

```bash
uv run python pipelines/convert.py --hf-repo eborges78/whisper-tiny-spanish  --out dist/
uv run python pipelines/convert.py --hf-repo eborges78/whisper-base-spanish  --out dist/
```

Bench on the new golden set :

```bash
uv run python pipelines/benchmark.py --bundle dist/whisper-tiny-es-coreml-slim
uv run python pipelines/benchmark.py --bundle dist/whisper-base-es-coreml-slim
```

## Language-specific traps we know about

### Portuguese : MLS is PT-PT, your users are probably PT-BR

MLS Portuguese is mostly European Portuguese (LibriVox audiobooks from Portugal). If your downstream users are Brazilian, a model fine-tuned on MLS PT will :

- Get prosody right (clean reads OK)
- Mistranscribe nasals (`ão` vs `ãn`) more often
- Get vocabulary diffs (`telemóvel` PT vs `celular` BR)

Mitigations :
1. **Best** : mix in a PT-BR corpus. There's no equivalent of MLS for PT-BR ; the cleanest option as of 2026-05 is to hand-curate a few hours from public-domain Brazilian audiobooks.
2. **Pragmatic** : train PT-PT only, document the limitation, and rely on multilingual `base` for PT-BR fallback.
3. **Lazy** : skip the FR-style fine-tune for PT, ship the multilingual model. WER will be ~25 % on PT-BR but at least it won't hallucinate English.

### Spanish : LatAm vs Castilian

MLS Spanish has both, leaning Castilian. Less of a problem than PT because cross-dialect WER on Spanish is much smaller (~2-3 pts). Just ship one model and document it.

### German : compound words break the tokenizer

Whisper's BPE tokenizer trained on a 99-language mix doesn't have great German-specific coverage. WER on long compound words (e.g., `Donaudampfschifffahrtsgesellschaftskapitän`) is worse than expected. Adding a language-specific BPE pre-tokenizer could help but we haven't experimented.

### Polish / Czech / other Slavic : harder to fine-tune

These have richer inflection systems than Romance languages. Same 30 h MLS won't give the same WER reduction. Plan for 60-90 h cap on tiny and 120 h on base, or accept higher WER targets.

### Right-to-left scripts (Arabic, Hebrew) : not tested

The script assumes LTR text rendering for the WER metric. It probably works because jiwer doesn't care about direction, but neither the golden set nor the validator have been exercised on RTL. If you do this, please file an issue with your findings.

## Add the language to VocaRead

Once the bundles are converted and uploaded :

```swift
// VocaRead/Services/Whisper/WhisperValidator.swift

private func bundleFolder(for language: String, ramBudgetGB: Double) -> String? {
    switch (language, ramBudgetGB) {
    case ("fr", let ram) where ram < 3.5: return "whisper-tiny-fr-coreml-slim"
    case ("fr", _):                       return "whisper-base-fr-coreml-slim"
    case ("es", let ram) where ram < 3.5: return "whisper-tiny-es-coreml-slim"
    case ("es", _):                       return "whisper-base-es-coreml-slim"
    case ("pt", let ram) where ram < 3.5: return "whisper-tiny-pt-coreml-slim"
    case ("pt", _):                       return "whisper-base-pt-coreml-slim"
    default:                              return "whisper-tiny-slim"  // multilingual fallback
    }
}
```

Update `VocaReadTests/WhisperValidatorTests.swift` to cover the new language. Done.
