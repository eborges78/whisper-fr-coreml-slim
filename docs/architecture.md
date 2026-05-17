# Architecture

## The problem

Whisper's official multilingual `tiny` (39 M params) and `base` (74 M) models distribute their capacity across 99 languages. French gets a fraction of each parameter budget — empirical WER on Common Voice FR sits around 50 % for tiny and 25 % for base. On iOS devices running iOS < 26 (no Apple Speech) and with < 3.5 GB RAM (can't fit `small` or larger), those multilingual checkpoints are the only option. Result : the validator returns gibberish on French audio, and the TTS-side retry loop runs blind.

The single-language fix is well-known : redirect all the model capacity to one language and the WER drops by roughly 4-5×. Bofeng Huang did this for medium and large ; nobody did it for tiny because medium WER of 9 % beats every other approach for general ASR. But our use case is **on-device validator on memory-starved hardware**, not general ASR, so tiny becomes the right target.

## The pipeline

Four stages, each a single CLI script in `pipelines/` :

```
[MLS FR (Facebook)] ─┐
                     ├──▶ finetune.py ─▶ HF checkpoint ─▶ convert.py ─▶ CoreML slim ─┬─▶ HuggingFace
[openai/whisper-tiny]                         │                                      │
                                              └──▶ benchmark.py (HF)                 └─▶ models.vocaread.com
                                                                                            ▲
                                                            benchmark.py (CoreML) ──────────┘
                                                                                       (release gate)
```

Each script is idempotent and resumable. The HF push is content-addressed so a re-run with the same training config produces the same hash.

### Dataset choice (MLS, not Common Voice)

Mozilla pulled Common Voice off HuggingFace in October 2025 — `load_dataset("mozilla-foundation/common_voice")` no longer resolves. We migrated to Multilingual LibriSpeech (Facebook 2020) for three reasons :

1. **Still on HF and parquet-native** : works with `load_dataset` zero-friction
2. **Better domain match** : VocaRead's TTS audio is audiobook prosody, MLS is audiobook reads
3. **Cleaner speaker distribution** : ~140 readers across hundreds of hours vs CV's tens of thousands of short noisy clips — easier for a sub-100 M param model to extract a stable signal

The downside is licensing : CC-BY-4.0 requires attribution (the upstream Facebook MLS paper), where CV was CC-0. This is reflected in the model card and the README.

## Quality gates

Two gates in the pipeline, both blocking :

1. **Post fine-tune** — `target_wer_max` in the YAML config. tiny-fr target is 20 % WER on FLEURS-FR test split (vs ~50 % multilingual baseline) ; base-fr target is 10 % (vs ~25 %).

2. **Post conversion** — `--max-wer` flag on `benchmark.py`. Same thresholds. This is the gate that catches "the quantization broke the model" failures, which `coremltools` will not detect on its own.

Both gates write a JSON report to `dist/benchmark.json` so the GitHub Actions workflow can include the WER in the release notes.

## Why two sizes (tiny + base)

`VocaRead.WhisperValidator.swift` selects the bundle at load time based on device RAM :

| Device RAM | Selected bundle |
|---|---|
| < 3.5 GB | tiny-fr-coreml-slim |
| ≥ 3.5 GB | base-fr-coreml-slim |

We ship both because a single bundle wouldn't fit all targets :
- tiny only → iPhone 11+ users get worse quality than they could afford
- base only → iPad 6 / iPhone 8 / SE2 OOM on cold start

The two-size matrix is a direct port of WhisperKit's upstream choice ; we just specialize each size per language.

## Why MIT license

Three downstream constraints converge here :
- `openai/whisper` is MIT — derivative weights inherit the license
- Multilingual LibriSpeech is CC-BY-4.0 — passes through with attribution requirement, satisfied via the model card and README
- `argmaxinc/whisperkit` and `whisperkittools` are MIT

So MIT + an MLS attribution line is forced by the upstream stack. Any commercial restriction would create a license-compatibility problem.

## Why publish to HuggingFace at all

The iOS app fetches from `models.vocaread.com` for latency, so the HuggingFace upload is technically optional. We do it anyway for three reasons :

1. **Discoverability.** A `whisper-tiny-fr-coreml-slim` searchable on HF is the only way another iOS dev with the same problem will find our solution. Free contribution to the ecosystem.

2. **Reproducibility.** The HF model card pins the training config, the source dataset revision, and the conversion script's git SHA. Anyone can rebuild the bundle from scratch and verify the hash matches — that's the open-source contract.

3. **Backup.** If the production CDN goes down or a future build accidentally overwrites a known-good bundle, the HF copy is the recovery point.

## Two training paths (CUDA + MLX)

We maintain two parallel implementations of the fine-tune step :

- **`pipelines/finetune.py` (PyTorch, CUDA)** — the production path. Runs on any Linux + NVIDIA box, used for the official releases. ~4-9 h on an RTX 3090.
- **`pipelines/finetune_mlx.py` (Apple MLX, LoRA)** — the experimental path. Runs natively on Apple Silicon ; no cloud rental needed. ~20 min wall-clock for a smoke run on M1 Pro.

The MLX path exists because `torch.backends.mps` is broken on M1 Pro for Whisper FT (`view size is not compatible` error on `loss.backward()` with torch ≤ 2.7). This will be fixed in torch ≥ 2.8 but that version conflicts with `whisperkittools`' pin window, so MLX remains the only path to iterate locally on a Mac.

Quality-wise, the MLX path produces noticeably worse models — LoRA-only updates + smaller dataset cap + no eval-during-training. We use it for prompt/hyperparam experimentation only, never for production releases. The CUDA path is the ground truth.

## Eval methodology

We use **FLEURS-FR** (`google/fleurs`, config `fr_fr`, split `test`) for evaluation rather than MLS test. Why use a different distribution for eval than training :

1. **No overfit to MLS speakers.** Training on MLS and evaluating on MLS would let the model memorize speaker timbres rather than learn the language. FLEURS has different speakers.
2. **Tougher distribution.** FLEURS is short read prompts (~10 s clips) vs MLS's long audiobook segments. Generalization across clip length is exactly what we need for VocaRead, which validates short TTS phrases.
3. **Standard benchmark.** FLEURS is the standard cross-lingual ASR benchmark — published WER numbers are directly comparable to the Whisper paper and Bofeng Huang's recipe.

We sample 50 clips from FLEURS-FR for the golden set committed to git (`tests/fixtures/golden_fr/`), and cap the in-training eval to 300 clips. The 50-clip golden set lets us regression-test the CoreML bundle on a Mac without rehydrating FLEURS from HF.
