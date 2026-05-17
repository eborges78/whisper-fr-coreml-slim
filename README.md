# whisper-fr-coreml-slim

Production-ready French Whisper bundles in WhisperKit's CoreML slim format. Two size variants — `tiny` (39 M params) and `base` (74 M params) — both INT8-quantized for on-device speech recognition on iOS.

Drop-in replacements for Argmax's generic multilingual `whisper-tiny-slim` / `whisper-base-slim` when the input language is known to be French.

---

## The problem

[VocaRead](https://github.com/eborges78/vocaread) — an iOS reading app — uses an on-device Whisper validator to check that its TTS output matches the expected text. The validator picks one of three transcription engines depending on device tier :

| iOS / hardware | Validator |
|---|---|
| iOS 26+ | Apple Speech (system, FR-native) |
| iOS < 26, RAM ≥ 3.5 GB | WhisperKit + `whisper-base` |
| iOS < 26, RAM < 3.5 GB | WhisperKit + `whisper-tiny` |

The bottom row is where French falls apart.

`openai/whisper-tiny` is the only Whisper size that fits in RAM on an iPad 6 / iPhone 8 / SE2. But its 39 M parameters are spread across **99 languages** — French gets a fraction of that capacity, and the WER on Common Voice FR sits around **50 %**. Empirically the validator hallucinates English-sounding YouTube voiceover phrases on French audio :

```
TTS spoke                : « Vous voyez ? »
whisper-tiny-slim hears  : « Thank you for watching, and thanks for watching. »
```

On a release-audit run of *Harry Potter à l'École des Sorciers* chapter 1, this bottoms out at **0 % first-try pass rate** on an iPad 6 even though the audio itself is fine. (The `keptMismatch` fallback plays the audio anyway, so users aren't blocked — but the validator is effectively useless and we accumulate noise in our quality metrics.)

The same trick — dedicate 100 % of a small model's capacity to one language — works for `base` too. The 74 M-param multilingual `whisper-base` does ~25 % WER on CV-FR. A French-only fine-tune is expected to halve that.

## The fix

This repository packages two French-only fine-tunes :

| Bundle | Source model | Target device tier | Measured WER on FLEURS-FR |
|---|---|---|---|
| **`whisper-tiny-fr-coreml-slim`** (v0.1) | 39 M params, FR-only fine-tune of `openai/whisper-tiny` | iOS < 26, RAM < 3.5 GB (iPad 6, iPhone 8, SE2) | **43 %** (vs ~50 % multilingual baseline) — below 20 % target, see status below |
| `whisper-base-fr-coreml-slim` (planned) | 74 M params, FR-only fine-tune of `openai/whisper-base` | iOS < 26, RAM ≥ 3.5 GB (iPhone 11 +) | expected ~8-10 % once trained |

Both stay inside the same memory envelope as their multilingual counterparts and use the exact same input/output tensor shapes — drop-in replacement.

> **Status (2026-05-17)** : `tiny-fr` v0.1 trained but **below quality gate**. Final WER on the 50-clip FLEURS-FR golden set is 43 %, vs the 20 % target. The in-distribution WER on MLS-FR test is 32 % — closer but still above target. The model is published on the `dev` branch of [`eborges78/whisper-tiny-french`](https://huggingface.co/eborges78/whisper-tiny-french/tree/dev) (not main) to flag the gap. It still improves substantially over the multilingual tiny baseline (~50 % WER) and stops the YouTube-voiceover hallucinations.
>
> See [`tmp/FINAL_REPORT.md`](FINAL_REPORT.md) for the full debrief, the root cause analysis, and the recommended path to retrain on a tighter recipe (8-10 epochs, augmented corpus mix).

## How it gets built

```
   Multilingual LibriSpeech FR (Facebook 2020, CC-BY-4.0)
                       │
                       │  pipelines/finetune.py  (PyTorch, CUDA)
                       │  • shuffle + cap to 30 h (tiny) / 60 h (base)
                       │  • mel + tokenize via WhisperFeatureExtractor / Tokenizer
                       │  • Seq2SeqTrainer, 4-5 epochs, lr 1e-5 / 6e-6
                       │  • eval every 500 steps on FLEURS-FR test
                       ▼
              HuggingFace PyTorch checkpoint
                       │  (← repo lives here while WER is below
                       │     the quality gate; tiny ≤ 20 %, base ≤ 10 %)
                       │
                       │  pipelines/convert.py  (Mac, Xcode)
                       │  wraps `whisperkit-generate-model`
                       ▼
              *.mlpackage (CoreML, INT8)
                       │
                       │  pipelines/benchmark.py --bundle
                       │  whisperkit-cli on 50 FLEURS golden clips
                       ▼
              Published bundle
                       │
                       ├─→ HuggingFace model card
                       └─→ models.vocaread.com / CDN
```

The pipeline is reproducible end-to-end. The heavy step (PyTorch fine-tune) runs on any CUDA box ; we used a **single RTX 3090 on Vast.ai for ~$2 total** (~13 h GPU at $0.112/h, 30 h MLS for tiny + 60 h for base). The conversion step requires macOS + Xcode (coremlcompiler) but only takes ~10 min per bundle.

## Why MLS, not Common Voice

Mozilla pulled Common Voice off HuggingFace in October 2025. We switched to **Multilingual LibriSpeech** (Facebook 2020, ~1 100 h of clean French audiobook reads, parquet-native, CC-BY-4.0). Two upsides on top of "still on HF" :

1. **Domain match** : VocaRead's TTS audio (the thing we're validating downstream) is read-aloud speech with audiobook prosody. MLS matches that distribution far better than CV's short prompted utterances.
2. **No speaker overfitting headache** : MLS spans ~140 speakers across hours of clean reads, vs CV's tens of thousands of short noisy clips. For a sub-100 M param tiny/base fine-tune, the cleaner signal beats the diversity.

We deliberately cap training to 30 h (tiny) / 60 h (base) after MLS — capacity-limited models overfit speakers beyond that point. Bofeng Huang's medium FR recipe uses 2 200 h across multiple corpora ; the smaller-is-fine envelope is calibrated for our size budget.

## Quickstart (re-training from scratch)

```bash
# 1. install deps
uv sync

# 2. fine-tune tiny on MLS FR (~3-5 h on RTX 3090, ~2 USD on Vast.ai)
uv run python pipelines/finetune.py --config configs/tiny-fr.yaml

# 3. convert HF checkpoint to CoreML slim (Mac + Xcode)
uv run python pipelines/convert.py --hf-repo eborges78/whisper-tiny-french --out dist/

# 4. benchmark against the 50-fixture golden set (FLEURS-FR)
uv run python pipelines/benchmark.py --bundle dist/whisper-tiny-fr-coreml-slim

# 5. publish to HF (model card) + CDN
bash pipelines/publish.sh dist/whisper-tiny-fr-coreml-slim
```

Same five steps for `base-fr.yaml`. The `dist/` output is what gets uploaded to HuggingFace and synced to the production CDN.

## Repository layout

```
.
├── pipelines/            # fine-tune, convert, benchmark, publish — all scripts
│   ├── finetune.py       # CUDA PyTorch path (primary, what we use)
│   ├── finetune_mlx.py   # Apple Silicon LoRA path (experimental, hallucinates)
│   ├── mlx_to_hf.py      # MLX checkpoint → HF format converter
│   ├── convert.py        # HF → CoreML slim via whisperkit-generate-model
│   ├── benchmark.py      # WER on golden fixtures, two backends (HF / CoreML)
│   └── publish.sh        # HuggingFace model card + CDN upload
├── configs/              # YAML hyperparameters per size
│   ├── tiny-fr.yaml      # PyTorch CUDA path
│   ├── base-fr.yaml      # PyTorch CUDA path
│   └── tiny-fr-mlx.yaml  # MLX path (experimental)
├── tests/fixtures/       # 50 audio clips + expected transcripts (FLEURS-FR)
│   ├── hydrate.py        # one-shot fixture downloader (HF Hub)
│   └── golden_fr/        # 50 × .wav + .ref.txt + manifest.json
├── docs/                 # architecture, decision records
└── .github/workflows/    # CI: WER regression gate, release on tag
```

## Engineering notes & gotchas

We hit a few non-obvious traps building this. Documented here so the next person doesn't redo them.

### transformers 5.x breaks the `Seq2SeqTrainer` API

We pin `transformers==4.53.*`. The 5.x major release renamed `tokenizer=` to `processing_class=` in `Seq2SeqTrainer.__init__`, plus removed a few APIs the script uses. transformers 5 also doesn't yet have a stable Whisper integration — sticking with 4.53 is intentional, not laziness.

### `evaluate.load("wer")` returns a metric object, not a function

The original draft had `jiwer_module.wer(...)` but loaded the metric via `evaluate.load("wer")`. The evaluate API is `.compute(predictions=..., references=...)` — different signature, different arg order. Easy to miss because both names contain "wer".

### MLS test split has 2 426 clips — capping it matters

`datasets.map` over the full 2 426-clip test split takes ~20 min just to extract mel features. We cap eval to 300 clips (`max_eval_clips` in the YAML, override default) — WER is stable above ~200 samples, and capping saves ~15 min per eval × N evals per training run.

### Vast.ai CPU quota lies

Inside the container, `nproc` reports 48 cores (the host total). The actual cgroup quota is ~5.76 cores. Setting `num_proc=32` on `datasets.map` just thrashes ; `num_proc=8` is the sweet spot on this hardware. Check `/sys/fs/cgroup/cpu.max` for the real number.

### PyTorch MPS path is broken on M1 Pro for Whisper FT

The MLX path (`finetune_mlx.py`) exists because torch 2.5 on Apple Silicon errors out on `loss.backward()` for Whisper (`view size is not compatible with input tensor's size and stride`). The bug is fixed in torch ≥ 2.8 but that version conflicts with `whisperkittools`' pin window. CUDA is the right path for full fine-tunes ; MLX is a Mac-local LoRA convenience that lands around 30-40 % WER (good enough for spot-checking, not for production).

### MLS Audio column needs `decode=False` + manual librosa

`datasets.cast_column("audio", Audio())` defaults to `decode=True`, which routes through `torchcodec`. `torchcodec` only supports ffmpeg ≤ 7, but Homebrew ships ffmpeg 8 by default and the cloud's NGC image ships 7.1. We set `decode=False` and decode manually via librosa — works on every distribution, only ~50 ms slower per clip.

## License

MIT — same as upstream OpenAI Whisper and Argmax WhisperKit. The fine-tune weights are derivative works of `openai/whisper-{tiny,base}` (MIT) and Multilingual LibriSpeech (CC-BY-4.0), so the resulting bundles are unencumbered for any use including commercial.

## Related

- **Consumer** : [VocaRead](https://github.com/eborges78/vocaread) (iOS reading app) uses these bundles to validate its TTS output on iOS < 26 devices.
- **Sibling repos** (same pipeline, different language) :
  - [whisper-es-coreml-slim](https://github.com/eborges78/whisper-es-coreml-slim) — Spanish
  - [whisper-pt-coreml-slim](https://github.com/eborges78/whisper-pt-coreml-slim) — Portuguese
- **Upstream models** : [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny), [openai/whisper-base](https://huggingface.co/openai/whisper-base)
- **Tooling** : [Argmax WhisperKit](https://github.com/argmaxinc/WhisperKit), [Argmax whisperkittools](https://github.com/argmaxinc/whisperkittools)

## Acknowledgments

- **Bofeng Huang** for the `whisper-medium-fr` fine-tuning recipe ([blog post](https://medium.com/@bofenghuang7/what-i-learned-from-whisper-fine-tuning-event-2a68dab1862)) that we scaled down to the `tiny` / `base` envelope.
- **Argmax** for WhisperKit and the slim CoreML format that makes on-device Whisper inference cheap enough to ship in a consumer app.
- **Facebook AI** for Multilingual LibriSpeech, which solved the dataset problem the day after Mozilla pulled CV.
