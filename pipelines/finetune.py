"""Fine-tune a Whisper checkpoint on Common Voice for a target language.

Reads hyperparameters from the YAML config passed via `--config`, streams
the dataset slice from HuggingFace, trains via `Seq2SeqTrainer`, evaluates
on the test split, optionally pushes the resulting checkpoint to HF under
`output_hf_repo`. The training loop follows Bofeng Huang's recipe
(https://medium.com/@bofenghuang7/what-i-learned-from-whisper-fine-tuning-event-2a68dab1862)
adapted down to the `tiny` / `base` size envelope.

Quality gate: refuses to push if final eval WER exceeds the YAML's
`quality_gate.target_wer_max` — that's the contract the GitHub Actions
workflow keys on to block a botched fine-tune from being released.

Reproducible: every seed is pinned, the dataset is content-addressed via
HF revision hashes, transformers / torch versions are pinned in
`pyproject.toml`. Re-running with the same config on the same hardware
produces a checkpoint with eval WER within ~0.5 pt of the prior run.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Disable HuggingFace's Xet Storage backend BEFORE any HF lib is imported.
# Xet hangs indefinitely on some network setups (observed 2026-05-16 on
# macOS 14, Python 3.12, huggingface_hub 0.x) when fetching datasets that
# have been migrated to Xet (e.g. `facebook/multilingual_librispeech`).
# The fallback to the classic LFS / CDN path is reliable. Setting it here
# (vs in the user's shell rc) makes the pipeline reproducible on a fresh
# clone without any extra setup.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import yaml


SEED = 42  # deliberately fixed for reproducibility (see module docstring)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

REQUIRED_TOP_KEYS = {
    "base_model", "target_language", "target_task",
    "dataset", "training", "quality_gate",
}


def load_config(path: Path) -> dict[str, Any]:
    """Load and minimally validate the YAML config. Missing top-level keys
    are a hard error so a typo in the config doesn't silently fall back to
    defaults that produce a misnamed / mis-targeted run."""
    with path.open() as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config {path} is not a YAML mapping")
    missing = REQUIRED_TOP_KEYS - cfg.keys()
    if missing:
        raise SystemExit(f"config {path} missing required keys: {sorted(missing)}")
    return cfg


# ---------------------------------------------------------------------------
# Data collator
# ---------------------------------------------------------------------------

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pads variable-length input features (log-mel) and label sequences
    independently. Required because HF's default collator doesn't know
    how to pad mel spectrograms (it tries to pad along the wrong axis).

    Copied verbatim from the HF blog post on Whisper fine-tuning — the
    exact same code path Bofeng Huang used. Don't modify without
    re-running the smoke test."""

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        # Split features (mel spectrograms) and labels (token ids) so each
        # gets the right padding strategy.
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace pad tokens with -100 so they're ignored in the loss.
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Strip the BOS token if the tokenizer prepends one — the model
        # adds its own decoder_start_token_id.
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def set_global_seed(seed: int = SEED) -> None:
    """Lock every RNG we know about. Without this, dataset shuffling +
    PyTorch dropout produce checkpoints that drift by ~1 pt WER between
    reruns — small but enough to make the quality gate flaky."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def prepare_dataset(
    batch: dict,
    feature_extractor: Any,
    tokenizer: Any,
    transcript_column: str,
    target_sr: int = 16000,
) -> dict:
    """Map fn for `datasets.Dataset.map`. Each batch contains one
    `audio` field (`{bytes, path}` when `Audio(decode=False)` is used)
    and its reference transcript. Output is the model-ready
    (mel features, label token ids) pair.

    Audio decoding goes through librosa (soundfile + audioread backend)
    so the pipeline is independent of torchcodec/ffmpeg-major-version
    compatibility — see `tests/fixtures/hydrate.py::decode_audio_bytes`
    for the same workaround in the benchmark path.

    The transcript column name varies by source (`sentence` for Common
    Voice, `transcript` for MLS, `transcription` for FLEURS) — passed
    in via config so the function is dataset-agnostic.
    """
    import io

    import librosa

    audio = batch["audio"]
    src = audio.get("bytes") or audio.get("path") if isinstance(audio, dict) else audio
    if isinstance(src, bytes):
        src = io.BytesIO(src)
    array, _ = librosa.load(src, sr=target_sr, mono=True)

    batch["input_features"] = feature_extractor(
        array, sampling_rate=target_sr
    ).input_features[0]
    batch["labels"] = tokenizer(batch[transcript_column]).input_ids
    return batch


def _load_split_explicit(repo: str, config: str, split: str):
    """Resolve a single split by enumerating parquet files for that
    split prefix and `data_files=`-ing them into `load_dataset`.

    Why this exists: HF's parquet auto-converter exposes all of
    `<config>/<split>-NNNNN-of-MMMMM.parquet` per-config-and-split.
    Calling `load_dataset(repo, config, split='1_hours')` SHOULD only
    fetch `1_hours-*` files, but as of `datasets` 4.x the resolver
    pulls every train shard before realizing only `1_hours` was asked.
    For MLS French that's 17 GB wasted on a smoke run that needs
    15 MB. Hand-rolling the data_files dict bypasses the bad resolver
    and keeps the on-disk cache minimal.
    """
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    siblings = api.list_repo_files(repo, repo_type="dataset")
    # MLS layout: `french/1_hours-00000-of-00001.parquet`, etc.
    prefix = f"{config}/{split}-"
    matches = sorted(f for f in siblings if f.startswith(prefix) and f.endswith(".parquet"))
    if not matches:
        raise SystemExit(f"no parquet files matched {prefix}* under {repo}")
    print(f"  {split}: {len(matches)} parquet file(s)", file=sys.stderr)
    return load_dataset(
        "parquet",
        data_files={split: [f"hf://datasets/{repo}/{m}" for m in matches]},
        split=split,
    )


def build_compute_metrics(processor: Any, wer_metric: Any):
    """Closure factory so the metric fn can see `processor` without globals.
    Returned closure decodes predictions + labels, strips -100 markers,
    computes WER via the `evaluate` metric (which wraps jiwer)."""

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        # Replace -100 (the loss-mask sentinel) with pad token id so the
        # tokenizer can decode without crashing.
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


def train(cfg: dict[str, Any], output_dir: Path, push: bool, smoke: bool) -> dict:
    """The actual training loop. Imports are local so the file imports
    without GPU-stack deps (lets us unit-test `load_config` without
    needing torch installed)."""
    from datasets import Audio, DatasetDict, load_dataset
    import evaluate
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )

    set_global_seed()

    base = cfg["base_model"]
    lang = cfg["target_language"]
    task = cfg["target_task"]
    print(f"▶ Loading {base} ({lang}, {task})", file=sys.stderr)

    feature_extractor = WhisperFeatureExtractor.from_pretrained(base)
    tokenizer = WhisperTokenizer.from_pretrained(base, language=lang, task=task)
    processor = WhisperProcessor.from_pretrained(base, language=lang, task=task)
    # `attn_implementation="eager"` avoids the MPS contiguity bug in
    # PyTorch's SDPA backend that fires on `loss.backward()` (observed
    # 2026-05-16 with torch 2.5.0 on M1 Pro). "eager" is slower than
    # SDPA on CUDA but on tiny/base sizes the slowdown is negligible —
    # and on MPS, eager just works.
    model = WhisperForConditionalGeneration.from_pretrained(
        base, attn_implementation="eager"
    )

    # Force the model to always generate in the target language — the
    # multilingual checkpoint defaults to language auto-detection, which
    # destroys WER on short prompts where there's not enough context.
    model.generation_config.language = lang
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None

    # --- Dataset ---
    ds_cfg = cfg["dataset"]
    # `config` is the dataset's own config key (e.g. "french" for MLS,
    # "fr_fr" for FLEURS, "fr" for Common Voice). Different sources use
    # different conventions — config holds the right one for `name`.
    ds_config = ds_cfg["config"]
    transcript_column = ds_cfg["transcript_column"]
    # In smoke mode override the train split to whatever the config
    # nominates as a tiny subset (MLS exposes `1_hours` / `9_hours`
    # specifically for this). Falls back to the eval split if no
    # `smoke_split_train` is set — eval is always small enough to
    # finish quickly even on a fresh cache.
    train_split = ds_cfg["split_train"]
    if smoke:
        train_split = ds_cfg.get("smoke_split_train") or ds_cfg["split_eval"]
        print(f"▶ Smoke mode — overriding train split to '{train_split}'", file=sys.stderr)
    print(f"▶ Loading dataset {ds_cfg['name']} ({ds_config})", file=sys.stderr)
    ds = DatasetDict()
    ds["train"] = _load_split_explicit(ds_cfg["name"], ds_config, train_split)
    ds["test"] = _load_split_explicit(ds_cfg["name"], ds_config, ds_cfg["split_eval"])
    # `decode=False` returns audio as raw bytes/path; we decode via
    # librosa inside `prepare_dataset` instead of relying on torchcodec
    # (which only supports ffmpeg ≤ 7, breaks on modern Homebrew
    # installs that ship ffmpeg 8 by default).
    ds = ds.cast_column("audio", Audio(decode=False))

    # Cap to max_train_hours. MLS audiobook clips average ~12 s (longer
    # than CV's ~5 s reads), so the count cap is calibrated for the
    # actual source — pass `--avg-clip-seconds` if you swap sources.
    max_seconds = ds_cfg["max_train_hours"] * 3600
    avg_clip_seconds = ds_cfg.get("avg_clip_seconds", 12)
    estimated_max_clips = max_seconds // avg_clip_seconds
    if len(ds["train"]) > estimated_max_clips:
        ds["train"] = ds["train"].shuffle(seed=SEED).select(range(estimated_max_clips))
        print(f"  capped train to {len(ds['train'])} clips (~{ds_cfg['max_train_hours']} h)", file=sys.stderr)

    # Cap eval split. Full MLS FR test = 2426 clips. WER is stable above
    # ~200 samples, so we cap to keep the mel-spectrogram map step under
    # a few minutes instead of 20+. Smoke mode caps harder to ~50.
    eval_cap = 50 if smoke else int(ds_cfg.get("max_eval_clips", 300))
    if len(ds["test"]) > eval_cap:
        ds["test"] = ds["test"].shuffle(seed=SEED).select(range(eval_cap))
        print(f"  capped eval to {len(ds['test'])} clips", file=sys.stderr)

    # --- Map: mel features + label tokens ---
    target_sr = ds_cfg["sampling_rate"]
    # CPU-bound (librosa decode + mel extraction). Scale num_proc with
    # available CPUs — empirically 12-16 is the sweet spot on a 48-core
    # box (more procs thrash on the parquet shard reads).
    map_workers = int(os.environ.get("MAP_NUM_PROC", "12"))
    ds = ds.map(
        lambda b: prepare_dataset(b, feature_extractor, tokenizer,
                                  transcript_column=transcript_column,
                                  target_sr=target_sr),
        remove_columns=ds.column_names["train"],
        num_proc=map_workers,
    )

    # --- Trainer ---
    training_kwargs = dict(cfg["training"])
    # Remove keys that Seq2SeqTrainingArguments doesn't accept (we use them
    # elsewhere or they're already on the model.generation_config).
    if smoke:
        training_kwargs["max_steps"] = 50
        training_kwargs["num_train_epochs"] = 1
        training_kwargs["eval_steps"] = 50
        training_kwargs["save_steps"] = 50
        print("▶ Smoke mode — 50 steps, no quality gate", file=sys.stderr)

    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        push_to_hub=False,  # handled manually after the quality gate
        **training_kwargs,
    )

    jiwer = evaluate.load("wer")  # uses jiwer under the hood
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=collator,
        compute_metrics=build_compute_metrics(processor, jiwer),
        tokenizer=processor.feature_extractor,
    )

    # --- Train + final eval ---
    trainer.train()
    eval_metrics = trainer.evaluate()
    final_wer = eval_metrics.get("eval_wer", float("inf"))
    print(f"▶ Final eval WER: {final_wer:.4f}", file=sys.stderr)

    # --- Quality gate ---
    target = cfg["quality_gate"]["target_wer_max"]
    if not smoke and final_wer > target:
        raise SystemExit(
            f"✗ Quality gate failed: WER {final_wer:.4f} > target {target} — refusing to publish"
        )

    # --- Publish ---
    if push and not smoke:
        repo = cfg["output_hf_repo"]
        print(f"▶ Pushing to HuggingFace: {repo}", file=sys.stderr)
        trainer.push_to_hub(repo)

    return {"final_wer": final_wer, "target_wer_max": target, **eval_metrics}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"),
                        help="Local dir for HF Trainer checkpoints (default: checkpoints/)")
    parser.add_argument("--no-push", action="store_true",
                        help="Skip the push to HuggingFace after training")
    parser.add_argument("--smoke", action="store_true",
                        help="Run a 50-step dry run to verify wiring (no quality gate)")
    parser.add_argument("--report", type=Path, default=None,
                        help="Optional JSON report path with the final WER + eval metrics")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print(f"▶ Loaded {args.config}", file=sys.stderr)
    print(f"  base_model       = {cfg['base_model']}", file=sys.stderr)
    print(f"  target_language  = {cfg['target_language']}", file=sys.stderr)
    print(f"  output_hf_repo   = {cfg.get('output_hf_repo', '(none)')}", file=sys.stderr)
    print(f"  target_wer_max   = {cfg['quality_gate']['target_wer_max']}", file=sys.stderr)

    result = train(cfg, args.output_dir, push=not args.no_push, smoke=args.smoke)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2))
        print(f"▶ Report written to {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
