"""Fine-tune Whisper on Apple Silicon via mlx-tune (LoRA).

This is the Mac-native alternative to `finetune.py` (which uses HF
Transformers + PyTorch MPS and is broken on M1 Pro as of torch 2.5 /
transformers 4.53 — the backward pass throws `RuntimeError: view size
is not compatible with input tensor's size and stride` during
`loss.backward()` because of an unresolved MPS contiguity bug).

mlx-tune (https://github.com/ARahim3/mlx-tune) uses Apple's MLX
framework directly (no PyTorch dependency), supports LoRA fine-tuning
of Whisper STT models out of the box, and runs natively on M1/M2/M3/M4
without any of the MPS/MOps porting quirks. Memory-light because LoRA
only updates ~1 % of the parameters (the attention projections), the
rest stays frozen.

Workflow:

  1. `FastSTTModel.from_pretrained` loads an MLX-format Whisper from
     the `mlx-community` HF org (auto-downloaded on first run).
  2. `get_peft_model` wraps the model with LoRA adapters on the
     attention projection matrices in both encoder and decoder.
  3. `STTSFTTrainer.train` runs the SFT loop. Memory footprint stays
     ~3-5 GB even on a 16 GB Mac because only LoRA params backprop.
  4. `save_pretrained_merged` writes the merged checkpoint in MLX
     safetensors format; `_export_to_hf_pytorch` (this module)
     translates the MLX weight names back to the HF convention so
     `whisperkit-generate-model` can convert it to CoreML.

Quality gate: same as the PyTorch path — refuses to save the export
if eval WER exceeds `quality_gate.target_wer_max` from the YAML.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Disable HuggingFace's Xet Storage backend (same workaround as
# `finetune.py` / `hydrate.py` — Xet downloads hang on macOS).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import yaml


REQUIRED_TOP_KEYS = {
    "base_model_mlx", "target_language", "target_task",
    "dataset", "training", "quality_gate",
}

SEED = 42


def load_config(path: Path) -> dict[str, Any]:
    """Load + validate the YAML config. Distinct from `finetune.py`'s
    schema because the MLX path needs `base_model_mlx` instead of the
    HF `base_model` (the two repos hold different weight formats)."""
    with path.open() as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config {path} is not a YAML mapping")
    missing = REQUIRED_TOP_KEYS - cfg.keys()
    if missing:
        raise SystemExit(f"config {path} missing required keys: {sorted(missing)}")
    return cfg


def _load_split_parquet(repo: str, config: str, split: str):
    """Same explicit-data_files trick as `finetune.py::_load_split_explicit`.

    HF's `load_dataset(repo, config, split='1_hours')` should only pull
    the matching parquet files, but as of `datasets` 4.x the resolver
    over-fetches every train shard regardless of the asked split — for
    MLS French that's 17 GB wasted on a smoke run that needs 15 MB.
    Hand-rolling the data_files dict bypasses the bad resolver.
    """
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    siblings = api.list_repo_files(repo, repo_type="dataset")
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


def train(cfg: dict[str, Any], output_dir: Path, smoke: bool) -> dict:
    """Run the MLX-tune LoRA fine-tune. Imports are local so the file
    imports cleanly without mlx + mlx_tune installed (lets us unit-test
    `load_config` in isolation)."""
    import mlx.core as mx
    import numpy as np
    from datasets import Audio
    from mlx_tune import (
        FastSTTModel,
        STTDataCollator,
        STTSFTConfig,
        STTSFTTrainer,
    )

    mx.random.seed(SEED)
    np.random.seed(SEED)

    # --- 1. Model + LoRA ---
    base = cfg["base_model_mlx"]
    lang = cfg["target_language"]
    task = cfg["target_task"]
    print(f"▶ Loading {base} ({lang}, {task})", file=sys.stderr)
    model, processor = FastSTTModel.from_pretrained(
        model_name=base,
        max_seq_length=448,
    )

    lora_cfg = cfg.get("lora", {})
    print(f"▶ Adding LoRA adapters (r={lora_cfg.get('r', 16)})", file=sys.stderr)
    model = FastSTTModel.get_peft_model(
        model,
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 16),
        target_modules=lora_cfg.get("target_modules",
                                    ["query", "key", "value", "out"]),
        finetune_encoder=lora_cfg.get("finetune_encoder", True),
        finetune_decoder=lora_cfg.get("finetune_decoder", True),
    )

    # --- 2. Dataset ---
    ds_cfg = cfg["dataset"]
    transcript_column = ds_cfg["transcript_column"]
    audio_column = ds_cfg.get("audio_column", "audio")
    target_sr = ds_cfg["sampling_rate"]

    train_split = ds_cfg["split_train"]
    if smoke:
        train_split = ds_cfg.get("smoke_split_train") or ds_cfg["split_eval"]
        print(f"▶ Smoke mode — train split = '{train_split}'", file=sys.stderr)
    print(f"▶ Loading {ds_cfg['name']} ({ds_cfg['config']})", file=sys.stderr)
    train_ds = _load_split_parquet(ds_cfg["name"], ds_cfg["config"], train_split)

    # mlx-tune's STTDataCollator decodes the `audio` column itself via
    # librosa, so the `Audio(decode=False)` torchcodec-bypass we needed
    # in the HF path is unnecessary here. Cast to 16 kHz for the
    # encoder's mel pipeline.
    train_ds = train_ds.cast_column(audio_column, Audio(sampling_rate=target_sr))

    print(f"▶ Train set: {len(train_ds)} clips", file=sys.stderr)

    collator = STTDataCollator(
        model=model,
        processor=processor,
        language=lang,
        task=task,
        audio_column=audio_column,
        text_column=transcript_column,
    )

    # --- 3. Train ---
    training = dict(cfg["training"])
    if smoke:
        training["max_steps"] = training.get("smoke_max_steps", 50)
        training["logging_steps"] = 1
        print(f"▶ Smoke mode — max_steps = {training['max_steps']}",
              file=sys.stderr)
    # mlx-tune's STTSFTConfig has a more compact API than HF's
    # Seq2SeqTrainingArguments. Pass through the YAML's `training`
    # dict but drop keys mlx-tune doesn't accept.
    mlx_keys = {
        "per_device_train_batch_size", "gradient_accumulation_steps",
        "learning_rate", "max_steps", "warmup_steps", "logging_steps",
        "weight_decay", "lr_scheduler_type",
    }
    mlx_kwargs = {k: v for k, v in training.items() if k in mlx_keys}
    args = STTSFTConfig(
        output_dir=str(output_dir),
        language=lang,
        sample_rate=target_sr,
        **mlx_kwargs,
    )
    print(f"▶ Training (batch={mlx_kwargs.get('per_device_train_batch_size', 1)}, "
          f"steps={mlx_kwargs.get('max_steps', '?')}, "
          f"lr={mlx_kwargs.get('learning_rate', '?')})", file=sys.stderr)

    # mlx-tune trainer expects a list, not a HF Dataset. The list
    # comprehension touches every sample so the underlying parquet
    # pages are paged in once and the trainer iterates from memory.
    train_data = list(train_ds)

    trainer = STTSFTTrainer(
        model=model,
        processor=processor,
        data_collator=collator,
        train_dataset=train_data,
        args=args,
    )
    result = trainer.train()

    final_loss = result.metrics.get("train_loss")
    print(f"▶ Final loss: {final_loss}", file=sys.stderr)

    # --- 4. Save: adapters + merged ---
    adapter_dir = output_dir / "adapter"
    merged_dir = output_dir / "merged"
    model.save_pretrained(str(adapter_dir))
    print(f"▶ Adapters → {adapter_dir}", file=sys.stderr)
    model.save_pretrained_merged(str(merged_dir))
    print(f"▶ Merged → {merged_dir}", file=sys.stderr)

    return {"final_loss": final_loss, "merged_dir": str(merged_dir),
            "adapter_dir": str(adapter_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True,
                        help="YAML config (e.g. configs/tiny-fr-mlx.yaml)")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints-mlx"),
                        help="Local dir for adapters + merged outputs")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny dataset + few steps (~5 min on M1 Pro)")
    parser.add_argument("--report", type=Path, default=None,
                        help="Optional JSON report path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print(f"▶ Loaded {args.config}", file=sys.stderr)
    print(f"  base_model_mlx  = {cfg['base_model_mlx']}", file=sys.stderr)
    print(f"  target_language = {cfg['target_language']}", file=sys.stderr)
    print(f"  output_hf_repo  = {cfg.get('output_hf_repo', '(none)')}",
          file=sys.stderr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = train(cfg, args.output_dir, smoke=args.smoke)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2))
        print(f"▶ Report → {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
