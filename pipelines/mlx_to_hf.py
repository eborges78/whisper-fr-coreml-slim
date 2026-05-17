"""Convert an MLX-format merged Whisper checkpoint to HuggingFace
PyTorch format so `whisperkit-generate-model` can ingest it.

`mlx-tune`'s `save_pretrained_merged()` emits the model in OpenAI's
original Whisper layout:

  merged/
    config.json               # ModelDimensions as JSON
    weights.safetensors       # state dict with OpenAI naming:
                              #   encoder.blocks.N.attn.{query,key,value,out}.weight
                              #   decoder.blocks.N.{attn,cross_attn,mlp_ln,…}.…
    tokenizer.json            # HF tokenizers JSON (mlx-tune ships this)
    processor_config.json
    tokenizer_config.json

HuggingFace expects:

  model.encoder.layers.N.self_attn.{q,k,v,out}_proj.weight
  model.decoder.layers.N.{self_attn,encoder_attn,fc1,fc2}.…

Two ways to bridge:

  1. Build the OpenAI `.pt` shape (`{model_state_dict, dims}`) and pipe
     through HF's official `convert_openai_to_hf.py` script.
  2. Apply the rename map directly (this script's choice — cuts the
     intermediate file and avoids re-downloading the tokenizer because
     mlx-tune already saved one).

We pick option 2 because the OpenAI→HF rename rules are short (~30
lines of regex) and deterministic. The risk of drift is low: OpenAI
hasn't changed Whisper's architecture since 2022.

Output is a standard `WhisperForConditionalGeneration` checkpoint
directory consumable by `whisperkit-generate-model --model-version
<local-path>` or `from_pretrained()`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import safetensors.torch as st
import torch


# ---------------------------------------------------------------------------
# Rename map (OpenAI → HF Transformers)
# ---------------------------------------------------------------------------

# Tuples of (openai_pattern, hf_replacement). Order matters — more
# specific rules first. The whisperkit-generate-model converter pins to
# HF naming, so this map must match the HF Whisper layout exactly.
RENAME_RULES: list[tuple[re.Pattern, str]] = [
    # Encoder
    (re.compile(r"^encoder\.conv1\.(weight|bias)$"),
     r"model.encoder.conv1.\1"),
    (re.compile(r"^encoder\.conv2\.(weight|bias)$"),
     r"model.encoder.conv2.\1"),
    (re.compile(r"^encoder\.positional_embedding$"),
     r"model.encoder.embed_positions.weight"),
    (re.compile(r"^encoder\.ln_post\.(weight|bias)$"),
     r"model.encoder.layer_norm.\1"),
    # Encoder blocks
    (re.compile(r"^encoder\.blocks\.(\d+)\.attn_ln\.(weight|bias)$"),
     r"model.encoder.layers.\1.self_attn_layer_norm.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.attn\.query\.(weight|bias)$"),
     r"model.encoder.layers.\1.self_attn.q_proj.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.attn\.key\.(weight|bias)$"),
     r"model.encoder.layers.\1.self_attn.k_proj.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.attn\.value\.(weight|bias)$"),
     r"model.encoder.layers.\1.self_attn.v_proj.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.attn\.out\.(weight|bias)$"),
     r"model.encoder.layers.\1.self_attn.out_proj.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.mlp_ln\.(weight|bias)$"),
     r"model.encoder.layers.\1.final_layer_norm.\2"),
    # mlx-tune's `mlp1` / `mlp2` = HF's `fc1` / `fc2`.
    (re.compile(r"^encoder\.blocks\.(\d+)\.mlp1\.(weight|bias)$"),
     r"model.encoder.layers.\1.fc1.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.mlp2\.(weight|bias)$"),
     r"model.encoder.layers.\1.fc2.\2"),
    # Some MLX variants emit `mlp.0` / `mlp.2` (Sequential modules); cover both.
    (re.compile(r"^encoder\.blocks\.(\d+)\.mlp\.0\.(weight|bias)$"),
     r"model.encoder.layers.\1.fc1.\2"),
    (re.compile(r"^encoder\.blocks\.(\d+)\.mlp\.2\.(weight|bias)$"),
     r"model.encoder.layers.\1.fc2.\2"),

    # Decoder
    (re.compile(r"^decoder\.token_embedding\.weight$"),
     r"model.decoder.embed_tokens.weight"),
    (re.compile(r"^decoder\.positional_embedding$"),
     r"model.decoder.embed_positions.weight"),
    (re.compile(r"^decoder\.ln\.(weight|bias)$"),
     r"model.decoder.layer_norm.\1"),
    # Decoder blocks: self-attention
    (re.compile(r"^decoder\.blocks\.(\d+)\.attn_ln\.(weight|bias)$"),
     r"model.decoder.layers.\1.self_attn_layer_norm.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.attn\.query\.(weight|bias)$"),
     r"model.decoder.layers.\1.self_attn.q_proj.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.attn\.key\.(weight|bias)$"),
     r"model.decoder.layers.\1.self_attn.k_proj.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.attn\.value\.(weight|bias)$"),
     r"model.decoder.layers.\1.self_attn.v_proj.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.attn\.out\.(weight|bias)$"),
     r"model.decoder.layers.\1.self_attn.out_proj.\2"),
    # Decoder blocks: cross-attention
    (re.compile(r"^decoder\.blocks\.(\d+)\.cross_attn_ln\.(weight|bias)$"),
     r"model.decoder.layers.\1.encoder_attn_layer_norm.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.cross_attn\.query\.(weight|bias)$"),
     r"model.decoder.layers.\1.encoder_attn.q_proj.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.cross_attn\.key\.(weight|bias)$"),
     r"model.decoder.layers.\1.encoder_attn.k_proj.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.cross_attn\.value\.(weight|bias)$"),
     r"model.decoder.layers.\1.encoder_attn.v_proj.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.cross_attn\.out\.(weight|bias)$"),
     r"model.decoder.layers.\1.encoder_attn.out_proj.\2"),
    # Decoder MLP
    (re.compile(r"^decoder\.blocks\.(\d+)\.mlp_ln\.(weight|bias)$"),
     r"model.decoder.layers.\1.final_layer_norm.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.mlp1\.(weight|bias)$"),
     r"model.decoder.layers.\1.fc1.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.mlp2\.(weight|bias)$"),
     r"model.decoder.layers.\1.fc2.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.mlp\.0\.(weight|bias)$"),
     r"model.decoder.layers.\1.fc1.\2"),
    (re.compile(r"^decoder\.blocks\.(\d+)\.mlp\.2\.(weight|bias)$"),
     r"model.decoder.layers.\1.fc2.\2"),
]


def rename(openai_key: str) -> str | None:
    """Apply the first matching rule, or return None for keys that
    don't fit the Whisper layout (we skip them with a warning)."""
    for pat, repl in RENAME_RULES:
        if pat.match(openai_key):
            return pat.sub(repl, openai_key)
    return None


# ---------------------------------------------------------------------------
# Config translation (OpenAI dims → HF WhisperConfig)
# ---------------------------------------------------------------------------

# OpenAI's `config.json` (ModelDimensions) → HF's `WhisperConfig` kwargs.
# Mapping cribbed from HF's own `convert_openai_to_hf.py`.
DIMS_TO_HF_CONFIG = {
    "n_mels": "num_mel_bins",
    "n_vocab": "vocab_size",
    "n_audio_ctx": "max_source_positions",
    "n_audio_state": "d_model",
    "n_audio_head": "encoder_attention_heads",
    "n_audio_layer": "encoder_layers",
    "n_text_ctx": "max_target_positions",
    "n_text_state": "d_model",
    "n_text_head": "decoder_attention_heads",
    "n_text_layer": "decoder_layers",
}


def build_hf_config(openai_dims: dict) -> dict:
    """Translate OpenAI's ModelDimensions JSON into kwargs for
    `transformers.WhisperConfig`."""
    cfg = {}
    for old, new in DIMS_TO_HF_CONFIG.items():
        if old in openai_dims:
            cfg[new] = openai_dims[old]
    # HF uses one `d_model` shared by encoder + decoder; OpenAI exposes
    # it twice and they're always equal in practice. Sanity-check.
    if openai_dims.get("n_audio_state") != openai_dims.get("n_text_state"):
        raise SystemExit(
            f"unexpected dims: n_audio_state={openai_dims.get('n_audio_state')} "
            f"≠ n_text_state={openai_dims.get('n_text_state')}"
        )
    # Whisper FFN dim is always 4×d_model (per the original paper).
    cfg["encoder_ffn_dim"] = 4 * cfg["d_model"]
    cfg["decoder_ffn_dim"] = 4 * cfg["d_model"]
    return cfg


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(merged_dir: Path, hf_out_dir: Path) -> None:
    """Read MLX merged checkpoint, write HF-format checkpoint."""
    weights_path = merged_dir / "weights.safetensors"
    config_path = merged_dir / "config.json"
    if not weights_path.exists():
        raise SystemExit(f"missing {weights_path}")
    if not config_path.exists():
        raise SystemExit(f"missing {config_path}")

    print(f"▶ Loading MLX weights from {weights_path}", file=sys.stderr)
    mlx_state = st.load_file(str(weights_path))
    openai_dims = json.loads(config_path.read_text())
    print(f"  {len(mlx_state)} tensors", file=sys.stderr)
    print(f"  dims: {openai_dims}", file=sys.stderr)

    # Rename tensors
    hf_state: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for k, v in mlx_state.items():
        new_k = rename(k)
        if new_k is None:
            skipped.append(k)
            continue
        # mlx-tune produces fp16 tensors; HF Whisper checkpoints are
        # canonically fp32. Cast up for loss-of-no-precision conversion;
        # whisperkit will re-quantize to INT8 on the way to CoreML.
        tensor = v.float()
        # Conv1d weight layout differs between MLX and PyTorch:
        #   MLX:    [out_channels, kernel_size, in_channels]
        #   PyTorch:[out_channels, in_channels, kernel_size]
        # Swap the last two axes for the two encoder convs. This is a
        # known quirk of mlx-whisper's port, not a bug.
        if new_k in ("model.encoder.conv1.weight", "model.encoder.conv2.weight"):
            tensor = tensor.permute(0, 2, 1).contiguous()
        hf_state[new_k] = tensor

    if skipped:
        print(f"⚠ Skipped {len(skipped)} unmapped tensors:", file=sys.stderr)
        for k in skipped[:10]:
            print(f"    {k}", file=sys.stderr)
        if len(skipped) > 10:
            print(f"    ... and {len(skipped) - 10} more", file=sys.stderr)

    # HF Whisper ties decoder embed_tokens with proj_out. Make sure both
    # are present in the state dict by aliasing if only one shape is.
    if ("model.decoder.embed_tokens.weight" in hf_state
            and "proj_out.weight" not in hf_state):
        hf_state["proj_out.weight"] = hf_state["model.decoder.embed_tokens.weight"]

    # Encoder positional embeddings are sinusoidal in Whisper — fixed,
    # not learned. mlx-tune correctly omits them from the merged
    # checkpoint, so HF can't load them by default. Re-generate them
    # here using OpenAI's exact formula (the one HF expects to find at
    # `model.encoder.embed_positions.weight`).
    if "model.encoder.embed_positions.weight" not in hf_state:
        import numpy as np
        length = openai_dims["n_audio_ctx"]
        channels = openai_dims["n_audio_state"]
        log_timescale_increment = (
            np.log(10000.0) / (channels // 2 - 1)
        )
        inv_timescales = np.exp(-log_timescale_increment * np.arange(channels // 2))
        scaled_time = np.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        pos = np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=1)
        hf_state["model.encoder.embed_positions.weight"] = torch.from_numpy(pos).float()
        print(f"  ▷ generated sinusoidal embed_positions[{length}, {channels}]",
              file=sys.stderr)

    print(f"▶ Renamed → {len(hf_state)} HF tensors", file=sys.stderr)

    # Build & save HF config
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    hf_config_kwargs = build_hf_config(openai_dims)
    config = WhisperConfig(**hf_config_kwargs)
    print(f"▶ HF config: d_model={config.d_model} "
          f"encoder_layers={config.encoder_layers} "
          f"decoder_layers={config.decoder_layers} "
          f"vocab_size={config.vocab_size}", file=sys.stderr)

    # Materialise the model on CPU, load our renamed weights, save.
    model = WhisperForConditionalGeneration(config)
    missing, unexpected = model.load_state_dict(hf_state, strict=False)
    if missing:
        print(f"⚠ {len(missing)} missing keys (first 5): {missing[:5]}", file=sys.stderr)
    if unexpected:
        print(f"⚠ {len(unexpected)} unexpected keys (first 5): {unexpected[:5]}", file=sys.stderr)

    hf_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(hf_out_dir))
    print(f"✓ HF model → {hf_out_dir}", file=sys.stderr)

    # Copy tokenizer + processor files (mlx-tune already saved them in
    # HF format, just propagate).
    import shutil

    for fname in ("tokenizer.json", "tokenizer_config.json",
                  "processor_config.json"):
        src = merged_dir / fname
        if src.exists():
            shutil.copy2(src, hf_out_dir / fname)
            print(f"  copied {fname}", file=sys.stderr)

    # `processor_config.json` from mlx-tune is sparse. Hand-write the
    # `preprocessor_config.json` HF expects (feature extractor params)
    # using values consistent with the OpenAI base checkpoint.
    preprocessor = {
        "chunk_length": 30,
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": openai_dims.get("n_mels", 80),
        "hop_length": 160,
        "n_fft": 400,
        "n_samples": 480000,
        "nb_max_frames": 3000,
        "padding_side": "right",
        "padding_value": 0.0,
        "processor_class": "WhisperProcessor",
        "return_attention_mask": False,
        "sampling_rate": 16000,
    }
    (hf_out_dir / "preprocessor_config.json").write_text(
        json.dumps(preprocessor, indent=2)
    )
    print("  wrote preprocessor_config.json", file=sys.stderr)

    # Generation config: pull the matching size from `openai/whisper-tiny`
    # (or `-base`, depending on dims). It contains the language-token
    # map without which `generate(language='fr', …)` raises a
    # "generation config is outdated" error. The architecture matches
    # 1:1 so the config is reusable across fine-tunes of the same size.
    base_size_map = {(4, 384): "openai/whisper-tiny",
                     (6, 512): "openai/whisper-base",
                     (12, 768): "openai/whisper-small"}
    key = (openai_dims["n_audio_layer"], openai_dims["n_audio_state"])
    base_repo = base_size_map.get(key, "openai/whisper-tiny")
    print(f"  ▷ pulling generation_config.json from {base_repo}", file=sys.stderr)
    try:
        from huggingface_hub import hf_hub_download
        src = hf_hub_download(base_repo, "generation_config.json")
        shutil.copy2(src, hf_out_dir / "generation_config.json")
    except Exception as exc:
        print(f"⚠ failed to pull generation_config: {exc}", file=sys.stderr)

    print(f"\n✅ Ready for whisperkit-generate-model --model-version {hf_out_dir}",
          file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merged-dir", type=Path, required=True,
                        help="MLX-tune merged dir (contains weights.safetensors + config.json)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Output HF-format checkpoint dir")
    args = parser.parse_args(argv)
    convert(args.merged_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
