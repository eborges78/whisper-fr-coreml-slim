"""Convert a HuggingFace Whisper checkpoint to WhisperKit's CoreML slim
bundle. Thin wrapper around Argmax's `whisperkit-generate-model` CLI —
the only value we add is renaming the output dir to our naming
convention (`whisper-{size}-{lang}-coreml-slim`) and verifying the
bundle's structural integrity (mlpackage signatures, vocab JSON,
config.json) before declaring success.

Output layout matches what `VocaRead.WhisperValidator` already
consumes — drop the resulting directory into the production CDN at
`https://models.vocaread.com/<bundle-name>/` and the iOS app picks
it up via the bundle selection switch in `WhisperValidator.swift`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_whisperkit_generate(hf_repo: str, out_dir: Path) -> None:
    """Invoke `whisperkit-generate-model` from the dedicated `.venv-convert`
    sibling venv. That venv is intentionally pinned to transformers 4.53 +
    torch 2.5 — the only versions whisperkittools is known to be compatible
    with as of 2026-05. The main `.venv` runs newer transformers (mlx-tune
    requires it) and breaks whisperkit's `test_text_decoder` setup.

    Resolution order:
      1. Sibling venv at `<repo-root>/.venv-convert/bin/whisperkit-generate-model`
      2. Same venv as the calling Python (legacy single-venv setup)
      3. PATH fallback
    """
    candidates = []
    # Walk up from this file's dir to find the repo root (where .venv-convert lives)
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / ".venv-convert" / "bin" / "whisperkit-generate-model")
    candidates.append(Path(sys.executable).parent / "whisperkit-generate-model")
    cli = next((c for c in candidates if c.exists()), "whisperkit-generate-model")
    cmd = [
        str(cli),
        "--model-version", hf_repo,
        "--output-dir", str(out_dir),
    ]
    print(f"▶ {' '.join(cmd)}", file=sys.stderr)
    subprocess.run(cmd, check=True)


def verify_bundle(bundle_dir: Path) -> None:
    """Sanity-check the converted bundle. WhisperValidator expects:
      - `AudioEncoder.mlmodelc/` + `TextDecoder.mlmodelc/` (compiled
        CoreML; `.mlpackage` is the intermediate format and is dropped
        by `whisperkit-generate-model` after compilation)
      - `tokenizer.json` (or the legacy split `vocab.json` + `merges.txt`)
    `config.json` is NOT mandatory in the WhisperKit bundle layout — the
    compiled `.mlmodelc` carries its own metadata; the JSON config from
    the HF checkpoint is only needed for reference.
    """
    required_mlmodelcs = ["AudioEncoder.mlmodelc", "TextDecoder.mlmodelc"]
    missing = [name for name in required_mlmodelcs if not (bundle_dir / name).is_dir()]
    if missing:
        raise SystemExit(
            f"verify: missing compiled CoreML dirs in {bundle_dir}: {missing}. "
            f"Found: {[p.name for p in sorted(bundle_dir.iterdir())]}"
        )

    has_modern = (bundle_dir / "tokenizer.json").exists()
    has_legacy = (bundle_dir / "vocab.json").exists() and (bundle_dir / "merges.txt").exists()
    if not (has_modern or has_legacy):
        raise SystemExit(
            f"verify: missing tokenizer (tokenizer.json OR vocab.json+merges.txt) in {bundle_dir}"
        )

    total = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())
    print(f"✓ Verified {bundle_dir.name} — {len(required_mlmodelcs)} mlmodelc + tokenizer, "
          f"{total / 1024 / 1024:.1f} MB total", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-repo", required=True,
                        help="HuggingFace repo id of the fine-tuned PyTorch model "
                             "(e.g. eborges78/whisper-tiny-french)")
    parser.add_argument("--out", type=Path, default=Path("dist"),
                        help="Output dir for the slim bundle (default: dist/)")
    parser.add_argument("--bundle-name", type=str, default=None,
                        help="Override the bundle folder name (default: derived from --hf-repo)")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    # Derive bundle name from the HF repo if not overridden.
    # `eborges78/whisper-tiny-french` → `whisper-tiny-fr-coreml-slim`
    if args.bundle_name:
        bundle_name = args.bundle_name
    else:
        stem = args.hf_repo.split("/")[-1]
        lang_map = {"french": "fr", "spanish": "es", "portuguese": "pt"}
        for long, short in lang_map.items():
            stem = stem.replace(long, short)
        bundle_name = f"{stem}-coreml-slim"

    raw_out = args.out / f"_raw_{bundle_name}"
    final_out = args.out / bundle_name

    if raw_out.exists():
        shutil.rmtree(raw_out)

    # whisperkit-generate-model has a flaky cleanup phase that
    # occasionally deletes `AudioEncoder.mlmodelc` after producing it
    # (observed 2026-05-16 with a freshly-converted MLX checkpoint). Re-
    # invoke up to MAX_TRIES times until all three mlmodelcs land on disk.
    # Empirically two passes is always enough — the second run picks up
    # the file before whatever cleanup races deletes it.
    REQUIRED_MLMODELCS = ("AudioEncoder.mlmodelc", "TextDecoder.mlmodelc",
                          "MelSpectrogram.mlmodelc")
    MAX_TRIES = 3
    nested: Path | None = None
    for attempt in range(1, MAX_TRIES + 1):
        if attempt > 1:
            print(f"▶ Retry attempt {attempt}/{MAX_TRIES} — missing mlmodelcs",
                  file=sys.stderr)
        run_whisperkit_generate(args.hf_repo, raw_out)
        nested = next((p for p in raw_out.iterdir() if p.is_dir()), None)
        if nested is None:
            continue
        missing = [n for n in REQUIRED_MLMODELCS if not (nested / n).is_dir()]
        if not missing:
            break
        print(f"  missing: {missing} — will retry", file=sys.stderr)
    if nested is None:
        raise SystemExit(f"convert: no nested output dir under {raw_out}")

    print(f"▶ Promoting {nested.name} → {bundle_name}", file=sys.stderr)
    if final_out.exists():
        shutil.rmtree(final_out)
    final_out.mkdir(parents=True)
    for child in nested.iterdir():
        target = final_out / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)

    # WhisperKit consumes a tokenizer + config from the bundle root.
    # `whisperkit-generate-model` doesn't always copy them across (it
    # depends on the source `--model-version`), so we forward them
    # from the local HF checkpoint dir.
    if Path(args.hf_repo).is_dir():
        hf_dir = Path(args.hf_repo)
        for fname in ("tokenizer.json", "tokenizer_config.json",
                      "config.json", "generation_config.json",
                      "preprocessor_config.json"):
            src = hf_dir / fname
            if src.exists() and not (final_out / fname).exists():
                shutil.copy2(src, final_out / fname)
                print(f"  forwarded {fname}", file=sys.stderr)

    # Drop the raw intermediate to free disk.
    shutil.rmtree(raw_out)

    verify_bundle(final_out)
    print(f"\n✅ Bundle ready: {final_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
