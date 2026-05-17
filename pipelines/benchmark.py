"""Benchmark a Whisper checkpoint against the golden fixture set.

Two evaluation modes:

  --bundle  <dir>     Evaluate a converted CoreML slim bundle. Uses
                      `whisperkit-cli transcribe` (Swift), so requires
                      macOS + Xcode. This is the path that gates a
                      production release.

  --hf-repo <id>      Evaluate the upstream PyTorch checkpoint via
                      HuggingFace transformers. Runs anywhere
                      (including Linux CI). Used to gate the
                      fine-tune step before conversion.

Both modes produce the same JSON report shape so downstream tooling
(release notes, regression plots) is mode-agnostic.

Quality gate: exits non-zero if overall WER exceeds `--max-wer`. The
GitHub Actions workflow keys on this to block PRs that regress the
eval-set WER.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Same Xet-storage workaround as in finetune.py / hydrate.py.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


# ---------------------------------------------------------------------------
# Fixture loading
# ---------------------------------------------------------------------------

def load_fixtures(fixtures_dir: Path) -> list[dict[str, Any]]:
    """Read the manifest + verify each clip is hydrated. Returns a list
    of `{clip_id, audio_path, reference}` dicts in the manifest order
    so reruns produce stable diffs."""
    manifest_path = fixtures_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"benchmark: {manifest_path} not found. "
            f"Run `bash {fixtures_dir.parent}/hydrate.sh` first."
        )
    manifest = json.loads(manifest_path.read_text())
    clips = []
    missing: list[str] = []
    for entry in manifest["clips"]:
        clip_id = entry["clip_id"]
        audio_path = fixtures_dir / f"{clip_id}.wav"
        if not audio_path.exists():
            missing.append(clip_id)
            continue
        clips.append({
            "clip_id": clip_id,
            "audio_path": audio_path,
            "reference": entry["reference"],
        })
    if missing:
        raise SystemExit(
            f"benchmark: {len(missing)} clips missing audio (run hydrate.sh): "
            f"{missing[:5]}{'…' if len(missing) > 5 else ''}"
        )
    return clips


# ---------------------------------------------------------------------------
# Inference backends
# ---------------------------------------------------------------------------

def transcribe_bundle(bundle_dir: Path, audio_path: Path) -> str:
    """Run `whisperkit-cli transcribe --bundle <dir> --audio <wav>`,
    parse stdout for the transcript. The CLI prints a JSON object on
    its last line; older versions print plain text — we handle both."""
    cmd = [
        "whisperkit-cli", "transcribe",
        "--model-prefix", "openai_whisper",   # default — overridden by --bundle
        "--audio-path", str(audio_path),
        "--model-path", str(bundle_dir),
        "--report-path", "/dev/stdout",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise SystemExit(
            "whisperkit-cli not found in PATH. Install Argmax WhisperKit and "
            "ensure `whisperkit-cli` is reachable (e.g. `pip install whisperkittools` "
            "or use `swift run` from a WhisperKit checkout)."
        ) from exc
    # Try JSON first (newer CLI), fall back to plain text.
    stdout = result.stdout.strip()
    try:
        payload = json.loads(stdout.splitlines()[-1])
        return payload.get("text", "").strip()
    except (json.JSONDecodeError, IndexError):
        return stdout


def transcribe_hf(repo: str, clips: list[dict[str, Any]], language: str) -> list[str]:
    """Batched inference via HuggingFace transformers. Returns one
    transcript per clip in input order. Imports are local so the CLI
    can `--bundle` mode without the heavy torch stack installed."""
    import librosa
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition",
        model=repo,
        chunk_length_s=30,
        generate_kwargs={"language": language, "task": "transcribe"},
    )
    out = []
    for c in clips:
        audio, _ = librosa.load(str(c["audio_path"]), sr=16000)
        result = asr(audio)
        out.append(result["text"].strip())
    return out


# ---------------------------------------------------------------------------
# WER + report
# ---------------------------------------------------------------------------

def normalize_for_wer(text: str) -> str:
    """Apply the same Whisper-style normalization used by jiwer's
    Whisper preset: lowercase, strip punctuation, collapse whitespace.
    Without this, WER is dominated by capitalization + comma diffs
    that don't reflect actual recognition errors."""
    import re
    text = text.lower()
    text = re.sub(r"[^\w\s'-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compute_wer(pairs: list[tuple[str, str]]) -> float:
    """Compute overall WER across all (reference, hypothesis) pairs.
    Uses jiwer with Whisper-style normalization."""
    import jiwer
    refs = [normalize_for_wer(ref) for ref, _ in pairs]
    hyps = [normalize_for_wer(hyp) for _, hyp in pairs]
    return jiwer.wer(refs, hyps)


def build_report(
    *,
    target: str,
    target_kind: str,
    clips: list[dict[str, Any]],
    hypotheses: list[str],
    wer_overall: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Assemble the JSON report. Per-clip breakdown is included so
    a CI failure can be diagnosed without re-running the benchmark."""
    per_clip = []
    for clip, hyp in zip(clips, hypotheses, strict=True):
        clip_wer = compute_wer([(clip["reference"], hyp)])
        per_clip.append({
            "clip_id": clip["clip_id"],
            "reference": clip["reference"],
            "hypothesis": hyp,
            "wer": clip_wer,
        })
    return {
        "target": target,
        "target_kind": target_kind,
        "clip_count": len(clips),
        "wer_overall": wer_overall,
        "elapsed_seconds": elapsed_seconds,
        "per_clip": per_clip,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path,
                        help="Local CoreML slim bundle dir (post-conversion)")
    parser.add_argument("--hf-repo", type=str,
                        help="HuggingFace PyTorch checkpoint (pre-conversion)")
    parser.add_argument("--language", type=str, default="fr",
                        help="Forced transcription language (default: fr)")
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures/golden_fr"),
                        help="Golden fixture dir (default: tests/fixtures/golden_fr)")
    parser.add_argument("--report", type=Path, default=Path("dist/benchmark.json"),
                        help="Output JSON report (default: dist/benchmark.json)")
    parser.add_argument("--max-wer", type=float, default=0.20,
                        help="Hard-fail if overall WER exceeds this. Default 0.20 "
                             "(tiny-fr target). Use 0.10 for base-fr.")
    args = parser.parse_args(argv)

    if not (args.bundle or args.hf_repo):
        parser.error("either --bundle or --hf-repo is required")
    if args.bundle and args.hf_repo:
        parser.error("--bundle and --hf-repo are mutually exclusive")

    clips = load_fixtures(args.fixtures)
    print(f"▶ Loaded {len(clips)} fixtures from {args.fixtures}", file=sys.stderr)

    started = time.monotonic()
    if args.bundle:
        target = str(args.bundle)
        target_kind = "bundle"
        print(f"▶ Transcribing via whisperkit-cli on {args.bundle}", file=sys.stderr)
        hypotheses = [transcribe_bundle(args.bundle, c["audio_path"]) for c in clips]
    else:
        target = args.hf_repo
        target_kind = "hf-repo"
        print(f"▶ Transcribing via transformers on {args.hf_repo}", file=sys.stderr)
        hypotheses = transcribe_hf(args.hf_repo, clips, language=args.language)
    elapsed = time.monotonic() - started

    pairs = [(c["reference"], h) for c, h in zip(clips, hypotheses, strict=True)]
    wer_overall = compute_wer(pairs)
    print(f"▶ Overall WER: {wer_overall:.4f} ({elapsed:.1f}s)", file=sys.stderr)

    report = build_report(
        target=target, target_kind=target_kind,
        clips=clips, hypotheses=hypotheses,
        wer_overall=wer_overall, elapsed_seconds=elapsed,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"▶ Report → {args.report}", file=sys.stderr)

    if wer_overall > args.max_wer:
        print(f"✗ WER {wer_overall:.4f} exceeds gate {args.max_wer}", file=sys.stderr)
        return 1
    print(f"✓ WER {wer_overall:.4f} ≤ gate {args.max_wer}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
