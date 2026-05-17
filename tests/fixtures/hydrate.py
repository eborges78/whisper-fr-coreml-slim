"""Build / refresh the golden fixture set.

On first run the script samples `--count` clips from the FLEURS FR test
split (deterministic, seeded), writes them as 16 kHz mono WAVs under
`golden_fr/`, and emits `manifest.json` with the (clip_id, reference,
provenance) tuple. Commit the manifest so future runs reproduce the
same golden set exactly. On subsequent runs (with the manifest already
committed) the script reads the manifest and re-downloads any missing
.wav files — so a fresh clone or CI runner can hydrate by simply
running this script.

Why FLEURS instead of Common Voice
----------------------------------
Mozilla pulled the official Common Voice datasets off HuggingFace in
October 2025 — they live on Mozilla Data Collective only now. The
community mirrors (e.g. `fsicoli/common_voice_17_0`) still rely on
loading scripts, which the HF `datasets` library disabled in 3.x. The
historical workaround `trust_remote_code=True` was also removed.

FLEURS (Few-shot Learning Evaluation of Universal Representations of
Speech, Google 2022) is parquet-native, loads without any custom
script, and is precisely the kind of professionally-recorded eval
data we want for a WER regression gate. The FR test split has 676
clips, all read prompts, all with clean reference transcripts —
perfect substrate for a deterministic 50-clip golden set.

Design choices:
  - Deterministic seeded sampling so the manifest is reproducible.
  - 50 clips by default — enough for ±5 pt CI on WER (rule of thumb
    sqrt(N) on a binary outcome), small enough to fit in ~150 MB.
  - Audio resampled to 16 kHz at write time so the benchmark script
    can `librosa.load(sr=16000)` and trust the rate without re-checks.
  - Reference transcripts come from FLEURS' `transcription` column
    (light normalization, no punctuation noise). Whisper-style WER
    normalization still runs at benchmark time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# Disable HuggingFace's Xet Storage backend BEFORE any HF lib is imported.
# Same rationale as in `pipelines/finetune.py` — Xet hangs on some
# network setups (observed 2026-05-16) and the classic CDN fallback is
# reliable. See finetune.py docstring for the full context.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


SEED = 42
# FLEURS is parquet-native — no `trust_remote_code` required, works on
# `datasets >= 3.x`. The dataset uses a `<lang>_<region>` config naming
# (e.g. `fr_fr`, `es_419`, `pt_br`); each lang repo passes its own
# DEFAULT_LANG_CONFIG override.
DEFAULT_DATASET = "google/fleurs"
DEFAULT_LANG_CONFIG = "fr_fr"
DEFAULT_SPLIT = "test"


def manifest_path(fixtures_dir: Path) -> Path:
    return fixtures_dir / "manifest.json"


def write_audio(clip_array, sr: int, out_path: Path) -> None:
    """Write a NumPy audio array as 16-bit PCM WAV."""
    import soundfile as sf
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, clip_array, sr, subtype="PCM_16")


def decode_audio_bytes(bytes_or_path: Any, target_sr: int) -> tuple:
    """Decode raw audio bytes/path to (numpy_array, sampling_rate) at
    `target_sr`. Used when `Audio(decode=False)` is passed to bypass the
    `torchcodec` dependency — torchcodec only supports ffmpeg ≤ 7 and
    breaks on modern Homebrew installs (ffmpeg 8 in 2026). librosa
    delegates to soundfile/audioread which work on any ffmpeg."""
    import io

    import librosa

    if isinstance(bytes_or_path, dict):
        # Audio(decode=False) returns {'bytes': b'...', 'path': '...'}
        bytes_or_path = bytes_or_path.get("bytes") or bytes_or_path.get("path")
    if isinstance(bytes_or_path, bytes):
        bytes_or_path = io.BytesIO(bytes_or_path)
    array, sr = librosa.load(bytes_or_path, sr=target_sr, mono=True)
    return array, sr


def stable_clip_id(provenance: dict[str, Any], index: int) -> str:
    """Generate a 5-digit clip_id that's stable across hydrate runs.

    FLEURS' upstream `id` field is an integer that's also stable across
    revisions, but we still hash `(speaker_id, transcription)` for two
    reasons:
      - The `id` is just a row counter, easily collides with a different
        dataset version.
      - Hashing carries semantic content into the filename, so an
        accidental dataset swap (CV → FLEURS) jumps out in `git diff`.
    """
    key = f"{provenance.get('speaker_id', '')}|{provenance.get('transcription', '')}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    # Prefix with the sample index so the on-disk order matches the
    # manifest order (helps when eyeballing diffs in a shell).
    return f"{index:03d}_{digest}"


def _read_transcription(row: dict[str, Any]) -> str:
    """FLEURS exposes `transcription` (normalized) and `raw_transcription`
    (verbatim, with punctuation). We use `transcription` because Whisper's
    own normalizer expects lowercased, depunctuated text — feeding the
    raw form would over-count punctuation diffs as errors."""
    return row.get("transcription") or row.get("raw_transcription") or row.get("sentence", "")


def generate_manifest(
    dataset: str,
    lang_config: str,
    split: str,
    count: int,
    fixtures_dir: Path,
    audio_sr: int = 16000,
) -> dict[str, Any]:
    """Sample `count` deterministic clips from the dataset, write the
    audio + manifest, return the manifest dict for further processing.

    Streaming mode: FLEURS' non-streaming download is fragile (silently
    stalls when a shard returns an unexpected redirect, observed
    2026-05-16). Streaming pulls clips one at a time so a 50-clip
    sample only fetches ~50 audio blobs instead of the whole multi-GB
    test split. Trade-off: we lose `shuffle(seed=…).select(range(N))`
    so determinism comes from `seed=SEED + count` indexing on the
    stream's natural order — `take(N)` after `shuffle(buffer_size=…)`
    is reproducible as long as buffer_size + seed are pinned.
    """
    import itertools

    from datasets import Audio, load_dataset

    print(f"▶ Streaming {dataset}:{lang_config}:{split}", file=sys.stderr)
    stream = load_dataset(dataset, lang_config, split=split, streaming=True)
    # `decode=False` returns raw bytes/path so we can resample via
    # librosa (works on any ffmpeg) instead of paying the torchcodec
    # → libavutil version-pin tax (torchcodec only supports ffmpeg ≤ 7).
    stream = stream.cast_column("audio", Audio(decode=False))
    # `shuffle` on an iterable dataset uses a sliding `buffer_size`
    # window; 1 000 is enough to randomize the order without forcing
    # the whole split into memory. seed=SEED for reproducibility.
    sampled = stream.shuffle(seed=SEED, buffer_size=1000)
    sampled = itertools.islice(sampled, count)

    fixtures_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, row in enumerate(sampled):
        transcription = _read_transcription(row)
        provenance = {
            "speaker_id": row.get("speaker_id", ""),
            "transcription": transcription,
            "raw_transcription": row.get("raw_transcription", ""),
            "gender": row.get("gender", ""),
            "num_samples": row.get("num_samples", 0),
            "language": row.get("language", ""),
            "id": row.get("id", -1),
        }
        clip_id = stable_clip_id(provenance, i)
        wav_path = fixtures_dir / f"{clip_id}.wav"
        ref_path = fixtures_dir / f"{clip_id}.ref.txt"

        array, sr = decode_audio_bytes(row["audio"], target_sr=audio_sr)
        write_audio(array, sr, wav_path)
        ref_path.write_text(transcription + "\n", encoding="utf-8")

        entries.append({
            "clip_id": clip_id,
            "reference": transcription,
            "audio_filename": wav_path.name,
            "provenance": provenance,
        })
        if (i + 1) % 10 == 0:
            print(f"  hydrated {i + 1}/{count}", file=sys.stderr)

    manifest = {
        "_format_version": 1,
        "dataset": dataset,
        "language_config": lang_config,
        "split": split,
        "audio_sample_rate": audio_sr,
        "count": count,
        "seed": SEED,
        "clips": entries,
    }
    out = manifest_path(fixtures_dir)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"✓ Manifest → {out} ({count} clips)", file=sys.stderr)
    return manifest


def hydrate_from_manifest(fixtures_dir: Path) -> int:
    """Read an existing manifest and download any missing .wav files.
    Returns the number of clips hydrated (0 if everything was already
    on disk)."""
    from datasets import Audio, load_dataset

    manifest = json.loads(manifest_path(fixtures_dir).read_text())
    missing = [c for c in manifest["clips"]
               if not (fixtures_dir / c["audio_filename"]).exists()]
    if not missing:
        print(f"✓ All {len(manifest['clips'])} clips already on disk", file=sys.stderr)
        return 0

    lang_config = manifest.get("language_config") or manifest.get("language", "")
    print(f"▶ {len(missing)} clips missing, re-fetching from "
          f"{manifest['dataset']}:{lang_config}:{manifest['split']}",
          file=sys.stderr)

    ds = load_dataset(
        manifest["dataset"], lang_config,
        split=manifest["split"],
    )
    ds = ds.cast_column("audio", Audio(sampling_rate=manifest["audio_sample_rate"]))
    # Re-shuffle with the SAME seed to recover the original order.
    ds = ds.shuffle(seed=manifest["seed"]).select(range(manifest["count"]))

    # Map missing clip_id back to its dataset index via the manifest order.
    wanted_ids = {c["clip_id"] for c in missing}
    by_id = {c["clip_id"]: c for c in manifest["clips"]}
    written = 0
    for i, row in enumerate(ds):
        clip_id = manifest["clips"][i]["clip_id"]
        if clip_id not in wanted_ids:
            continue
        entry = by_id[clip_id]
        wav_path = fixtures_dir / entry["audio_filename"]
        audio = row["audio"]
        write_audio(audio["array"], audio["sampling_rate"], wav_path)
        ref_path = fixtures_dir / f"{clip_id}.ref.txt"
        if not ref_path.exists():
            ref_path.write_text(entry["reference"] + "\n", encoding="utf-8")
        written += 1
        if written % 10 == 0:
            print(f"  hydrated {written}/{len(missing)}", file=sys.stderr)
    print(f"✓ Hydrated {written}/{len(missing)} clips", file=sys.stderr)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixtures-dir", type=Path, default=Path("tests/fixtures/golden_fr"))
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--language-config", type=str, default=DEFAULT_LANG_CONFIG,
                        help="FLEURS config string (e.g. fr_fr, es_419, pt_br)")
    parser.add_argument("--split", type=str, default=DEFAULT_SPLIT)
    parser.add_argument("--count", type=int, default=50,
                        help="Number of clips in the golden set (default: 50)")
    parser.add_argument("--regenerate", action="store_true",
                        help="Re-sample the golden set from scratch (overwrites manifest!).")
    args = parser.parse_args(argv)

    if args.regenerate or not manifest_path(args.fixtures_dir).exists():
        generate_manifest(
            dataset=args.dataset,
            lang_config=args.language_config,
            split=args.split,
            count=args.count,
            fixtures_dir=args.fixtures_dir,
        )
    else:
        hydrate_from_manifest(args.fixtures_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
