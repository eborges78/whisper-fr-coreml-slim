# Golden fixtures

The benchmark gates each release on a 50-clip slice of Common Voice 17 FR
test split. Audio binaries are NOT committed (too large, deterministically
re-downloadable from the manifest). Reference transcripts ARE committed
so the gate's correctness is reviewable in PR diffs.

## Layout

```
golden_fr/
├── manifest.json         ← committed; locks the seed-sampled clip set
├── 000_<hash>.wav        ← hydrated by hydrate.py, gitignored
├── 000_<hash>.ref.txt    ← committed, copy of manifest entry
├── 001_<hash>.wav
├── 001_<hash>.ref.txt
└── …
```

The clip_id format is `<index>_<sha256[:8]>` — the index gives stable
shell-order, the hash makes the id unique across re-shuffles.

## Hydration

```bash
# First time: generates manifest + downloads audio
uv run python tests/fixtures/hydrate.py --regenerate

# Subsequent / CI: reads committed manifest, fetches any missing .wav
uv run python tests/fixtures/hydrate.py
```

Reads `manifest.json`, downloads each clip from Common Voice via
HuggingFace datasets, resamples to 16 kHz mono, writes the `.wav` files
into `golden_fr/`. ~150 MB total, ~3 min on a normal connection.

## Manifest schema (v1)

```json
{
  "_format_version": 1,
  "dataset": "mozilla-foundation/common_voice_17_0",
  "language": "fr",
  "split": "test",
  "audio_sample_rate": 16000,
  "count": 50,
  "seed": 42,
  "clips": [
    {
      "clip_id": "000_a1b2c3d4",
      "reference": "Le chat dort sur le canapé.",
      "audio_filename": "000_a1b2c3d4.wav",
      "provenance": {
        "client_id": "…",
        "sentence": "Le chat dort sur le canapé.",
        "up_votes": 2,
        "down_votes": 0,
        "age": "thirties",
        "gender": "male",
        "accent": "France"
      }
    },
    …
  ]
}
```

The `seed` field is load-bearing: re-running `hydrate.py` with the same
seed must reproduce the exact same clip ordering, otherwise the locked
manifest can never be re-fetched on a fresh clone. Don't change the seed
without `--regenerate` and committing the new manifest.

## Why 50 clips and not more

We trade statistical power for review-ability. 50 clips give us ±5 pt
CI on WER, which is fine for a regression gate. Larger sets (500+) are
the right call for publishing a paper's headline WER number but here
we just need "did this rebuild regress vs the prior".

To grow the set: `hydrate.py --regenerate --count 200`, commit the new
manifest, the benchmark glob picks them up automatically.
