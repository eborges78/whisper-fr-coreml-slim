"""Unit tests for `pipelines/benchmark.py` pure-logic functions:
text normalization, WER computation, fixture loading.

The inference backends (`transcribe_bundle`, `transcribe_hf`) are not
unit-tested here — they need a real Whisper / whisperkit-cli runtime
and are exercised by the smoke run before each release.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.benchmark import (
    build_report,
    compute_wer,
    load_fixtures,
    normalize_for_wer,
)


# ---------------------------------------------------------------------------
# normalize_for_wer — Whisper-style normalization
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_lowercases(self):
        assert normalize_for_wer("Hello World") == "hello world"

    def test_strips_punctuation(self):
        assert normalize_for_wer("Hello, world!") == "hello world"

    def test_collapses_whitespace(self):
        assert normalize_for_wer("Hello    world\n\n  foo") == "hello world foo"

    def test_preserves_apostrophes(self):
        # "l'école" — French elision must not be split, otherwise WER
        # over-counts a fully-correct transcript.
        assert normalize_for_wer("L'école est belle") == "l'école est belle"

    def test_preserves_hyphenated_words(self):
        assert normalize_for_wer("peut-être") == "peut-être"

    def test_handles_accented_chars(self):
        assert normalize_for_wer("Café — déjà vu") == "café déjà vu"

    def test_empty_string(self):
        assert normalize_for_wer("") == ""

    def test_only_punctuation(self):
        assert normalize_for_wer("!?,.") == ""


# ---------------------------------------------------------------------------
# compute_wer — overall WER on a (ref, hyp) list
# ---------------------------------------------------------------------------

class TestComputeWer:
    def test_perfect_match_is_zero(self):
        pairs = [("hello world", "hello world")]
        assert compute_wer(pairs) == 0.0

    def test_complete_mismatch_is_one_or_more(self):
        # Same-length sentences with every word different → 1.0.
        pairs = [("the cat sat", "a dog ran")]
        assert compute_wer(pairs) == 1.0

    def test_capitalization_does_not_count(self):
        # Whisper normalization handles this — ref and hyp differ only
        # in case, WER must be 0.
        pairs = [("Hello world", "hello WORLD")]
        assert compute_wer(pairs) == 0.0

    def test_punctuation_does_not_count(self):
        pairs = [("Hello, world!", "hello world")]
        assert compute_wer(pairs) == 0.0

    def test_multiple_pairs_averaged(self):
        # 2/4 words correct overall — pair 1 perfect, pair 2 all wrong.
        # Overall WER = errors / total_words = 2/4 = 0.5.
        pairs = [("hello world", "hello world"), ("foo bar", "baz qux")]
        assert compute_wer(pairs) == 0.5


# ---------------------------------------------------------------------------
# load_fixtures — manifest reading
# ---------------------------------------------------------------------------

def write_fixtures(tmp_path: Path, *, missing_audio: bool = False) -> Path:
    """Create a fake fixtures dir with a 2-entry manifest. By default
    the .wav files exist (empty content is fine — `load_fixtures`
    doesn't read them, just checks existence)."""
    fixtures = tmp_path / "golden_fr"
    fixtures.mkdir()
    manifest = {
        "_format_version": 1,
        "clips": [
            {"clip_id": "001_abc", "reference": "Le chat dort.",
             "audio_filename": "001_abc.wav"},
            {"clip_id": "002_def", "reference": "Bonjour le monde.",
             "audio_filename": "002_def.wav"},
        ],
    }
    (fixtures / "manifest.json").write_text(json.dumps(manifest))
    if not missing_audio:
        (fixtures / "001_abc.wav").write_bytes(b"")
        (fixtures / "002_def.wav").write_bytes(b"")
    return fixtures


class TestLoadFixtures:
    def test_returns_clips_in_manifest_order(self, tmp_path: Path):
        fixtures = write_fixtures(tmp_path)
        clips = load_fixtures(fixtures)
        assert [c["clip_id"] for c in clips] == ["001_abc", "002_def"]
        assert clips[0]["reference"] == "Le chat dort."
        assert clips[0]["audio_path"] == fixtures / "001_abc.wav"

    def test_missing_manifest_aborts(self, tmp_path: Path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(SystemExit) as exc:
            load_fixtures(empty_dir)
        assert "not found" in str(exc.value)
        assert "hydrate.sh" in str(exc.value) or "hydrate" in str(exc.value)

    def test_missing_audio_aborts(self, tmp_path: Path):
        fixtures = write_fixtures(tmp_path, missing_audio=True)
        with pytest.raises(SystemExit) as exc:
            load_fixtures(fixtures)
        assert "missing audio" in str(exc.value)


# ---------------------------------------------------------------------------
# build_report — JSON report assembly
# ---------------------------------------------------------------------------

class TestBuildReport:
    def test_report_shape(self):
        clips = [
            {"clip_id": "001_a", "reference": "hello world", "audio_path": Path("x")},
            {"clip_id": "002_b", "reference": "foo bar", "audio_path": Path("y")},
        ]
        hypotheses = ["hello world", "baz qux"]
        report = build_report(
            target="eborges78/whisper-tiny-french",
            target_kind="hf-repo",
            clips=clips, hypotheses=hypotheses,
            wer_overall=0.5, elapsed_seconds=12.5,
        )
        assert report["target"] == "eborges78/whisper-tiny-french"
        assert report["target_kind"] == "hf-repo"
        assert report["clip_count"] == 2
        assert report["wer_overall"] == 0.5
        assert report["elapsed_seconds"] == 12.5
        assert len(report["per_clip"]) == 2
        assert report["per_clip"][0]["wer"] == 0.0  # perfect match
        assert report["per_clip"][1]["wer"] == 1.0  # all wrong

    def test_report_is_json_serializable(self):
        clips = [{"clip_id": "x", "reference": "y", "audio_path": Path("z")}]
        report = build_report(
            target="x", target_kind="bundle",
            clips=clips, hypotheses=["y"],
            wer_overall=0.0, elapsed_seconds=1.0,
        )
        # Should serialise without raising — no Path objects leak through.
        json.dumps(report)
