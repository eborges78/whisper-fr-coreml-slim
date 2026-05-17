"""Unit tests for `pipelines/convert.py` — bundle name derivation +
post-conversion verification.

Pure-logic tests with hand-rolled bundle dirs as fixtures, no
whisperkit-generate-model invocation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipelines.convert import verify_bundle


def make_fake_bundle(
    tmp_path: Path,
    *,
    mlpackage_count: int = 2,
    config_model_type: str = "whisper",
    write_tokenizer_modern: bool = True,
    write_tokenizer_legacy: bool = False,
) -> Path:
    """Build a minimal fake CoreML slim bundle on disk. Used to exercise
    `verify_bundle`'s structural checks without actually running the
    whisperkit converter (which requires Xcode + a real HF checkpoint)."""
    bundle = tmp_path / "fake_bundle"
    bundle.mkdir()

    for i in range(mlpackage_count):
        pkg = bundle / f"part_{i}.mlpackage"
        pkg.mkdir()
        # Stub mlmodel — verify_bundle doesn't inspect the contents,
        # only the directory's presence. Real bundles contain
        # Data/com.apple.CoreML/model.mlmodel + Manifest.json.
        (pkg / "model.mlmodel").write_bytes(b"\x00" * 16)

    (bundle / "config.json").write_text(json.dumps({"model_type": config_model_type}))

    if write_tokenizer_modern:
        (bundle / "tokenizer.json").write_text("{}")
    if write_tokenizer_legacy:
        (bundle / "vocab.json").write_text("{}")
        (bundle / "merges.txt").write_text("")
    return bundle


def test_verify_bundle_accepts_modern_tokenizer(tmp_path: Path):
    bundle = make_fake_bundle(tmp_path)
    verify_bundle(bundle)  # should not raise


def test_verify_bundle_accepts_legacy_tokenizer(tmp_path: Path):
    bundle = make_fake_bundle(
        tmp_path,
        write_tokenizer_modern=False,
        write_tokenizer_legacy=True,
    )
    verify_bundle(bundle)  # should not raise


def test_verify_bundle_rejects_missing_mlpackage(tmp_path: Path):
    bundle = make_fake_bundle(tmp_path, mlpackage_count=1)
    with pytest.raises(SystemExit) as exc:
        verify_bundle(bundle)
    assert "expected ≥2 *.mlpackage" in str(exc.value)


def test_verify_bundle_rejects_zero_mlpackages(tmp_path: Path):
    bundle = make_fake_bundle(tmp_path, mlpackage_count=0)
    with pytest.raises(SystemExit) as exc:
        verify_bundle(bundle)
    assert "expected ≥2 *.mlpackage" in str(exc.value)


def test_verify_bundle_rejects_missing_config(tmp_path: Path):
    bundle = make_fake_bundle(tmp_path)
    (bundle / "config.json").unlink()
    with pytest.raises(SystemExit) as exc:
        verify_bundle(bundle)
    assert "missing config.json" in str(exc.value)


def test_verify_bundle_rejects_wrong_model_type(tmp_path: Path):
    bundle = make_fake_bundle(tmp_path, config_model_type="bert")
    with pytest.raises(SystemExit) as exc:
        verify_bundle(bundle)
    assert "model_type" in str(exc.value)
    assert "'bert'" in str(exc.value)


def test_verify_bundle_rejects_missing_tokenizer(tmp_path: Path):
    bundle = make_fake_bundle(tmp_path, write_tokenizer_modern=False)
    with pytest.raises(SystemExit) as exc:
        verify_bundle(bundle)
    assert "missing tokenizer" in str(exc.value)
