"""Unit tests for `pipelines/finetune.py::load_config` — the YAML loader
that decides whether a training run is correctly parameterised before
we spend hours on a GPU.

Pure-logic tests, no GPU / no HF download.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pipelines.finetune import REQUIRED_TOP_KEYS, load_config


def write_yaml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(content)
    return p


def test_load_config_accepts_complete_tiny_fr(tmp_path: Path):
    cfg = load_config(Path("configs/tiny-fr.yaml"))
    assert cfg["base_model"] == "openai/whisper-tiny"
    assert cfg["target_language"] == "fr"
    assert cfg["target_task"] == "transcribe"
    assert cfg["quality_gate"]["target_wer_max"] == 0.20


def test_load_config_accepts_complete_base_fr():
    cfg = load_config(Path("configs/base-fr.yaml"))
    assert cfg["base_model"] == "openai/whisper-base"
    assert cfg["target_language"] == "fr"
    assert cfg["quality_gate"]["target_wer_max"] == 0.10


def test_load_config_rejects_missing_top_level_key(tmp_path: Path):
    # All required keys present except `quality_gate` — this typo class
    # would otherwise produce a "KeyError: 'quality_gate'" deep in the
    # training loop after the GPU is already warm.
    yaml = """
base_model: openai/whisper-tiny
target_language: fr
target_task: transcribe
dataset: {}
training: {}
"""
    path = write_yaml(tmp_path, yaml)
    with pytest.raises(SystemExit) as exc:
        load_config(path)
    assert "quality_gate" in str(exc.value)


def test_load_config_rejects_non_mapping(tmp_path: Path):
    path = write_yaml(tmp_path, "- not\n- a mapping\n")
    with pytest.raises(SystemExit) as exc:
        load_config(path)
    assert "not a YAML mapping" in str(exc.value)


def test_required_keys_pinned():
    """If anyone widens REQUIRED_TOP_KEYS, every existing config needs
    to be checked. Pin the set so the change is intentional."""
    assert REQUIRED_TOP_KEYS == {
        "base_model", "target_language", "target_task",
        "dataset", "training", "quality_gate",
    }
