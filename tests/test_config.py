"""Tests for the config schema, YAML loader, and validation."""

import os

import pytest

from src.config import RunCfg, load_config, validate_config


BASE_YAML = """\
seed: 1
out_dir: results/base
model:
  backbone: tiny
  max_len: 256
  aux_head: none
data:
  train_queries: 1000
  n_negatives: 8
  neg_scheme: bm25_hard
optim:
  lr: 1.0e-5
  aux_lr: 2.0e-5
  weight_decay: 0.01
  warmup_frac: 0.1
  max_steps: 100
  batch_size: 16
objective:
  name: ce
  margin: 1.0
  clamp: 20.0
  tau_init: log_n
eval:
  beir_datasets: [scifact, nfcorpus]
  k_values: [10, 100]
  bm25_cache_dir: cache/bm25
"""


def _write(tmp_path, name, text):
    path = os.path.join(str(tmp_path), name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


@pytest.fixture
def base_path(tmp_path):
    return _write(tmp_path, "base.yaml", BASE_YAML)


@pytest.mark.cpu
def test_load_merges_base(tmp_path, base_path):
    child = """\
seed: 7
objective:
  name: margin
"""
    child_path = _write(tmp_path, "child.yaml", child)
    cfg = load_config(child_path, base_path=base_path)
    # child override wins
    assert cfg.seed == 7
    assert cfg.objective.name == "margin"
    # inherited from base where not overridden
    assert cfg.optim.lr == pytest.approx(1.0e-5)
    assert cfg.model.max_len == 256
    # nested partial override keeps sibling base values
    assert cfg.objective.margin == pytest.approx(1.0)


@pytest.mark.cpu
def test_load_without_child_overrides(tmp_path, base_path):
    cfg = load_config(base_path, base_path=base_path)
    assert isinstance(cfg, RunCfg)
    assert cfg.objective.name == "ce"


@pytest.mark.cpu
def test_validate_accepts_valid(tmp_path, base_path):
    cfg = load_config(base_path, base_path=base_path)
    validate_config(cfg)  # must not raise


@pytest.mark.cpu
def test_validate_rejects_unknown_objective(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "objective:\n  name: bogus\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_validate_rejects_aux_head_for_ce(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "objective:\n  name: ce\nmodel:\n  aux_head: linear\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_validate_rejects_aux_head_for_margin(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "objective:\n  name: margin\nmodel:\n  aux_head: mlp\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_validate_allows_aux_head_for_nce_joint_z(tmp_path, base_path):
    for name in ("nce", "joint_z"):
        child_path = _write(
            tmp_path, f"{name}.yaml", f"objective:\n  name: {name}\nmodel:\n  aux_head: linear\n"
        )
        cfg = load_config(child_path, base_path=base_path)
        validate_config(cfg)  # must not raise


@pytest.mark.cpu
def test_validate_rejects_nonpositive_lr(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "optim:\n  lr: 0.0\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_validate_rejects_zero_negatives(tmp_path, base_path):
    """n_negatives must be >= 1 (off-by-one guard)."""
    child_path = _write(tmp_path, "c.yaml", "data:\n  n_negatives: 0\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_validate_allows_one_negative(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "data:\n  n_negatives: 1\n")
    cfg = load_config(child_path, base_path=base_path)
    validate_config(cfg)  # n_negatives == 1 is the legal boundary


@pytest.mark.cpu
def test_validate_rejects_nonpositive_k(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "eval:\n  k_values: [10, 0]\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_validate_rejects_bad_neg_scheme(tmp_path, base_path):
    child_path = _write(tmp_path, "c.yaml", "data:\n  neg_scheme: telepathy\n")
    cfg = load_config(child_path, base_path=base_path)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.cpu
def test_roundtrip_determinism(tmp_path, base_path):
    a = load_config(base_path, base_path=base_path)
    b = load_config(base_path, base_path=base_path)
    assert a == b
