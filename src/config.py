"""Typed run configuration: dataclass schema, YAML loader with base-merge, and
validation. The single place that defines every knob for a run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import yaml


_VALID_OBJECTIVES = {"ce", "nce", "joint_z", "margin"}
_AUX_OBJECTIVES = {"nce", "joint_z"}  # objectives that may carry a normalizer head
_VALID_AUX_HEADS = {"none", "constant", "linear", "mlp"}
_VALID_NEG_SCHEMES = {"random", "bm25_hard"}
_VALID_TAU_INIT = {"log_n", "learned"}

# Default base config path relative to the repo root (one dir above src/).
_DEFAULT_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "base.yaml"
)


@dataclass(frozen=True)
class ModelCfg:
    backbone: str
    max_len: int
    aux_head: str  # "none" | "constant" | "linear" | "mlp"


@dataclass(frozen=True)
class DataCfg:
    train_queries: int
    n_negatives: int
    neg_scheme: str  # "random" | "bm25_hard"


@dataclass(frozen=True)
class OptimCfg:
    lr: float
    aux_lr: float
    weight_decay: float
    warmup_frac: float
    max_steps: int
    batch_size: int


@dataclass(frozen=True)
class ObjectiveCfg:
    name: str
    margin: float
    clamp: float
    tau_init: str  # "log_n" | "learned"


@dataclass(frozen=True)
class EvalCfg:
    beir_datasets: tuple[str, ...]
    k_values: tuple[int, ...]
    bm25_cache_dir: str


@dataclass(frozen=True)
class RunCfg:
    seed: int
    model: ModelCfg
    data: DataCfg
    optim: OptimCfg
    objective: ObjectiveCfg
    eval: EvalCfg
    out_dir: str


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` onto ``base``; override scalars win."""
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


# Maps RunCfg field name -> nested dataclass type. Explicit so stringized
# annotations (from __future__ import annotations) do not defeat type resolution.
_NESTED_TYPES = {
    "model": ModelCfg,
    "data": DataCfg,
    "optim": OptimCfg,
    "objective": ObjectiveCfg,
    "eval": EvalCfg,
}


def _build(cls, data: dict):
    """Construct a (possibly nested) dataclass from a plain dict.

    List-valued fields are normalized to tuples so the frozen config is hashable
    and value-comparable for round-trip determinism checks.
    """
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        value = data[f.name]
        nested = _NESTED_TYPES.get(f.name) if cls is RunCfg else None
        if nested is not None and is_dataclass(nested):
            kwargs[f.name] = _build(nested, value)
        elif isinstance(value, list):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str, base_path: str | None = None) -> RunCfg:
    """Load a run config from YAML, merged over a base YAML.

    The child file's values override the base; nested mappings merge key by key.
    Passing the base file itself as ``path`` yields the base config unchanged.
    """
    base_path = base_path if base_path is not None else _DEFAULT_BASE
    with open(base_path, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    if os.path.abspath(path) == os.path.abspath(base_path):
        merged = base
    else:
        with open(path, "r", encoding="utf-8") as f:
            child = yaml.safe_load(f) or {}
        merged = _deep_merge(base, child)
    return _build(RunCfg, merged)


def validate_config(cfg: RunCfg) -> None:
    """Raise ``ValueError`` on any illegal field or cross-field combination."""
    if cfg.objective.name not in _VALID_OBJECTIVES:
        raise ValueError(f"unknown objective: {cfg.objective.name!r}")
    if cfg.model.aux_head not in _VALID_AUX_HEADS:
        raise ValueError(f"unknown aux_head: {cfg.model.aux_head!r}")
    if cfg.data.neg_scheme not in _VALID_NEG_SCHEMES:
        raise ValueError(f"unknown neg_scheme: {cfg.data.neg_scheme!r}")
    if cfg.objective.tau_init not in _VALID_TAU_INIT:
        raise ValueError(f"unknown tau_init: {cfg.objective.tau_init!r}")

    # Cross-field: only NCE / joint-Z use a normalizer head.
    if cfg.model.aux_head != "none" and cfg.objective.name not in _AUX_OBJECTIVES:
        raise ValueError(
            f"objective {cfg.objective.name!r} must use aux_head 'none', "
            f"got {cfg.model.aux_head!r}"
        )

    if cfg.optim.lr <= 0:
        raise ValueError(f"lr must be > 0, got {cfg.optim.lr}")
    if cfg.optim.aux_lr <= 0:
        raise ValueError(f"aux_lr must be > 0, got {cfg.optim.aux_lr}")
    if cfg.optim.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {cfg.optim.max_steps}")
    if cfg.optim.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.optim.batch_size}")
    if not 0.0 <= cfg.optim.warmup_frac <= 1.0:
        raise ValueError(f"warmup_frac must be in [0,1], got {cfg.optim.warmup_frac}")

    if cfg.data.n_negatives < 1:
        raise ValueError(f"n_negatives must be >= 1, got {cfg.data.n_negatives}")
    if cfg.data.train_queries < 1:
        raise ValueError(f"train_queries must be >= 1, got {cfg.data.train_queries}")

    if cfg.model.max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {cfg.model.max_len}")

    if not cfg.eval.k_values:
        raise ValueError("k_values must be non-empty")
    for k in cfg.eval.k_values:
        if k < 1:
            raise ValueError(f"k_values entries must be >= 1, got {k}")
