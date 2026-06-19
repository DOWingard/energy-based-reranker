"""Deterministic safety rail for the self-modify loop.

The proposer (a Claude session) may only change files in the edit whitelist and
may only set hyperparameters within declared ranges. Everything else — the
metric, the evaluator, the tests, the data pipeline — is frozen, so an autonomous
iteration cannot "win" by moving the ruler or pick a degenerate value. Pure
functions with no model dependency, so the rail is fully unit-tested.
"""

from __future__ import annotations

import subprocess


def path_allowed(path: str) -> bool:
    """True only for the surfaces the loop may edit: any config YAML, the
    objectives, and the training loop."""
    path = path.strip()
    if path.startswith("configs/") and path.endswith(".yaml"):
        return True
    return path in ("src/objectives.py", "src/train.py")


# Declared hyperparameter ranges. A tuple is an inclusive interval; a set is
# membership. Names absent here are unconstrained knobs.
HP_RANGES: dict[str, object] = {
    "lr": (5e-6, 5e-5),
    "aux_lr": (5e-6, 5e-4),
    "n_negatives": {4, 8, 16, 31},
    "margin": {0.5, 1.0, 2.0},
    "clamp": (10.0, 40.0),
    "batch_size": {8, 16, 32},
    "neg_scheme": {"random", "bm25_hard"},
    "aux_head": {"none", "constant", "linear", "mlp"},
    "tau_init": {"log_n", "learned"},
    "objective": {"ce", "nce", "joint_z", "margin"},
}


def hp_in_range(name: str, value) -> bool:
    spec = HP_RANGES.get(name)
    if spec is None:
        return True
    if isinstance(spec, tuple):
        lo, hi = spec
        return isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi
    return value in spec


def check_paths(paths) -> tuple[bool, list[str]]:
    bad = [p for p in paths if not path_allowed(p)]
    return (not bad, [f"edit outside whitelist: {p}" for p in bad])


def check_hparams(values: dict) -> tuple[bool, list[str]]:
    reasons = [f"{k}={v!r} outside allowed range" for k, v in values.items() if not hp_in_range(k, v)]
    return (not reasons, reasons)


def check(paths, values: dict | None = None) -> tuple[bool, list[str]]:
    """Combined gate: every changed path whitelisted AND every named HP in range."""
    ok_p, r_p = check_paths(paths)
    ok_h, r_h = check_hparams(values or {})
    return (ok_p and ok_h, r_p + r_h)


def changed_paths(repo_dir: str = ".") -> list[str]:
    """Paths changed versus HEAD (staged or unstaged), via git."""
    out = subprocess.run(
        ["git", "-C", repo_dir, "diff", "--name-only", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return [p for p in out.stdout.splitlines() if p.strip()]
