"""Resumable state and append-only experiment ledger for the self-modify loop.

`State` is the resumable checkpoint (baseline + counters + caps). `decide_keep`
and `should_continue` are the keep/discard and termination rules; they are pure
functions so the loop's correctness does not depend on the proposer doing the
arithmetic. State is saved after every iteration, so an interrupted loop resumes
from the next iteration and never re-runs a completed one.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass


@dataclass
class State:
    target: float | None = None          # absolute macro nDCG@10 to reach; None = run to caps
    baseline_sha: str | None = None
    baseline_metric: float | None = None
    iters: int = 0
    gpu_hours: float = 0.0
    max_iters: int = 20
    budget_gpu_hours: float = 48.0


def load_or_init(path: str, **defaults) -> State:
    if os.path.exists(path):
        with open(path) as f:
            return State(**json.load(f))
    state = State(**defaults)
    save(path, state)
    return state


def save(path: str, state: State) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(asdict(state), f, indent=2)
    os.replace(tmp, path)                # atomic: never leaves a half-written state


def append(ledger_path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(ledger_path) or ".", exist_ok=True)
    with open(ledger_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def decide_keep(new_metric: float | None, baseline_metric: float | None, band: float = 0.0) -> bool:
    """Keep iff the new run beats the baseline by more than the noise band.

    A missing new_metric (timeout/crash) never wins; a missing baseline is always
    replaced, so the first successful run seeds the baseline."""
    if new_metric is None:
        return False
    if baseline_metric is None:
        return True
    return new_metric > baseline_metric + band


def should_continue(state: State) -> tuple[bool, str]:
    if state.iters >= state.max_iters:
        return (False, "max_iters reached")
    if state.gpu_hours >= state.budget_gpu_hours:
        return (False, "gpu-hours budget reached")
    if state.target is not None and state.baseline_metric is not None and state.baseline_metric >= state.target:
        return (False, "target reached")
    return (True, "")


def summary(ledger_path: str) -> dict:
    rows = []
    if os.path.exists(ledger_path):
        with open(ledger_path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    kept = [r for r in rows if r.get("status") == "kept"]
    return {
        "iterations": len(rows),
        "kept": len(kept),
        "discarded": sum(1 for r in rows if r.get("status") == "discarded"),
        "best_sha": kept[-1]["sha"] if kept else None,
        "statuses": [r.get("status") for r in rows],
    }
