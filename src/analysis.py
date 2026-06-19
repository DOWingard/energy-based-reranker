"""Build the E1-E6 tables and figures from the committed CSVs.

Pure pandas/matplotlib over CSV provenance; no model dependency, fully
deterministic and CPU-testable.
"""

from __future__ import annotations

import glob
import os

import matplotlib

matplotlib.use("Agg")  # headless backend; safe for tests and CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def e1_table(results_glob: str) -> pd.DataFrame:
    """Objective x dataset nDCG@10 (mean over seeds), macro mean, CE-reference delta.

    Rows are objectives; columns are datasets plus a ``macro`` mean and a
    ``ce_delta`` column giving each objective's macro minus the CE macro.
    """
    paths = sorted(glob.glob(results_glob)) if any(c in results_glob for c in "*?[") else [results_glob]
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)

    # mean over seeds, per (objective, dataset)
    per_cell = df.groupby(["objective", "dataset"])["ndcg_cut_10"].mean().unstack("dataset")
    per_cell["macro"] = per_cell.mean(axis=1)

    ce_macro = per_cell.loc["ce", "macro"] if "ce" in per_cell.index else float("nan")
    per_cell["ce_delta"] = per_cell["macro"] - ce_macro
    return per_cell


def _load_train_logs(train_logs_glob: str) -> pd.DataFrame:
    paths = sorted(glob.glob(train_logs_glob))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def e2_scatter(train_logs_glob: str, out_png: str):
    """Mean negative-phase grad-variance (x) vs final macro nDCG@10 (y).

    One point per (objective, scheme). Saves the scatter (with a fit line) and
    returns the list of points so the relationship can be inspected.
    """
    df = _load_train_logs(train_logs_glob)
    points = []
    for (obj, scheme), grp in df.groupby(["objective", "scheme"]):
        points.append({
            "objective": obj,
            "scheme": scheme,
            "x": float(grp["neg_phase_grad_var"].mean()),
            "y": float(grp["macro_ndcg10"].iloc[-1]),
        })

    xs = np.array([p["x"] for p in points])
    ys = np.array([p["y"] for p in points])

    fig, ax = plt.subplots()
    ax.scatter(xs, ys)
    for p in points:
        ax.annotate(p["objective"], (p["x"], p["y"]))
    if len(points) >= 2:
        slope, intercept = np.polyfit(xs, ys, 1)
        order = np.argsort(xs)
        ax.plot(xs[order], (slope * xs + intercept)[order])
    ax.set_xlabel("mean negative-phase gradient variance")
    ax.set_ylabel("macro nDCG@10")
    _save(fig, out_png)
    return points


def e3_curves(results_glob: str, out_png: str) -> None:
    """nDCG vs number of negatives, per objective x negative-type."""
    paths = sorted(glob.glob(results_glob)) if any(c in results_glob for c in "*?[") else [results_glob]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    fig, ax = plt.subplots()
    for (obj, scheme), grp in df.groupby(["objective", "scheme"]):
        agg = grp.groupby("n_negatives")["ndcg_cut_10"].mean()
        ax.plot(agg.index, agg.values, marker="o", label=f"{obj}/{scheme}")
    ax.set_xlabel("number of negatives")
    ax.set_ylabel("macro nDCG@10")
    ax.legend()
    _save(fig, out_png)


def e4_curves(results_glob: str, out_png: str) -> None:
    """nDCG vs aux-head capacity for the normalizer-head objectives."""
    paths = sorted(glob.glob(results_glob)) if any(c in results_glob for c in "*?[") else [results_glob]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    fig, ax = plt.subplots()
    order = {"constant": 0, "linear": 1, "mlp": 2}
    for obj, grp in df.groupby("objective"):
        agg = grp.groupby("aux_head")["ndcg_cut_10"].mean()
        xs = sorted(agg.index, key=lambda h: order.get(h, 99))
        ax.plot(xs, [agg[h] for h in xs], marker="o", label=obj)
    ax.set_xlabel("aux-head capacity")
    ax.set_ylabel("macro nDCG@10")
    ax.legend()
    _save(fig, out_png)


def e5_calibration(run_glob: str, out_png: str) -> None:
    """Reliability diagram of softmax(scores) vs empirical relevance."""
    paths = sorted(glob.glob(run_glob)) if any(c in run_glob for c in "*?[") else [run_glob]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 11)
    df["bin"] = pd.cut(df["prob"], bins, include_lowest=True)
    grp = df.groupby("bin", observed=True)
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.plot(grp["prob"].mean(), grp["relevant"].mean(), marker="o")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("empirical relevance")
    _save(fig, out_png)


def e6_dynamics(train_logs_glob: str, out_png: str) -> None:
    """Loss / grad-norm / dev-nDCG against steps, per run."""
    df = _load_train_logs(train_logs_glob)
    fig, axes = plt.subplots(3, 1, sharex=True)
    for (obj, scheme), grp in df.groupby(["objective", "scheme"]):
        label = f"{obj}/{scheme}"
        axes[0].plot(grp["step"], grp["loss"], label=label)
        axes[1].plot(grp["step"], grp["grad_norm"], label=label)
        if "dev_ndcg10" in grp:
            axes[2].plot(grp["step"], grp["dev_ndcg10"], label=label)
    axes[0].set_ylabel("loss")
    axes[1].set_ylabel("grad norm")
    axes[2].set_ylabel("dev nDCG@10")
    axes[2].set_xlabel("step")
    axes[0].legend(fontsize="x-small")
    _save(fig, out_png)


def build_all(results_dir: str, figures_dir: str) -> None:
    """Write the E1 table and the E2/E6 figures from the run CSVs."""
    os.makedirs(figures_dir, exist_ok=True)
    beir_glob = os.path.join(results_dir, "beir_all.csv")
    train_glob = os.path.join(results_dir, "trainlog_*.csv")

    table = e1_table(beir_glob)
    table.to_csv(os.path.join(figures_dir, "e1_table.csv"))

    e2_scatter(train_glob, os.path.join(figures_dir, "e2_scatter.png"))
    e6_dynamics(train_glob, os.path.join(figures_dir, "e6_dynamics.png"))


def _save(fig, out_png: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
