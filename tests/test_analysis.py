"""Tests for the analysis table/figure builders. CPU, synthetic CSVs with known
content; pure pandas/matplotlib.
"""

import os

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")  # headless; no display

from src.analysis import (  # noqa: E402
    build_all,
    e1_table,
    e2_scatter,
    e6_dynamics,
)


def _write_beir_csvs(results_dir):
    """Per-seed BEIR result rows: objective, scheme, seed, dataset, ndcg_cut_10."""
    rows = []
    # CE: dataset values chosen so per-objective means are clean.
    data = {
        ("ce", 1): {"scifact": 0.60, "nfcorpus": 0.40},
        ("ce", 2): {"scifact": 0.62, "nfcorpus": 0.42},
        ("margin", 1): {"scifact": 0.50, "nfcorpus": 0.30},
        ("margin", 2): {"scifact": 0.52, "nfcorpus": 0.32},
    }
    for (obj, seed), per_ds in data.items():
        for ds, val in per_ds.items():
            rows.append({"objective": obj, "scheme": "bm25_hard", "seed": seed,
                         "dataset": ds, "ndcg_cut_10": val})
    df = pd.DataFrame(rows)
    path = os.path.join(results_dir, "beir_all.csv")
    df.to_csv(path, index=False)
    return path


def _write_train_logs(results_dir):
    """One train_log per (objective, scheme) with neg_phase_grad_var + dev curve."""
    logs = {
        ("ce", "bm25_hard"): {"var": 0.10, "final_ndcg": 0.61},
        ("margin", "bm25_hard"): {"var": 0.50, "final_ndcg": 0.51},
        ("joint_z", "bm25_hard"): {"var": 0.30, "final_ndcg": 0.55},
    }
    for (obj, scheme), vals in logs.items():
        rows = []
        for step in range(1, 6):
            rows.append({
                "objective": obj, "scheme": scheme, "step": step,
                "loss": 1.0 / step, "grad_norm": 0.5,
                "neg_phase_grad_var": vals["var"], "chi2_mean": vals["var"] * 2,
                "dev_ndcg10": vals["final_ndcg"] * step / 5.0,
                "macro_ndcg10": vals["final_ndcg"],
            })
        path = os.path.join(results_dir, f"trainlog_{obj}_{scheme}.csv")
        pd.DataFrame(rows).to_csv(path, index=False)


# ------------------------------ E1 ------------------------------

@pytest.mark.cpu
def test_e1_table_shape_and_reference_col(tmp_path):
    _write_beir_csvs(str(tmp_path))
    table = e1_table(os.path.join(str(tmp_path), "beir_all.csv"))
    # one row per objective
    assert set(table.index) == {"ce", "margin"}
    # a column per dataset + a macro mean + a CE-reference delta column
    assert "scifact" in table.columns
    assert "nfcorpus" in table.columns
    assert "macro" in table.columns
    assert any("ce" in c.lower() and "delta" in c.lower() for c in table.columns)


@pytest.mark.cpu
def test_e1_macro_mean_correct(tmp_path):
    _write_beir_csvs(str(tmp_path))
    table = e1_table(os.path.join(str(tmp_path), "beir_all.csv"))
    # CE per-dataset means: scifact (0.60+0.62)/2=0.61 ; nfcorpus (0.40+0.42)/2=0.41
    # macro = (0.61 + 0.41)/2 = 0.51
    assert table.loc["ce", "macro"] == pytest.approx(0.51, abs=1e-9)
    assert table.loc["margin", "macro"] == pytest.approx(0.41, abs=1e-9)


@pytest.mark.cpu
def test_e1_ce_reference_delta_zero_for_ce(tmp_path):
    _write_beir_csvs(str(tmp_path))
    table = e1_table(os.path.join(str(tmp_path), "beir_all.csv"))
    delta_col = next(c for c in table.columns if "delta" in c.lower())
    # CE's delta against itself is zero; margin is below CE (negative delta).
    assert table.loc["ce", delta_col] == pytest.approx(0.0, abs=1e-9)
    assert table.loc["margin", delta_col] < 0


# ------------------------------ E2 ------------------------------

@pytest.mark.cpu
def test_e2_scatter_pairs(tmp_path):
    _write_train_logs(str(tmp_path))
    out_png = os.path.join(str(tmp_path), "e2.png")
    points = e2_scatter(os.path.join(str(tmp_path), "trainlog_*.csv"), out_png)
    # one point per (objective x scheme) = 3
    assert len(points) == 3
    # x is neg_phase_grad_var, y is macro nDCG@10 -> ce sits at (0.10, 0.61).
    pt = {p["objective"]: (p["x"], p["y"]) for p in points}
    assert pt["ce"][0] == pytest.approx(0.10, abs=1e-9)
    assert pt["ce"][1] == pytest.approx(0.61, abs=1e-9)
    assert os.path.exists(out_png)


@pytest.mark.cpu
def test_e2_fit_sign_negative(tmp_path):
    # Planted negative correlation (higher variance -> lower nDCG); slope < 0.
    _write_train_logs(str(tmp_path))
    out_png = os.path.join(str(tmp_path), "e2.png")
    points = e2_scatter(os.path.join(str(tmp_path), "trainlog_*.csv"), out_png)
    slope = points.slope if hasattr(points, "slope") else _slope_from_points(points)
    assert slope < 0


def _slope_from_points(points):
    import numpy as np

    xs = np.array([p["x"] for p in points])
    ys = np.array([p["y"] for p in points])
    return np.polyfit(xs, ys, 1)[0]


# ------------------------------ E6 / build_all ------------------------------

@pytest.mark.cpu
def test_e6_dynamics_writes(tmp_path):
    _write_train_logs(str(tmp_path))
    out_png = os.path.join(str(tmp_path), "e6.png")
    e6_dynamics(os.path.join(str(tmp_path), "trainlog_*.csv"), out_png)
    assert os.path.exists(out_png)


@pytest.mark.cpu
def test_build_all_writes_files(tmp_path):
    results_dir = str(tmp_path)
    figures_dir = os.path.join(results_dir, "figures")
    _write_beir_csvs(results_dir)
    _write_train_logs(results_dir)
    build_all(results_dir, figures_dir)
    # the E1 table and the E2/E6 figures must all exist.
    assert os.path.exists(os.path.join(figures_dir, "e1_table.csv"))
    assert os.path.exists(os.path.join(figures_dir, "e2_scatter.png"))
    assert os.path.exists(os.path.join(figures_dir, "e6_dynamics.png"))
