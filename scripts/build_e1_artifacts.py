"""Assemble the E1 table and E2 scatter from pulled per-run results.

Each run dir ``results/e1_<obj>_s<seed>/`` carries ``beir.json`` (macro_ndcg10 +
per-dataset nDCG@10) and ``train_log.csv`` (the per-step variance instrument).
This turns those into the tidy CSVs the analysis builders consume, then writes
the headline artifacts under ``results/figures/``:

  - ``e1_table.csv``  : objective x dataset nDCG@10 (mean over seeds), macro mean,
                        CE-reference delta column.
  - ``e2_scatter.png``: mean negative-phase gradient variance (x) vs macro
                        nDCG@10 (y), one point per objective x seed.

Run-dir name encodes objective and seed: ``e1_<objective>_s<seed>``. Pure local
post-processing over committed CSV/JSON provenance; no model or pod dependency.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import pandas as pd

from src.analysis import e1_table, e2_scatter

_RUN_RE = re.compile(r"e1_(?P<obj>ce|nce|joint_z|margin)_s(?P<seed>\d+)$")


def _discover_runs(results_dir: str) -> list[tuple[str, str, int]]:
    """Return (run_dir, objective, seed) for every e1_<obj>_s<seed> result dir."""
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "e1_*_s*"))):
        if not os.path.isdir(path):
            continue
        m = _RUN_RE.search(os.path.basename(path))
        if m:
            runs.append((path, m.group("obj"), int(m.group("seed"))))
    return runs


def assemble(results_dir: str) -> tuple[str, list[str]]:
    """Write beir_all.csv + per-run trainlog CSVs; return their paths.

    Only runs whose beir.json carries a macro_ndcg10 are included (a crashed or
    timed-out run has none and is skipped, with a note).
    """
    runs = _discover_runs(results_dir)
    beir_rows: list[dict] = []
    trainlog_paths: list[str] = []
    skipped: list[str] = []

    for run_dir, obj, seed in runs:
        beir_path = os.path.join(run_dir, "beir.json")
        if not os.path.exists(beir_path):
            skipped.append(f"{os.path.basename(run_dir)} (no beir.json)")
            continue
        beir = json.load(open(beir_path))
        macro = beir.get("macro_ndcg10")
        per_ds = beir.get("per_dataset") or {}
        if macro is None or not per_ds:
            skipped.append(f"{os.path.basename(run_dir)} (no macro/per_dataset)")
            continue

        for dataset, ndcg10 in per_ds.items():
            beir_rows.append({
                "objective": obj, "scheme": "bm25_hard", "seed": seed,
                "dataset": dataset, "ndcg_cut_10": ndcg10,
            })

        log_path = os.path.join(run_dir, "train_log.csv")
        if os.path.exists(log_path):
            log = pd.read_csv(log_path)
            log["objective"] = obj
            # scheme encodes the seed so e2_scatter yields one point per
            # objective x seed (it groups by objective x scheme).
            log["scheme"] = f"s{seed}"
            log["macro_ndcg10"] = macro
            out = os.path.join(results_dir, f"trainlog_{obj}_s{seed}.csv")
            log.to_csv(out, index=False)
            trainlog_paths.append(out)

    if not beir_rows:
        raise SystemExit(f"no runs with metrics found under {results_dir}")
    beir_all = os.path.join(results_dir, "beir_all.csv")
    pd.DataFrame(beir_rows).to_csv(beir_all, index=False)
    if skipped:
        print("skipped:", ", ".join(skipped))
    return beir_all, trainlog_paths


def main(results_dir: str, figures_dir: str) -> None:
    beir_all, _ = assemble(results_dir)
    os.makedirs(figures_dir, exist_ok=True)

    table = e1_table(beir_all)
    table_csv = os.path.join(figures_dir, "e1_table.csv")
    table.to_csv(table_csv)
    print(f"wrote {table_csv}")
    print(table.round(4).to_string())

    trainlog_glob = os.path.join(results_dir, "trainlog_*.csv")
    if glob.glob(trainlog_glob):
        points = e2_scatter(trainlog_glob, os.path.join(figures_dir, "e2_scatter.png"))
        print(f"wrote {os.path.join(figures_dir, 'e2_scatter.png')} ({len(points)} points)")
        for p in points:
            print(f"  {p['objective']}/{p['scheme']}: var={p['x']:.4f} ndcg10={p['y']:.4f}")


def _cli(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="build_e1_artifacts")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args(argv)
    main(args.results_dir, args.figures_dir)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_cli())
