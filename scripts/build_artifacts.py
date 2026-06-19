"""Assemble the headline artifacts from pulled run results.

Reads results/<run>/{metrics.json, train_log.csv} for the bake-off runs (4
objectives x 2 seeds, all at random/30k/1000) and writes:
  results/figures/e1_table.{csv,md}  - objective x dataset nDCG@10, mean+/-std, CE reference
  results/figures/e2_scatter.png     - mean negative-phase gradient variance vs macro nDCG@10 (RQ2)
"""

import csv
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = "results"
DATASETS = ["scifact", "nfcorpus", "fiqa", "arguana", "scidocs"]
# run dir -> (objective, seed); all at random negatives, 30k queries, 1000 steps
RUNS = {
    "iter3": ("ce", 1), "s2_ce": ("ce", 2),
    "bake_joint_z": ("joint_z", 1), "s2_joint_z": ("joint_z", 2),
    "bake_margin": ("margin", 1), "s2_margin": ("margin", 2),
    "bake_nce": ("nce", 1), "s2_nce": ("nce", 2),
}
ORDER = ["ce", "joint_z", "margin", "nce"]


def metrics(run):
    return json.load(open(os.path.join(RESULTS, run, "metrics.json")))


def mean_grad_var(run):
    path = os.path.join(RESULTS, run, "train_log.csv")
    vals = []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            v = row.get("neg_phase_grad_var")
            if v:
                vals.append(float(v))
    return statistics.mean(vals) if vals else float("nan")


by_obj = {}
for run, (obj, _seed) in RUNS.items():
    by_obj.setdefault(obj, []).append(metrics(run))

table = []
for obj in ORDER:
    ms = [m["macro_ndcg10"] for m in by_obj[obj]]
    row = {"objective": obj,
           "macro_mean": statistics.mean(ms),
           "macro_std": statistics.pstdev(ms) if len(ms) > 1 else 0.0}
    for ds in DATASETS:
        row[ds] = statistics.mean([m["per_dataset"].get(ds, float("nan")) for m in by_obj[obj]])
    table.append(row)

df = pd.DataFrame(table)
ce_macro = df.loc[df.objective == "ce", "macro_mean"].iloc[0]
df["delta_vs_ce"] = df["macro_mean"] - ce_macro

os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
df.to_csv(os.path.join(RESULTS, "figures", "e1_table.csv"), index=False)
with open(os.path.join(RESULTS, "figures", "e1_table.md"), "w") as f:
    f.write("| Objective | " + " | ".join(DATASETS) + " | macro (mean±std) | Δ vs CE |\n")
    f.write("|---" * (len(DATASETS) + 3) + "|\n")
    for _, r in df.iterrows():
        cells = " | ".join(f"{r[ds]:.3f}" for ds in DATASETS)
        f.write(f"| {r.objective} | {cells} | {r.macro_mean:.3f}±{r.macro_std:.3f} | {r.delta_vs_ce:+.3f} |\n")

print(df.to_string(index=False))

# E2: gradient variance vs quality
colors = {"ce": "C0", "joint_z": "C1", "margin": "C2", "nce": "C3"}
plt.figure(figsize=(6.5, 4.2))
pts = []
for run, (obj, seed) in RUNS.items():
    gv, nd = mean_grad_var(run), metrics(run)["macro_ndcg10"]
    pts.append((obj, gv, nd))
    plt.scatter(gv, nd, c=colors[obj], s=60)
for obj in ORDER:
    plt.scatter([], [], c=colors[obj], label=obj)
plt.xscale("log")
plt.xlabel("mean negative-phase gradient variance (training)")
plt.ylabel("macro nDCG@10")
plt.title("E2 / RQ2: gradient variance vs reranking quality")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "figures", "e2_scatter.png"), dpi=120)

print("\nE2 points (objective: grad_var -> nDCG):")
for obj, gv, nd in sorted(pts, key=lambda x: x[1]):
    print(f"  {obj:8s}: grad_var={gv:.4g}  nDCG={nd:.3f}")
