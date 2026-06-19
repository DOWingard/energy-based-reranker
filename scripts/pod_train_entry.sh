#!/usr/bin/env bash
# On-pod run entry, invoked by `podctl train`. Args: <config> <out_dir> <hours>.
# Trains, evaluates the BEIR subset, writes metrics.json, then touches DONE LAST
# so the controller never reads a half-written result. A failed train/eval still
# produces metrics.json without macro_ndcg10, which the loop treats as a discard.
set -uo pipefail

CONFIG="${1:?config path required}"
OUT="${2:?output dir required}"
HOURS="${3:-3}"

export HF_HOME=/workspace/.cache/hf
export TOKENIZERS_PARALLELISM=false
# shellcheck disable=SC1091
source /workspace/venv/bin/activate

mkdir -p "$OUT"
SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
MAXMIN="$(python -c "print(float('$HOURS')*60.0)")"
START="$(python -c 'import time;print(time.time())')"

set +e
python -m src.train    --config "$CONFIG" --out "$OUT" --max-minutes "$MAXMIN"
TRAIN_RC=$?
python -m src.eval_beir --config "$CONFIG" --ckpt "$OUT/best.pt" --out "$OUT"
EVAL_RC=$?
set -e

END="$(python -c 'import time;print(time.time())')"
python - "$OUT" "$SHA" "$START" "$END" "$TRAIN_RC" "$EVAL_RC" <<'PY'
import json, os, sys
out, sha, start, end, train_rc, eval_rc = sys.argv[1:7]
metrics = {"sha": sha,
           "gpu_hours": round((float(end) - float(start)) / 3600.0, 4),
           "train_rc": int(train_rc), "eval_rc": int(eval_rc)}
beir_path = os.path.join(out, "beir.json")
if os.path.exists(beir_path):
    beir = json.load(open(beir_path))
    metrics["macro_ndcg10"] = beir.get("macro_ndcg10")
    metrics["per_dataset"] = beir.get("per_dataset")
json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
print("metrics:", metrics.get("macro_ndcg10"))
PY

touch "$OUT/DONE"
