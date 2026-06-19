---
name: autoresearch
description: Run one self-modify research iteration (or a continuous loop) against the RunPod pod — propose a change, gate it, train remotely, keep or discard by macro nDCG@10.
---

# autoresearch — remote self-modify loop

You (the Claude session) are the proposer. Each iteration you make ONE change aimed
at improving **macro nDCG@10** on the BEIR headline subset, train it on the pod under
a fixed budget, and keep it only if it beats the running baseline beyond noise. The
deterministic machinery — transport, the edit/HP guard, the keep/discard and budget
rules, the resumable ledger — lives in `src/autoresearch/`; do not reimplement it.

## Setup (once per session)
- Load secrets so `podctl` can reach the pod: `set -a; . ./.env; set +a`
- Ensure the pod is up and get the live SSH endpoint: `python -m src.autoresearch.podctl pod-up`
- State lives in `.autoresearch/state.json` (resumable) and `.autoresearch/ledger.jsonl` (append-only record).

## One iteration
1. **Read state.** `ledger.load_or_init('.autoresearch/state.json', target=..., max_iters=20, budget_gpu_hours=48)`.
   Stop now if `ledger.should_continue(state)` is False.
2. **Propose ONE change** within the edit whitelist `{configs/*.yaml, src/objectives.py, src/train.py}`,
   informed by `.autoresearch/ledger.jsonl` (what was tried, kept, discarded, and why). Examples: lr,
   n_negatives, neg_scheme, clamp, tau warm-start, aux-head capacity, margin, a small objective/loop edit.
3. **Guard (deterministic, before anything else):**
   `from src.autoresearch import guard; ok, reasons = guard.check(guard.changed_paths(), HPS)` where `HPS`
   is the dict of HP values you changed. If not `ok`, revert and record `status="guard_rejected"`; skip to 8.
4. **Local test gate (mandatory):** `python -m pytest -q`. If red, revert the edit (one repair attempt),
   re-run; still red → record `status="gate_failed"` and skip to 8. A broken change must never reach the pod.
5. **Commit + push:** `git add -A && git commit -m "<what changed>"`, then
   `SHA=$(python -m src.autoresearch.podctl push)` (rsyncs the tree, prints the SHA = run identity).
6. **Train (fixed budget):** `python -m src.autoresearch.podctl train "$SHA" --config <cfg> --hours <H>`.
7. **Poll then pull:** until `python -m src.autoresearch.podctl status "$SHA"` exits 0 (sleep ~60s between;
   runs take many minutes — re-checking later across turns is fine), then
   `python -m src.autoresearch.podctl results "$SHA"` → parse `macro_ndcg10`. No DONE within budget → `status="timeout"`.
8. **Keep or discard:** `ledger.decide_keep(new_metric, state.baseline_metric, band=0.005)`. If kept, set
   `state.baseline_sha=SHA`, `state.baseline_metric=new_metric`. Always: `state.iters += 1`,
   `state.gpu_hours += metrics.gpu_hours`, `ledger.append(...)`, `ledger.save(...)`.
9. Loop back to 1.

## Rules
- The guard + the test gate are non-negotiable and run **before** any push. You cannot edit the metric,
  the evaluator, the tests, or the data pipeline — they are frozen so an iteration cannot move the ruler.
- A missing/`None` metric (timeout or crash) never wins; the baseline is preserved.
- `podctl` resolves the live SSH port every call, so it survives pod restarts. It never terminates the pod.
- The loop is resumable: state is saved after every iteration, so a later session continues with no re-runs.
- Finish with `ledger.summary('.autoresearch/ledger.jsonl')` (best SHA, kept/discarded counts, trajectory).
