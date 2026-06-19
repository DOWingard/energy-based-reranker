# Implementation Plan — Energy-Based Reranker: A Training-Objective Bake-Off

**Status:** proposed plan for human review. No code is written until this is approved.
**Working dir (repo root):** `/home/null/Desktop/work/energy-based-reranker` (not yet a git repo; `git init` is chunk 0).
**Source of truth for requirements:** `CONTEXT/OBJECTIVE.md` (v1 spec). This plan is the executable, test-first elaboration of that spec plus the autonomous RunPod self-modify skill.

This plan is self-contained. Every methodology choice below (test-driven development, chunked reviewable implementation, mutation-checking of tests, fail-fast secrets) is stated as this project's own engineering practice.

---

## Section 0 — Overview, scope, and OPEN DECISIONS

### 0.1 What we are building

Two coupled deliverables:

**(A) The research codebase** (`src/` per OBJECTIVE.md §11): a cross-encoder reranker reframed as a conditional EBM (`score = −energy`, `p(d|q)=exp(s)/Z(q)`), trained under **four objectives** that differ only in how they treat the corpus-level normalizer `Z(q)`:
1. Softmax cross-entropy / InfoNCE — exact MLE over the sampled set (baseline/control).
2. NCE with a learned per-query log-normalizer head `c_φ(q)`.
3. Joint partition-function estimator (Sander–Blondel) with a learned `τ_φ(q)≈log Z(q)` head — the centerpiece.
4. Pairwise margin energy (classic EBR).

Trained on an MS MARCO subset (random and BM25-hard negatives), evaluated zero-shot on a BEIR subset (nDCG@10 headline). A first-class **variance instrument** logs the exact `χ²(p_θ‖q_ref)` over the finite negative pool and the per-batch negative-phase gradient variance, to test whether variance predicts the winner (RQ2).

**(B) The autonomous RunPod autoresearch self-modify skill** (`.claude/skills/autoresearch/`): a local controller that, each iteration, autonomously proposes and applies ONE code/hyperparameter change within an allowed-edit surface aimed at a target metric (macro nDCG@10 on the BEIR subset), runs a **local CPU test gate**, pushes the change to a RunPod GPU pod, triggers (re)training under a fixed wall-clock budget, polls the pod for a results sentinel, pulls metrics, **keeps or discards** the change versus the running baseline, and loops until the target threshold is reached or an iteration/cost budget is exhausted. The fixed E1–E6 grid is the **starting baseline**, not the endpoint.

### 0.2 Design principles (held throughout)

- **Simplicity scales.** Pick the simplest implementation that satisfies all requirements. One clear interface over many. The four losses sit behind a single `compute_loss(...)` contract; the variance instrument is a small pure-function module; the skill is a single Python controller + a markdown instruction file.
- **Test-first is structural.** For every module the test suite is specified and (when built) written before the implementation. Every objective and metric has at least one analytic/golden check. Every key test names the deliberate fault it is guaranteed to catch.
- **CPU-local / GPU-remote split.** Every mechanism test runs on CPU in seconds on tiny synthetic fixtures (a few queries/docs, a 2-layer toy scorer or a tiny random-init MiniLM, a handful of negatives). Real GPU training runs only on RunPod. The local test suite is the contract; the pod is where full runs happen.
- **Fail-fast secrets.** All secrets (RunPod API key, pod id/host/port, SSH key path, wandb key, HF token) come from environment variables only. Startup validates required vars and raises immediately if any is missing — no silent defaults.
- **Reproducibility.** Seeds for `torch`/`numpy`/`random`; pinned versions; BM25 first-stage runs cached as doc-ids only and committed; `run_all.sh` end-to-end; one-command scifact-only smoke test.

### 0.3 OPEN DECISIONS / ASSUMPTIONS (human must confirm before code)

These are the load-bearing choices. The plan states a recommended default for each; please confirm or override.

1. **(a) Pod provisioning.** Does a RunPod pod already exist, or must the skill provision one?
   - **Assumption (default):** A pod is **provisioned out-of-band once** (manually or by a one-shot `scripts/pod_up.py`) and its `RUNPOD_POD_ID` + direct-TCP SSH host/port are supplied via env. The skill **resumes/stops** that pod for lifecycle but does **not** create/terminate it in the loop (no destructive remote ops). Rationale: creating/terminating pods inside the autonomous loop risks runaway cost and image-rebuild churn; resume/stop is idempotent and cheap. **The pod MUST be deployed with TCP port 22 exposed (direct-TCP SSH)** — this is the only channel that does both file movement and remote command execution (verified: the `ssh.runpod.io` proxy cannot do scp/rsync, and neither the SDK nor runpodctl has a remote-exec command).

2. **(b) File-sync + remote-exec mechanism.** **Recommended default: git-push + remote `git fetch/checkout` over direct-TCP SSH**, with the runpod-python SDK used only for pod lifecycle (resume/stop/get).
   - **Why git over rsync vs runpodctl:** The controller's whole job is *keep-or-discard per change*. Git makes each experiment a commit; the pod checks out an exact SHA (`git fetch && git checkout <sha> && <train cmd>`); discard is "don't merge / reset to baseline SHA". Git is atomic at the working-tree level (no partial-file states mid-run) and gives a reproducible record of exactly which code produced which metrics. **rsync-over-SSH** is the viable fallback (true delta sync) but has no commit identity, so keep/discard bookkeeping must live entirely in the controller and a half-finished rsync can leave an inconsistent tree. **runpodctl send/receive is rejected**: croc one-time codes are interactive/stateless, need a receiver already running on the pod, and offer no delta sync or automation hook. The **same** direct-TCP SSH connection that triggers the run also polls the sentinel and pulls metrics back (`ssh ... 'test -f /workspace/out/<sha>/DONE'`, then `scp` the metrics JSON).
   - Confirm: GitHub remote both sides reach, vs a bare repo on the pod pushed to over SSH. **Default: a private GitHub remote** (simplest; the pod pulls a SHA, the controller never needs a writable path layout on the pod beyond the checkout dir).

3. **(c) Self-modify loop knobs.** Confirm:
   - **Target metric + threshold:** macro nDCG@10 over the headline BEIR subset (default subset = §0.3.e). **Default threshold:** "beat the E1 CE baseline macro nDCG@10 by ≥ +0.01 absolute, sustained over 2 confirmation runs" OR an absolute target the human sets. (A hard absolute like 0.50 is dataset-dependent; the default frames improvement *relative to the committed baseline* to avoid an unreachable bar.)
   - **Allowed-edit surface (whitelist):** by default the agent may edit **only** `configs/*.yaml` (hyperparameters within declared ranges) and `src/objectives.py` (loss internals) and `src/train.py` (loop knobs: lr schedule, clamp value, τ warm-start, N, batch). It may **NOT** edit `src/eval_beir.py`, `src/firststage.py`, the metric code, the test suite, or any file outside the whitelist. Editing the metric or eval would let the loop "win" by changing the ruler — explicitly forbidden.
   - **Declared HP ranges:** `lr ∈ [5e-6, 5e-5]`, `N ∈ {4,8,16,31}`, `margin M ∈ {0.5,1,2}`, `clamp |s−τ| ≤ c ∈ [10,40]`, `τ warm-start ∈ {log N, learned}`, `batch B ∈ {8,16,32}`. Confirm ranges.
   - **Per-iteration training budget:** wall-clock per pod run. RunPod runs for hours, so there is no short fixed budget — default **3 h** per run, set per call via `podctl train <sha> --hours H` (unbounded allowed; the on-pod entry script stops training at the cap and still early-stops on dev nDCG@10). Confirm default.
   - **Max iterations:** default **20** (a safety rail; the loop is otherwise continuous until the target is met). **Total cost/time guardrail:** human-set `--budget-gpu-hours` (generous default **48 GPU-hours** cumulative) and/or a `$` cap derived from the pod's hourly rate. The loop halts when the target is met OR any cap binds, whichever first.

4. **(d) Local pre-push gate.** **Confirm this gate is mandatory:** every proposed change must pass the full CPU test suite locally (`pytest -q`, < ~60 s) before it is committed/pushed to the pod. A red gate aborts the push; the controller either auto-repairs (one retry by reverting the offending edit) or discards the iteration and records the failure in the ledger. **Default: gate is mandatory and non-bypassable.**

5. **(e) MS MARCO training-subset size & BEIR subset split.** Confirm:
   - **MS MARCO training subset:** default **100k training queries** (1 positive + N negatives each), sampled deterministically by seed from `sentence-transformers/msmarco-hard-negatives`. Headline runs use this; a `--smoke` size of **2k queries** exists for fast pod smoke. Confirm 100k vs up to 500k.
   - **BEIR headline subset:** **`scifact`, `nfcorpus`, `fiqa`, `arguana`, `scidocs`** (5 small-corpus sets → fast macro mean). **Appendix subset (compute-permitting):** add `trec-covid`, `touche2020`, `quora`. The self-modify loop's target metric is the macro mean over the **headline** subset only (keeps each iteration cheap). Confirm headline-vs-appendix split.

6. **Additional minor decisions (state, low-risk defaults chosen):**
   - **Proposer = the Claude Code session (confirmed).** The loop is driven by a Claude session in this project invoking `/autoresearch`; Claude itself authors each change (true self-modify). A deterministic `guard.py` enforces the allowed-edit whitelist + HP ranges on the staged diff — Claude is the intelligence, the guard is the safety rail. The pod is driven through a Bash-callable `podctl` CLI (no interactive RunPod terminal needed). The loop is continuous and resumable across sessions via the ledger.
   - **Backbone:** `nreimers/MiniLM-L6-H384-uncased` loaded as `AutoModelForSequenceClassification(num_labels=1)` with a fresh head (verified path). `cross-encoder/ms-marco-MiniLM-L6-v2` loaded read-only as the external upper-reference.
   - **Logging:** CSV is the canonical, committed record (per-figure provenance). `wandb` is optional and gated on `WANDB_API_KEY` being present; absent → CSV only, no crash.
   - **Energy-discrepancy objective (§5.5):** **out of scope for v1** (documented stretch only). The interface leaves room to add it later without changing existing losses.

---

## Section 1 — Repository layout & deliverables

Mirrors OBJECTIVE.md §11, rooted at the working dir, with the test tree and the skill location added.

```
energy-based-reranker/                 # repo root (= working dir)
  README.md                            # RQ up front; E1 table + E2 plot; reproduce steps
  CONTEXT/
    OBJECTIVE.md                       # the spec (exists)
    PLAN.md                            # this file
  configs/                             # one YAML per (objective × negative-scheme × seed) + smoke
    base.yaml                          # shared defaults
    e1_ce_bm25_s1.yaml ...             # generated/templated grid configs
    smoke_scifact.yaml                 # tiny 1-step config for the smoke test
  src/
    __init__.py
    config.py                          # dataclass schema + YAML loader + validation
    env.py                             # env-var contract, fail-fast accessors
    seeding.py                         # seed_everything(seed) for torch/numpy/random
    model.py                           # cross-encoder + scoring head + optional tau/c heads
    objectives.py                      # ce, nce, joint_z, margin behind ONE registry interface
    variance.py                        # chi^2(p_theta||q_ref) + negative-phase grad variance
    data.py                            # MS MARCO load, negative sampling (random / BM25-hard), collate
    firststage.py                      # BM25 top-100, cached (ids only)
    train.py                           # training loop; logs grad-variance + chi^2; checkpoint/resume
    eval_beir.py                       # rerank BEIR subset + pytrec_eval metrics
    analysis.py                        # builds E1 table, E2 scatter, E3/E4 curves, E5/E6 figures
  tests/
    conftest.py                        # shared fixtures: tiny corpus/queries/qrels, toy scorer, seeds
    test_config.py
    test_model.py
    test_objectives.py
    test_variance.py
    test_data.py
    test_firststage.py
    test_train_smoke.py                # 1-step CPU smoke of the loop + resumability
    test_eval_beir.py
    test_analysis.py
    test_skill_controller.py           # skill loop unit tests (mocked podctl)
  results/                             # CSVs (seed-level) + figures (generated; .gitkeep)
  cache/
    bm25/                              # cached BM25 top-100 ids per dataset (committed)
  scripts/
    run_all.sh                         # single-GPU end-to-end (all tables/figures)
    smoke.sh                           # scifact-only one-command smoke test
    pod_up.py                          # one-shot pod provisioning helper (out-of-band)
    pod_train_entry.sh                 # on-pod: checkout SHA, train, write metrics + DONE sentinel
  env/
    requirements-cpu.txt               # local CPU test/dev env (pinned)
    requirements-gpu.txt               # RunPod training env (pinned, includes torch+cuda)
  .claude/
    skills/
      autoresearch/
        SKILL.md                       # the loop procedure Claude follows + guardrails (the program.md analog)
        controller.py                  # orchestrates ONE iteration: gate→push→train→poll→pull→keep/discard→ledger
        guard.py                       # enforces the allowed-edit whitelist + HP ranges on the staged diff
        ledger.py                      # resumable state + experiment ledger (JSONL + state.json)
        podctl.py                      # CLI to the pod: pod-up/down/status, push, train, status, results, logs, exec (SSH+SDK)
  .env                                 # local secrets stub (gitignored; exists)
  .gitignore
  pytest.ini                           # test config (markers: cpu, smoke, pod)
  VERSION
```

**Deliverables ranking (from §11):** Primary = `README.md` leading with the E1 objective×dataset nDCG@10 table (mean±std, CE reference column) and the E2 gradient-variance-vs-nDCG plot. Secondary = `objectives.py` single-interface implementation. Tertiary = demo-grade checkpoints. The **headline novel deliverable** is the `.claude/skills/autoresearch/` self-modify skill (Section 7).

---

## Section 2 — Dependencies & environments

Two environments, explicitly split.

### 2.1 Local CPU test/dev env (`env/requirements-cpu.txt`)

Runs the entire test suite and the skill controller. **No GPU, no CUDA.** Torch CPU wheel.

| Package | Pin (recommended) | Purpose | Status |
|---|---|---|---|
| `torch` | `2.3.*` (CPU build) | model + autograd; gradcheck | VERIFY exact patch against CPU wheel index |
| `transformers` | `4.44.*` | AutoModelForSequenceClassification, AutoTokenizer | verified API; VERIFY patch |
| `numpy` | `1.26.*` | arrays, χ² math | stable |
| `pandas` | `2.2.*` | CSV tables | stable |
| `pyyaml` | `6.*` | config loader | stable |
| `pytest` | `8.*` | test runner | stable |
| `pytrec_eval` | latest (`pytrec_eval` or `pytrec-eval-terrier`) | metrics | verified API; VERIFY which PyPI name installs cleanly on the box |
| `bm25s` | latest | BM25 first stage (no Java) | verified API |
| `PyStemmer` (`Stemmer`) | latest | bm25s stemming (optional) | verified usage |
| `beir` | `2.*` | BEIR dataset loaders + EvaluateRetrieval | verified API; VERIFY patch + its transitive pins |
| `datasets` | `2.*`/`3.*` | HF dataset access | VERIFY major (3.x changed some defaults) |
| `huggingface_hub` | latest | `hf_hub_download` for the negatives file | verified function exists |
| `matplotlib` | `3.8.*` | figures | stable |
| `paramiko` *or* stdlib `subprocess`+ssh | — | skill `podctl` (see §7) | **Default: subprocess + system `ssh/scp/git`** (simpler, no extra dep) |
| `runpod` | latest | pod lifecycle (resume/stop/get) | verified signatures |

`ir_datasets` is **optional** (alternative data path); default data path is the HF hard-negatives file, so `ir_datasets` is not a hard dependency for the headline.

### 2.2 GPU (RunPod) training env (`env/requirements-gpu.txt`)

Superset of CPU env with a CUDA torch build (`torch==2.3.* + cuXXX`), `accelerate` (optional, for mixed precision/grad-checkpoint convenience), and `wandb` (optional). Pin exact CUDA build to the pod image's CUDA version (**VERIFY against the chosen pod image at provisioning time**). The model/objective/data code is identical across both envs — only torch build and the presence of a GPU differ.

### 2.3 Env-var contract (fail-fast) — `src/env.py`

A single module owns secrets. Required vars are validated at the entry point of any process that needs them; missing → `RuntimeError` naming the variable. No silent defaults.

```python
# src/env.py
def require(name: str) -> str: ...          # returns value or raises RuntimeError(f"missing env var: {name}")
def optional(name: str, default=None): ...  # returns value or default (only for truly optional, e.g. WANDB)

# Required ONLY for the skill / pod control (not for local tests or local CPU training):
#   RUNPOD_API_KEY        - runpod SDK lifecycle
#   RUNPOD_POD_ID         - target pod id (resume/stop/get)
#   RUNPOD_SSH_HOST       - direct-TCP SSH host (pod public IP)
#   RUNPOD_SSH_PORT       - direct-TCP SSH mapped port for TCP/22
#   RUNPOD_SSH_USER       - usually "root"
#   RUNPOD_SSH_KEY        - path to the private SSH key (e.g. ~/.ssh/id_ed25519)
#   AUTORESEARCH_REPO_URL - git remote the pod pulls from (private)
# Optional everywhere:
#   WANDB_API_KEY         - if absent, logging falls back to CSV only
#   HF_TOKEN              - only needed for gated datasets; MS MARCO/BEIR are public
```

**Fail-fast rule stated in plan:** the skill controller's first action is `env.require(...)` for every var in the required block. Local test/training code never imports those; tests must run with **no** RunPod secrets present.

---

## Section 3 — Datasets: concrete acquisition plan

### 3.1 MS MARCO training subset (verified schema)

**Primary source:** HF dataset `sentence-transformers/msmarco-hard-negatives`, file `msmarco-hard-negatives.jsonl.gz` (download via `huggingface_hub.hf_hub_download(repo_id="sentence-transformers/msmarco-hard-negatives", filename="msmarco-hard-negatives.jsonl.gz", repo_type="dataset")`, then stream-decode with `gzip` + `json.loads` line by line — the known-safe path).

**Row schema (verified):** `{"qid": int, "pos": [pid, ...], "neg": {system_name: [pid, ...], ...}}`. **IDs only — no text.**

**JOIN (verified, required):** passage and query text are NOT in the negatives file. Join against companion dataset `sentence-transformers/msmarco`:
- subset `corpus`: columns `passage_id` (str), `passage` (str) — 8.84M rows → `pid → passage text`.
- subset `queries`: columns `query_id` (str), `query` (str) → `qid → query text`.
- **ID type mismatch (verified):** negatives file uses **int** qid/pid; `sentence-transformers/msmarco` exposes **str** — cast on join.

**VERIFY at implementation time:** the exact enumerated `neg` sub-key system names (structure `{system: [pids]}` confirmed; read off one decoded row to select mining systems, e.g. include `"bm25"` for the BM25-hard scheme).

**Batch construction (per query):** 1 positive `d⁺` (sampled from `pos`) + N negatives under the scheme:
- **BM25-hard scheme:** negatives drawn from `neg["bm25"]` (and/or other dense-miner keys). `q_ref(d|q)` is the empirical mining distribution → treated as the reference; the approximation is noted in logs (per §9).
- **random-from-pool scheme:** negatives drawn uniformly from a large passage-id pool (the corpus id list, or a large precomputed id sample). `q_ref(d|q)` = uniform over the pool → `1/|pool|`. This is the large-corpus-proxy regime where energy objectives should differentiate.

**Subsetting:** deterministic by seed — sort qids, take the first `train_queries` (default 100k) after a seeded shuffle. Text lookups are lazy via in-memory dicts built once (or an on-disk sqlite/`memmap` keyed by pid if RAM-bound on the pod — **default: in-memory dicts on the pod**, 8.8M short passages fit comfortably in pod RAM; on CPU tests we never load the real corpus, only fixtures).

**Alternative path (optional, behind a config flag):** `ir_datasets.load("msmarco-passage/train/triples-small").docpairs_iter()` yields `GenericDocPair(.query_id, .doc_id_a=positive, .doc_id_b=negative)` (verified). Used only if the human prefers ready triples; not the default.

### 3.2 BEIR eval subset (verified schema)

**Loader:** `beir.util.download_and_unzip(url, out_dir) -> str` (returns dataset dir; `url = https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip`). Then:

```python
from beir.datasets.data_loader import GenericDataLoader
corpus, queries, qrels = GenericDataLoader(data_folder=dataset_dir).load(split="test")
# corpus:  dict[doc_id -> {"title": str, "text": str}]
# queries: dict[query_id -> str]
# qrels:   dict[query_id -> dict[doc_id -> int]]
```
(All verified.) Headline subset: `scifact, nfcorpus, fiqa, arguana, scidocs`. Appendix: `trec-covid, touche2020, quora`.

### 3.3 BM25 first-stage top-100 cache format

For each dataset, compute BM25 top-100 candidate doc-ids per query and **cache ids only** (committed, reproducible). Format: `cache/bm25/{dataset}__{split}.jsonl`, one row per query:
```json
{"query_id": "q1", "doc_ids": ["d17","d4", ...100 ids...], "scores": [12.3, 9.8, ...]}
```
(Scores stored for optional fusion/debug; reranking uses ids only.) Reranking is then the only repeated step and BM25 candidates are identical across all objectives/seeds (fairness control from §7).

**MS MARCO dev candidates (for early-stop):** the same `ensure_bm25_cache` path also builds and commits `cache/bm25/msmarco-dev__dev.jsonl` — BM25 top-100 over the MS MARCO passage corpus for the dev queries — so `train.py`'s `evaluate_dev` reranks a fixed cached candidate set rather than retrieving per step. This larger BM25 build is a one-time cached step (pod or local batch), like the BEIR cache.

---

## Section 4 — TDD test architecture

### 4.1 Shared fixtures (`tests/conftest.py`)

- `tiny_corpus`: ~6 docs `{doc_id -> {"title","text"}}` with hand-chosen lexical overlap so BM25 ordering is predictable.
- `tiny_queries`: ~3 queries.
- `tiny_qrels`: hand-set relevance so nDCG@10 has a known closed-form value on at least one query.
- `toy_scorer`: a deterministic 2-layer `nn.Module` mapping a tiny feature vector → scalar score (no transformer); used wherever only the *objective math* is under test, so tests are sub-second. Seeded init.
- `tiny_encoder`: a genuinely tiny `AutoModelForSequenceClassification` config (e.g. hidden 32, 2 layers, vocab from a tiny tokenizer) random-init, for model-plumbing tests that need a real forward pass shape. CPU only.
- `fixed_scores`: hand-set score tensors for analytic loss checks (e.g. `s⁺=2.0`, negatives `[1.0, 0.0]`).
- `seed_all`: autouse fixture calling `seeding.seed_everything(0)` before each test.

### 4.2 Determinism strategy

`seeding.seed_everything(seed)` sets `random.seed`, `numpy.random.seed`, `torch.manual_seed`, `torch.use_deterministic_algorithms(True)` where feasible, and disables cudnn nondeterminism (no-op on CPU). Tests assert exact float equality only against analytic values (with `torch.allclose`, tight atol); they assert *reproducibility* (same seed → identical tensors) for stochastic paths like negative sampling.

### 4.3 Golden-value strategy

Where a value is analytically computable, the test embeds the closed form:
- **CE** on a 2-doc case equals `−log(softmax)` computed by hand.
- **Margin** on hand-set scores equals the explicit `Σ max(0, M − s⁺ + s⁻)`.
- **Joint-Z inner term** `τ + mean(exp(s−τ)) − 1` computed by hand for fixed `s, τ`.
- **NCE** binary-classification loss for fixed scores, `c_φ`, and known `q_ref`.
- **χ²** on a finite pool with hand-set `q_ref` and `p_θ` equals `Σ q_ref·(p_θ/q_ref − 1)²`.
- **nDCG@10** cross-checked against a `pytrec_eval` reference computation AND a hand-computed example on `tiny_qrels`.
- **Gradient correctness:** `torch.autograd.gradcheck` (double precision) on each objective w.r.t. scores (and aux-head params), confirming analytic grads match finite differences.

### 4.4 How GPU-only paths are smoke-tested

Three tiers, explicitly:
- **Fast local CPU tests (the contract):** all objective math, χ²/variance, config, data sampling, collate, BM25 caching, eval metric computation, analysis table/figure builders, skill controller logic (with mocked `podctl`). Run in seconds via `pytest -q`.
- **Local 1-step smoke (`test_train_smoke.py`):** one optimizer step of the real `train.py` loop on `tiny_encoder` + a tiny synthetic batch on CPU, asserting loss is finite, params changed, a checkpoint is written, and a resume restores identical state. Covers loop wiring, not convergence.
- **Pod-only (validated on RunPod, not in CI):** mixed precision (fp16/bf16), gradient checkpointing, full-scale throughput/convergence, real nDCG numbers. These are smoke-tested via `scripts/smoke.sh` (scifact-only, tiny train-subset, 1 epoch) on the pod, and validated by the skill loop's metric pulls.

**Mechanism coverage summary** (which tier validates each):

| Mechanism | Fast CPU | 1-step smoke | Pod only |
|---|---|---|---|
| CE / NCE / joint-Z / margin loss values | ✅ | | |
| Gradients of each objective (gradcheck) | ✅ | | |
| χ² + negative-phase grad variance | ✅ | | |
| Aux heads c_φ / τ_φ forward + shapes | ✅ | | |
| Negative sampling (random/BM25-hard) determinism | ✅ | | |
| BM25 top-100 caching format | ✅ | | |
| nDCG@10 / MRR@10 / Recall@100 | ✅ | | |
| Train loop wiring, checkpoint, resume | | ✅ | |
| Mixed precision, grad checkpointing | | | ✅ |
| Convergence + real nDCG headline | | | ✅ |
| Skill: propose/gate/keep-discard/ledger | ✅ (mock pod) | | |
| Skill: real push→train→poll→pull | | | ✅ |

---

## Section 5 — Module-by-module plan

Convention per module: **Responsibility → Public signatures → TEST CONTRACTS (named tests, asserts, golden checks, mutation caught) → Implementation notes → Coverage tier.** Tests are specified before implementation; when built, written before implementation.

### 5.1 `src/config.py` — config schema & loader

**Responsibility:** typed config object for a run; YAML load + validation; the single place that defines every knob (objective, negatives, model, optim, eval). The allowed-edit surface for the skill (§7) is anchored here.

**Signatures:**
```python
@dataclass(frozen=True)
class ModelCfg:    backbone: str; max_len: int; aux_head: str  # "none"|"constant"|"linear"|"mlp"
@dataclass(frozen=True)
class DataCfg:     train_queries: int; n_negatives: int; neg_scheme: str  # "random"|"bm25_hard"
@dataclass(frozen=True)
class OptimCfg:    lr: float; aux_lr: float; weight_decay: float; warmup_frac: float; max_steps: int; batch_size: int
@dataclass(frozen=True)
class ObjectiveCfg: name: str; margin: float; clamp: float; tau_init: str  # "log_n"|"learned"
@dataclass(frozen=True)
class EvalCfg:     beir_datasets: list[str]; k_values: list[int]; bm25_cache_dir: str
@dataclass(frozen=True)
class RunCfg:      seed: int; model: ModelCfg; data: DataCfg; optim: OptimCfg; objective: ObjectiveCfg; eval: EvalCfg; out_dir: str

def load_config(path: str) -> RunCfg: ...        # YAML -> RunCfg, with merge over base.yaml
def validate_config(cfg: RunCfg) -> None: ...    # raises ValueError on illegal combos
```

**TEST CONTRACTS (`test_config.py`):**
- `test_load_merges_base`: loading a child YAML inherits `base.yaml` defaults; child overrides win. Asserts a known overridden field + a known inherited field.
- `test_validate_rejects_unknown_objective`: `objective.name="bogus"` → `ValueError`. **Mutation caught:** removing the membership check (loop would silently run an undefined objective).
- `test_validate_rejects_aux_head_for_ce_margin`: CE/margin with `aux_head!="none"` → `ValueError` (only NCE/joint-Z use aux heads). **Mutation caught:** dropping the cross-field validation.
- `test_validate_rejects_bad_ranges`: `lr<=0`, `n_negatives<1`, `k_values` non-positive → `ValueError`. **Mutation caught:** off-by-one allowing `n_negatives=0`.
- `test_roundtrip_determinism`: same YAML → identical `RunCfg` twice.

**Impl notes:** plain dataclasses + `yaml.safe_load`; deep-merge child over base. No external schema lib (simplicity).

**Coverage:** fast CPU.

### 5.2 `src/model.py` — cross-encoder + heads

**Responsibility:** the EBM scorer. Cross-encoder producing `s_θ(q,d)`; optional query-only aux head `c_φ(q)` (NCE) / `τ_φ(q)` (joint-Z). One class, head selected by config.

**Signatures:**
```python
class CrossEncoderEBM(nn.Module):
    def __init__(self, backbone: str, max_len: int, aux_head: str = "none"): ...
        # loads AutoModelForSequenceClassification(backbone, num_labels=1) for s_theta;
        # aux_head in {"none","constant","linear","mlp"} builds the c_phi/tau_phi head over a query-only encoding.
    def score(self, input_ids, attention_mask, token_type_ids=None) -> Tensor: ...
        # returns s_theta of shape (B,)  (squeezes the (B,1) logit)
    def aux(self, q_input_ids, q_attention_mask) -> Tensor | None: ...
        # returns tau_phi/c_phi of shape (B,) or None when aux_head=="none"
    @property
    def has_aux(self) -> bool: ...

def build_tokenizer(backbone: str) -> PreTrainedTokenizerBase: ...
def encode_pair(tokenizer, queries: list[str], docs: list[str], max_len: int) -> dict[str, Tensor]: ...
    # tokenizer(queries, docs, truncation="only_second", max_length=max_len, padding=True, return_tensors="pt")
```

**Verified facts used:** `AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)` → `.logits` shape `(B,1)`; tokenizer pair call `tokenizer(q, d, truncation=True, max_length=...)` → `[CLS] q [SEP] d [SEP]` with `token_type_ids`. `nreimers/MiniLM-L6-H384-uncased` exists. `truncation="only_second"` protects the query.

**TEST CONTRACTS (`test_model.py`)** — all on `tiny_encoder`, CPU:
- `test_score_shape`: `score(...)` returns shape `(B,)`, finite. **Mutation caught:** forgetting to squeeze `(B,1)`→`(B,)`.
- `test_encode_pair_format`: encoding `(q,d)` yields `token_type_ids` 0 over query segment, 1 over doc segment; doc-side truncation when doc long and query preserved. **Mutation caught:** swapping arg order (q and d transposed) or wrong truncation side.
- `test_aux_none_returns_none`: `aux_head="none"` → `aux(...)` is `None` and `has_aux is False`. **Mutation caught:** aux head accidentally always constructed.
- `test_aux_constant_linear_mlp_shapes`: each aux head returns `(B,)`. `constant` produces the same scalar for all queries (query-independent), `linear`/`mlp` vary with input. **Mutation caught:** constant head leaking query dependence, or MLP collapsing to constant.
- `test_same_seed_same_init`: two builds with same seed → identical head weights.
- `test_score_grad_flows`: backward through `score` populates encoder + head grads (none `None`). **Mutation caught:** detaching the pooled representation.

**Impl notes:** `score` reads `logits[:,0]`. Aux head reuses the same backbone on a query-only tokenization (`tokenizer(query, ...)` single-text) and pools `[CLS]`; `constant` = a single `nn.Parameter`; `linear` = `nn.Linear(H,1)`; `mlp` = 2-layer. Keep the aux encoder = the same backbone (parameter-shared) by default to stay within memory (note as a config option to use a separate tiny encoder later).

**Coverage:** fast CPU (tiny config) for plumbing; real MiniLM only on pod.

### 5.3 `src/objectives.py` — ONE interface + four losses + aux heads (SECONDARY DELIVERABLE)

**Responsibility:** all four objectives behind a single contract, signalling these are one EBM estimator with different negative-phase treatments. This is the spec's explicitly-called-out secondary deliverable.

**The single interface (precise):**
```python
# A batch view passed to every objective. scores already computed by train.py via model.score().
@dataclass
class LossInputs:
    pos_scores: Tensor      # (B,)      s_theta(q, d+)
    neg_scores: Tensor      # (B, N)    s_theta(q, d-_j)
    aux: Tensor | None      # (B,)      tau_phi(q) / c_phi(q), or None
    log_qref_pos: Tensor | None   # (B,)    log q_ref(d+ | q)   (NCE only; None otherwise)
    log_qref_neg: Tensor | None   # (B, N)  log q_ref(d-_j | q) (NCE only)
    margin: float
    clamp: float
    nu: int                 # NCE noise ratio (== N by default)

# Every objective is a function with THIS signature, registered by name:
ObjectiveFn = Callable[[LossInputs], tuple[Tensor, dict[str, float]]]
OBJECTIVES: dict[str, ObjectiveFn] = {"ce":..., "nce":..., "joint_z":..., "margin":...}

def compute_loss(name: str, inputs: LossInputs) -> tuple[Tensor, dict[str, float]]:
    # single entry point: looks up OBJECTIVES[name]; raises KeyError-with-message on unknown name.
    # returns (scalar loss, metrics dict) where metrics includes per-objective diagnostics
    # (e.g. "neg_phase", "tau_mean", "frac_margin_active") consumed by logging + the variance instrument.
```

**The four implementations (formulas reproduced faithfully from §5):**

- **`ce`** (§5.1): logits `= cat([pos_scores[:,None], neg_scores], dim=1)`; `loss = CrossEntropy(logits, target=0)` i.e. `−log softmax`. Equivalent to `−pos + logsumexp([pos, negs])`. Metrics: `neg_phase = logsumexp(...)`.

- **`margin`** (§5.4): `loss = mean_b Σ_j max(0, margin − pos + neg_j)`. Metrics: `frac_margin_active`.

- **`joint_z`** (§5.3, centerpiece): per query
  `inner = mean_j exp(clamp_to(neg_scores − aux, ±clamp))`,
  `ℓ = aux + inner − 1`,
  `loss = mean_b ℓ − mean_b pos_scores`.
  (aux = `τ_φ(q)`.) Min over θ and φ jointly (both require grad). Metrics: `tau_mean`, `inner_mean`, `neg_phase = inner`. **Numerical guard:** clamp `s−τ` to `±clamp` before `exp` (per §13 risk mitigation).

- **`nce`** (§5.2): with `logit_pos = pos_scores − aux − log(nu) − log_qref_pos`, `logit_neg = neg_scores − aux − log(nu) − log_qref_neg`,
  `loss = −log σ(logit_pos) − Σ_j log(1 − σ(logit_neg_j))` averaged over batch, implemented via `binary_cross_entropy_with_logits` for stability (`−logsigmoid(logit_pos) − Σ logsigmoid(−logit_neg)`). aux = `c_φ(q)`. Metrics: `c_mean`, `neg_phase`.

**TEST CONTRACTS (`test_objectives.py`)** — all CPU, `fixed_scores`:
- `test_ce_matches_closed_form`: for `pos=2.0, negs=[1.0,0.0]`, `loss == −log(e²/(e²+e¹+e⁰))` to atol 1e-6. **Mutation caught:** wrong target index / dropping a negative from the denominator.
- `test_ce_zero_when_pos_dominates`: as `pos→+∞`, loss→0. Sanity.
- `test_margin_closed_form`: `M=1, pos=2.0, negs=[1.5, 0.0]` → `max(0,1−2+1.5)+max(0,1−2+0)=0.5+0=0.5`. **Mutation caught:** wrong sign (pos and neg swapped) → would give `1.5`; off-by-one in the hinge; summing vs mean error.
- `test_margin_sign_sensitivity`: swapping pos/neg changes the loss (guards the exact sign convention `M − s⁺ + s⁻`).
- `test_joint_z_inner_closed_form`: for `negs=[0.5,0.5], τ=0.0` → `inner = mean(exp(0.5),exp(0.5)) = e^{0.5}`; `ℓ = 0 + e^{0.5} − 1`; with `pos=1.0`, `loss = (e^{0.5}−1) − 1`. atol 1e-6. **Mutation caught:** dropping the `−1`, or dropping the `−mean(pos)` positive-phase term (the most likely real bug — silently turns joint-Z into a degenerate objective).
- `test_joint_z_optimum_recovers_logZ`: on a tiny finite pool where `Z` is computable, gradient-descending `τ` (few steps, fixed scores) drives `τ → log Σ exp(s)`. Asserts convergence within tolerance. **Mutation caught:** wrong handling of `aux` (e.g. `+aux` vs `−aux` inside `exp`).
- `test_joint_z_clamp_prevents_overflow`: huge `neg_scores` with finite `clamp` → loss finite (no inf/nan). **Mutation caught:** clamp removed.
- `test_nce_closed_form`: fixed scores, `c_φ=0`, uniform `q_ref=1/P`, `nu=N` → loss equals hand-computed binary-CE sum. **Mutation caught:** dropping the `−log(ν q_ref)` correction term (NCE without it is just logistic regression with a bias error).
- `test_nce_recovers_density_offset`: in a tiny controlled setup, optimizing drives `c_φ` toward the true `log Z` offset. **Mutation caught:** sign error on `c_φ`.
- `test_compute_loss_dispatch`: `compute_loss("ce", inputs)` == `OBJECTIVES["ce"](inputs)`; unknown name raises. **Mutation caught:** registry bypass.
- `test_all_objectives_gradcheck`: `torch.autograd.gradcheck` (float64) on each objective w.r.t. `pos_scores`, `neg_scores`, and `aux` where present. **Mutation caught:** any analytic-vs-autograd mismatch (e.g. a hand-written backward, a wrong clamp that breaks differentiability silently).
- `test_metrics_keys_present`: each objective returns its declared metric keys (so logging/variance don't KeyError). **Mutation caught:** renamed metric key.

**Impl notes:** pure functions, no module state; all use `torch` ops so autograd is exact (no custom backward) — keeps gradcheck meaningful and avoids a class of bugs. Clamp via `torch.clamp(neg_scores - aux, -clamp, +clamp)`.

**Coverage:** fast CPU. The entire objective surface is the local contract.

### 5.4 `src/variance.py` — χ² + negative-phase gradient variance (RQ2 INSTRUMENT, FIRST-CLASS)

**Responsibility:** the variance instrument of §5.6. Two quantities per batch, exactly as specified:
1. **Exact `χ²(p_θ(·|q) ‖ q_ref(·|q))` over the finite negative pool.**
2. **Empirical variance of the per-batch negative-phase gradient.**

**Signatures:**
```python
def chi2_divergence(p_theta: Tensor, q_ref: Tensor) -> Tensor:
    # p_theta, q_ref: (B, P) distributions over the finite pool (rows sum to 1).
    # returns (B,) per-query chi^2 = sum_d q_ref * (p_theta/q_ref - 1)^2.

def p_theta_over_pool(scores_pool: Tensor) -> Tensor:
    # scores_pool: (B, P) = s_theta over the finite pool (pos + negatives).
    # returns (B, P) softmax over the pool = the model's restricted-to-pool distribution.

def neg_phase_grad_variance(neg_scores: Tensor, aux: Tensor | None, clamp: float) -> Tensor:
    # importance-like weights w(d') = exp(clamp(s_theta - tau)); the negative-phase contribution.
    # returns scalar: empirical variance across the N samples (averaged over batch) of the per-sample
    # negative-phase weight (the estimator whose variance theory ties to chi^2).

def batch_variance_report(inputs: "LossInputs", scores_pool: Tensor, q_ref_pool: Tensor) -> dict[str, float]:
    # convenience: returns {"chi2_mean":..., "neg_phase_grad_var":..., "logZ_gap":...} for the logger.
```

**Exact formulas (reproduced from §5.6):**
- `χ² = Σ_{d∈pool} q_ref(d) · (p_θ(d)/q_ref(d) − 1)²`, computed per query then averaged.
- Negative phase is `E_{q_ref}[w(d')]`, `w(d') = exp(s_θ(q,d') − τ(q))`; the **per-batch variance** is the empirical variance of `w` across the N negatives (the doubly-stochastic estimator's noise), reported per query then averaged.

**TEST CONTRACTS (`test_variance.py`)** — CPU, hand-set distributions:
- `test_chi2_zero_when_equal`: `p_θ == q_ref` (e.g. both uniform) → `χ² == 0` exactly. **Mutation caught:** off-by-one in the `−1` (e.g. computing `Σ q·(p/q)²` without subtracting 1 gives 1, not 0).
- `test_chi2_known_value`: 2-point pool, `q_ref=[0.5,0.5]`, `p_θ=[0.75,0.25]` → `χ² = 0.5·(0.5)²·... ` hand-computed exact value (`Σ q(p/q−1)² = 0.5·(0.5)²+0.5·(−0.5)²` with `p/q−1 = 0.5,−0.5` → `0.5·0.25+0.5·0.25 = 0.25`). Asserts `0.25`. **Mutation caught:** wrong normalization or squaring error.
- `test_chi2_nonnegative_random`: random valid distributions → `χ² ≥ 0`.
- `test_p_theta_over_pool_is_softmax`: rows sum to 1; matches `torch.softmax(scores_pool, -1)`. **Mutation caught:** wrong axis.
- `test_neg_phase_var_zero_when_uniform_scores`: all `neg_scores` equal → weight variance 0. **Mutation caught:** using population vs sample variance inconsistently in a way that breaks the zero case (asserts exactly 0 when all equal, which holds for both estimators, so this pins the "all-equal ⇒ 0" invariant).
- `test_neg_phase_var_increases_with_spread`: monotonic — wider score spread ⇒ larger variance. **Mutation caught:** dropping the `exp` (linear weights would not track the e^{2Δ} amplification the theory predicts).
- `test_chi2_tracks_variance_directionally`: across a sweep of score temperatures, `χ²` and `neg_phase_grad_var` move together (Spearman > 0). This is the *instrument's own* validity check that underlies E2. **Mutation caught:** a sign flip that anti-correlates them.

**Impl notes:** pure `torch`, no grad needed for χ² (it's a diagnostic computed under `no_grad`). The negative-phase variance is computed from detached weights (a logged statistic, not part of the loss). `logZ_gap` (for joint-Z/NCE) = `aux − log Σ exp(s_pool)` per query, logged to watch normalizer estimation (ties to the `e^{2Δ}` corollary in §13).

**Coverage:** fast CPU. This is fully a local contract — the instrument is validated offline; only the *trained-model values* of χ² come from pod runs (logged to CSV).

### 5.5 `src/data.py` — MS MARCO loading, negative sampling, collate

**Responsibility:** build training batches `(q, d⁺, N negatives)` under the two schemes; provide `q_ref` log-probs for NCE/joint-Z; tokenize/collate.

**Signatures:**
```python
class MarcoStore:
    # holds qid->query text, pid->passage text, qid->{"pos":[pid], "neg":{system:[pid]}}
    @classmethod
    def from_hf(cls, train_queries: int, seed: int, cache_dir: str) -> "MarcoStore": ...
    def query_text(self, qid: int) -> str: ...
    def passage_text(self, pid: int) -> str: ...
    def qids(self) -> list[int]: ...

class NegativeSampler:
    def __init__(self, store: MarcoStore, scheme: str, n: int, seed: int, pool_pids: list[int] | None): ...
    def sample(self, qid: int) -> tuple[int, list[int], Tensor]: ...
        # returns (pos_pid, neg_pids, log_qref) where log_qref is (1+N,) log q_ref for [pos]+negs.
        # random scheme: q_ref uniform = 1/len(pool); bm25_hard: empirical (uniform over the bm25 neg list), noted approximate.

@dataclass
class Batch:
    queries: list[str]; pos_docs: list[str]; neg_docs: list[list[str]]
    log_qref_pos: Tensor; log_qref_neg: Tensor  # (B,), (B,N); for NCE/joint-Z

def make_dataloader(store, sampler, tokenizer, cfg) -> Iterable[Batch]: ...
def collate(batch_rows, tokenizer, max_len) -> dict: ...  # tokenizes pos + flattened negs
```

**TEST CONTRACTS (`test_data.py`)** — CPU, **synthetic in-memory `MarcoStore`** (never downloads real MS MARCO in tests; `from_hf` is exercised only behind a `@pytest.mark.pod`/integration marker or mocked `hf_hub_download`):
- `test_sampler_returns_n_negatives`: `sample(qid)` returns exactly N distinct negatives, none equal to the positive. **Mutation caught:** off-by-one (`N−1`/`N+1`) or positive leaking into negatives.
- `test_sampler_determinism`: same seed → identical negative ids across two samplers; different seed → different. **Mutation caught:** unseeded RNG.
- `test_qref_uniform_random_scheme`: random scheme → `log_qref == log(1/|pool|)` for every entry. **Mutation caught:** wrong pool size / using counts instead of probabilities.
- `test_qref_bm25_scheme_normalized`: bm25-hard → `exp(log_qref)` sums to 1 over the sampled support. **Mutation caught:** unnormalized q_ref (breaks NCE correction).
- `test_collate_shapes`: collate of B rows with N negs → tokenized tensors with batch dim `B*(1+N)` and correct reshape back to `(B,)`+`(B,N)`. **Mutation caught:** wrong flatten/reshape (the single most dangerous data bug — misaligns scores with labels).
- `test_collate_alignment`: a marker test where pos/neg texts are distinguishable (e.g. token-count) confirms pos lands in the pos slot after reshape. **Mutation caught:** pos/neg interleave bug.

**Impl notes:** `from_hf` uses `hf_hub_download(...msmarco-hard-negatives.jsonl.gz)` + gzip stream for the negatives, and `datasets.load_dataset("sentence-transformers/msmarco", "corpus"/"queries")` for text, building dicts (cast int↔str ids on join — verified mismatch). `pool_pids` for the random scheme = the corpus pid list (or a large sampled subset for memory). Seeded `random.Random(seed)` per sampler.

**Coverage:** fast CPU (synthetic store); real `from_hf` runs on the pod / behind an integration marker.

### 5.6 `src/firststage.py` — BM25 top-100, cached

**Responsibility:** compute and cache BM25 top-100 candidate ids per query per BEIR dataset (verified bm25s API).

**Signatures:**
```python
def build_bm25(corpus: dict[str, dict], stopwords: str = "en") -> tuple["bm25s.BM25", list[str]]:
    # tokenizes corpus texts, returns (retriever, doc_id_order) where doc_id_order maps positional index -> doc_id.
def bm25_topk(retriever, doc_id_order, queries: dict[str, str], k: int = 100, stopwords: str = "en") -> dict[str, list[tuple[str, float]]]:
    # returns query_id -> [(doc_id, score), ...] top-k. Maps bm25s positional indices back to doc_ids.
def cache_run(run: dict, path: str) -> None: ...
def load_run(path: str) -> dict[str, list[str]]: ...   # query_id -> [doc_id,...]
def ensure_bm25_cache(dataset: str, split: str, cache_dir: str) -> dict[str, list[str]]: ...
```

**Verified facts used:** `corpus_tokens = bm25s.tokenize(texts, stopwords="en", stemmer=...)`; `r = bm25s.BM25(); r.index(corpus_tokens)`; `results, scores = r.retrieve(query_tokens, k=100)` — **`results` are positional indices unless `corpus=` is passed**, so we keep `doc_id_order` and map indices→ids ourselves. Shapes `(n_queries, k)`.

**TEST CONTRACTS (`test_firststage.py`)** — CPU, `tiny_corpus`/`tiny_queries`:
- `test_topk_returns_k_or_corpus_size`: returns `min(k, |corpus|)` ids per query, ordered by descending score. **Mutation caught:** off-by-one in k, or wrong sort direction.
- `test_index_to_id_mapping`: a query whose top lexical match is a known doc returns that doc_id (not a raw index). **Mutation caught:** forgetting to map positional index → doc_id (a silent, catastrophic id-corruption bug).
- `test_cache_roundtrip`: `cache_run` then `load_run` returns identical id lists; file is JSONL with ids only. **Mutation caught:** dropping ids or reordering on serialize.
- `test_ensure_cache_idempotent`: second `ensure_bm25_cache` call reads the file, does not rebuild (asserts via a mocked builder call count). **Mutation caught:** cache never hit (would re-run BM25 every eval).

**Impl notes:** `download_and_unzip` from beir feeds the corpus to `build_bm25`. Cache path `cache/bm25/{dataset}__{split}.jsonl`. Stemmer optional (`PyStemmer`); default on for reproducibility but tests run with a fixed setting.

**Coverage:** fast CPU on tiny corpus; full BEIR cache built once (committed) — that build is a pod/local-batch one-shot, not in CI.

### 5.7 `src/train.py` — training loop

**Responsibility:** the loop. Mixed precision, gradient checkpointing, checkpoint/resume, early-stop on MS MARCO dev nDCG@10, logging schema (loss, grad-norm, χ², neg-phase variance, dev nDCG vs steps).

**Signatures:**
```python
def build_optimizer(model: CrossEncoderEBM, cfg: OptimCfg) -> tuple[Optimizer, LRScheduler]:
    # AdamW; separate param group for aux head at cfg.aux_lr; linear warmup+decay over cfg.max_steps.
def train_step(model, batch: Batch, cfg: RunCfg, scaler) -> dict[str, float]:
    # forward pos+neg via model.score; build LossInputs; loss,metrics = compute_loss(cfg.objective.name, inputs);
    # add variance report; backward (scaled); return logged metrics for this step.
def evaluate_dev(model, dev_candidates, dev_qrels, tokenizer, cfg) -> dict[str, float]:
    # reranks MS MARCO dev top-k, returns {"ndcg_cut_10":..., ...} via eval_beir.score_and_eval.
def save_checkpoint(path, model, optimizer, scheduler, step, best, rng_state) -> None: ...
def load_checkpoint(path, model, optimizer, scheduler) -> dict: ...   # restores step/best/rng for resume
def train(cfg: RunCfg, max_seconds: float | None = None) -> dict[str, float]:
    # full loop: seed; build model/data/opt; loop train_step until the EARLIER of cfg.optim.max_steps
    # or max_seconds wall-clock; periodic evaluate_dev; early-stop on dev nDCG@10 patience;
    # checkpoint best+last; write metrics CSV; return final summary.
def main(config_path: str, max_minutes: float | None = None) -> None: ...
    # CLI: load cfg, env (no RunPod needed locally), train (max_seconds = max_minutes*60).
    # scripts/pod_train_entry.sh passes --max-minutes derived from `podctl train --hours`.
```

**Logging schema (CSV, committed provenance):** `results/{run_id}/train_log.csv` columns: `step, loss, grad_norm, neg_phase, chi2_mean, neg_phase_grad_var, tau_mean|c_mean, logZ_gap, dev_ndcg10, lr`. One row per logged step. This CSV is the direct input to E2/E6.

**TEST CONTRACTS:**
- `test_train_smoke.py::test_one_step_runs` (1-step smoke tier): one `train_step` on `tiny_encoder` + synthetic batch → finite loss, grad-norm > 0, at least one param changed. **Mutation caught:** loss detached from graph (no param change).
- `test_train_smoke.py::test_checkpoint_resume_identical`: train 2 steps, checkpoint, build fresh, resume, train 1 more; assert model/optimizer/scheduler/RNG state match a no-interruption 3-step run bit-for-bit. **Mutation caught:** RNG or scheduler state not saved (resume drift) — a classic silent reproducibility bug.
- `test_train_smoke.py::test_early_stop_triggers`: with a stub `evaluate_dev` returning a decreasing sequence, the loop stops after `patience`. **Mutation caught:** off-by-one in patience / never stopping.
- `test_train_smoke.py::test_aux_param_group_lr`: NCE/joint-Z optimizer has the aux head in a group with `aux_lr`. **Mutation caught:** aux head silently sharing the main lr (the spec calls for a possibly-higher aux lr).
- `test_optimizer_warmup_decay`: lr at step 0 ≈ 0, rises to peak at `warmup_frac*max_steps`, decays after. **Mutation caught:** missing warmup / wrong schedule shape.
- `test_train_smoke.py::test_walltime_cap_stops`: with `max_seconds` tiny and a large `max_steps`, the loop stops on wall-clock before exhausting steps. **Mutation caught:** ignoring `max_seconds` (run would overrun its pod budget).

**Impl notes:** `torch.cuda.amp.autocast` + `GradScaler` for fp16 (no-op path on CPU so the smoke test runs); `transformers` gradient checkpointing via `model.gradient_checkpointing_enable()` toggled by a cfg flag. Clamp/τ-warm-start applied per objective. `wandb` logging is additive and gated on `WANDB_API_KEY`. Determinism via `seed_everything(cfg.seed)`.

**Coverage:** 1-step smoke (CPU) for wiring + resume; mixed precision, grad-checkpointing, and convergence are pod-only.

### 5.8 `src/eval_beir.py` — rerank + metrics

**Responsibility:** rerank BEIR top-100 with the trained model and compute nDCG@10 / MRR@10 / Recall@100 via `pytrec_eval` (and optionally BEIR's `EvaluateRetrieval`).

**Signatures:**
```python
def score_candidates(model, tokenizer, queries: dict[str,str], corpus: dict[str,dict],
                     candidates: dict[str,list[str]], cfg) -> dict[str, dict[str, float]]:
    # returns run: query_id -> {doc_id -> reranker_score} over the candidate set only.
def compute_metrics(qrels: dict[str,dict[str,int]], run: dict[str,dict[str,float]],
                    k_values: list[int]) -> dict[str, float]:
    # pytrec_eval RelevanceEvaluator(qrels, {"ndcg_cut.10","recip_rank","recall.100",...}); averages over queries.
    # returns {"ndcg_cut_10":..., "recip_rank":..., "recall_100":...}  (UNDERSCORED output keys).
def evaluate_dataset(model, tokenizer, dataset: str, cfg) -> dict[str, float]: ...
def evaluate_subset(model, tokenizer, cfg) -> dict[str, dict[str, float]]:
    # per-dataset metrics + macro mean over cfg.eval.beir_datasets. Writes results/{run_id}/beir.csv.
```

**Verified facts used:** `pytrec_eval.RelevanceEvaluator(qrel, measures)` with **dotted-in** measure names (`"ndcg_cut.10"`, `"recall.100"`, `"recip_rank"`) and **underscored-out** result keys (`"ndcg_cut_10"`, `"recall_100"`, `"recip_rank"`); `run`/`qrel` dict shapes; BEIR `EvaluateRetrieval.evaluate(qrels, results, k_values)` is static, returns `(ndcg, _map, recall, precision)` with `"NDCG@10"` keys and `ignore_identical_ids=True` (note this gotcha — query/doc id overlap silently drops pairs).

**TEST CONTRACTS (`test_eval_beir.py`)** — CPU, `tiny_*` fixtures + a stub scorer with hand-set scores:
- `test_ndcg10_hand_example`: a query with known relevant docs and a known ranking → `compute_metrics` `ndcg_cut_10` equals a hand-computed nDCG@10. **Mutation caught:** off-by-one in the cutoff (computing nDCG@9 or @11) — the explicit spec-named mutation.
- `test_metric_keys_underscored`: result dict uses `ndcg_cut_10` not `ndcg_cut.10`. **Mutation caught:** indexing the output with the dotted request string (KeyError) — the verified pytrec_eval gotcha.
- `test_metrics_match_pytrec_reference`: `compute_metrics` equals a direct `RelevanceEvaluator` call on the same run/qrels. **Mutation caught:** wrong averaging (e.g. micro vs macro over queries).
- `test_perfect_ranking_ndcg_1`: ranking all relevant docs first → nDCG@10 == 1.0. Sanity bound.
- `test_score_candidates_only_candidates`: run contains exactly the candidate doc_ids, no others. **Mutation caught:** scoring the whole corpus (leakage/cost bug).
- `test_recall100_counts`: hand example where R of K relevant are in top-100 → `recall_100 == R/total_relevant`. **Mutation caught:** wrong denominator.

**Impl notes:** batched scoring over candidates; sort desc; build `run` dict. `pytrec_eval` is the canonical metric; BEIR's `EvaluateRetrieval` available as a cross-check in tests (its `NDCG@10` should match `ndcg_cut_10`). Guard the `ignore_identical_ids` gotcha by ensuring BEIR corpus/query id spaces don't collide (they don't in the chosen datasets; assert in a test).

**Coverage:** fast CPU for metric correctness (the ruler must be exact — it's what the skill optimizes against); full BEIR reranking is pod/local-batch.

### 5.9 `src/analysis.py` — tables & figures

**Responsibility:** turn the committed CSVs into the E1–E6 artifacts.

**Signatures:**
```python
def e1_table(results_glob: str) -> "pd.DataFrame": ...     # objective×dataset nDCG@10 mean±std, CE reference col
def e2_scatter(train_logs_glob: str, beir_glob: str, out_png: str) -> None: ...  # mean grad-var (x) vs macro nDCG@10 (y)
def e3_curves(results_glob: str, out_png: str) -> None: ...  # nDCG vs N per objective×neg-type
def e4_curves(results_glob: str, out_png: str) -> None: ...  # nDCG vs aux-head capacity; tau vs brute-force logZ
def e5_calibration(run_glob: str, out_png: str) -> None: ... # reliability diagram + ECE (optional)
def e6_dynamics(train_logs_glob: str, out_png: str) -> None: ... # loss/grad-norm/dev-nDCG vs steps
def build_all(results_dir: str, figures_dir: str) -> None: ...   # writes README's table + all figures
```

**TEST CONTRACTS (`test_analysis.py`)** — CPU, synthetic CSVs with known content:
- `test_e1_table_shape_and_reference_col`: from synthetic per-seed CSVs, table has one row per objective, one col per dataset + macro mean + a CE-reference delta column; mean±std computed correctly. **Mutation caught:** wrong groupby (mixing seeds into columns) or std over wrong axis.
- `test_e1_macro_mean_correct`: macro mean equals the hand-averaged per-dataset values. **Mutation caught:** weighting datasets unequally.
- `test_e2_scatter_pairs`: number of scatter points == |objective×scheme|; x,y pulled from the right CSV columns (`neg_phase_grad_var`, macro `ndcg_cut_10`). **Mutation caught:** swapping x/y columns (would invert the RQ2 story).
- `test_e2_fit_sign`: on synthetic data with a planted negative correlation, the reported fit slope is negative. **Mutation caught:** correlation sign error.
- `test_build_all_writes_files`: `build_all` produces the table file + each figure path. **Mutation caught:** a figure silently skipped.

**Impl notes:** pure pandas/matplotlib over CSVs (no model dependency) → fully CPU-testable, deterministic. Figures saved to `results/figures/`.

**Coverage:** fast CPU (synthetic CSVs).

---

## Section 6 — Experiment register E1–E6 → code/config/artifact mapping

Each experiment is fully driven by `configs/` YAMLs and emits a named artifact. ≥3 seeds; macro-average over the headline BEIR subset; mean±std.

| ID | Driven by | Code path | Output artifact |
|---|---|---|---|
| **E1 (headline)** | `configs/e1_{obj}_{scheme}_s{seed}.yaml` (4 obj × {bm25_hard} × 3 seeds for headline; +{random} for appendix) | `train.py` → `eval_beir.evaluate_subset` → `analysis.e1_table` | `results/figures/e1_table.(csv\|md)`: objective×dataset nDCG@10, mean±std, **CE reference column** |
| **E2 (RQ2)** | reuse all E1 (+E3) runs' `train_log.csv` | `variance.batch_variance_report` logged in `train.py` → `analysis.e2_scatter` | `results/figures/e2_scatter.png`: mean neg-phase grad-variance (x) vs final macro nDCG@10 (y), point per (objective×scheme), fit line |
| **E3 (ablation: negatives)** | `configs/e3_{obj}_{scheme}_N{4,8,16,31}_s{seed}.yaml` | `train.py` (varies `data.n_negatives`, `data.neg_scheme`) → `analysis.e3_curves` | `results/figures/e3_curves.png`: nDCG vs N per objective×type |
| **E4 (ablation: log-Z head)** | `configs/e4_{nce\|joint_z}_{aux∈constant,linear,mlp}_s{seed}.yaml` | `train.py` (varies `model.aux_head`); brute-force `log Z` probe on a few queries via a helper in `analysis.py` | `results/figures/e4_curves.png`: nDCG vs aux capacity; `τ_φ` vs brute-force `log Z` scatter |
| **E5 (calibration, optional)** | `configs/e5_*` reuse E1 checkpoints | `analysis.e5_calibration` over held-out scores | `results/figures/e5_calibration.png` + ECE table |
| **E6 (stability)** | reuse E1/E3 `train_log.csv` | `analysis.e6_dynamics` | `results/figures/e6_dynamics.png`: loss/grad-norm/dev-nDCG vs steps; divergence incidents flagged |

**Config generation:** a small `scripts/gen_configs.py` (one-shot, not part of the loop) templates the grid from `base.yaml`. Kept simple — emit YAML files; no dynamic config magic. `run_all.sh` iterates the generated configs.

**Kill/null criterion encoded:** `analysis.e1_table` flags "CE strictly best across the board" and `analysis.e2_scatter` reports the χ²/variance explanation — exactly the publishable negative result of §8.

---

## Section 7 — The autonomous RunPod autoresearch self-modify SKILL (headline novel deliverable)

### 7.1 Where it lives & how it's invoked

`.claude/skills/autoresearch/` — a Claude Code skill invoked as a slash command (`/autoresearch`) **by a Claude session working in this project**. The session IS the research agent: `SKILL.md` is the procedure Claude follows each turn (the `program.md` analog) — it states the loop, the allowed-edit surface, the guardrails, the env-var contract, and the resume behavior. The *intelligence* (what to change next) is Claude; the *machinery* (gate, push, trigger, poll, pull, keep/discard, ledger) is deterministic Python (`controller.py`/`guard.py`/`ledger.py`) driven through the `podctl` CLI, so every step is auditable and resumable, not free-form.

**Two ways to run, same machinery:**
- **Interactive:** Claude edits files, then runs `controller.py run-iteration` (or the individual `podctl` commands) and reads the result — one iteration per turn, reasoning about each result before the next change.
- **Continuous:** `controller.py loop` keeps iterating until the target/caps bind, calling back to Claude for the *propose* step each round. For hours-long pod runs it persists state after every iteration, so a session can trigger a run, stop, and a later session resumes with `--resume` (no completed iteration is ever re-run).

**Invocation contract:** `/autoresearch [--max-iters N] [--budget-gpu-hours H] [--target DELTA] [--hours H] [--resume]`. Defaults from §0.3.c.

### 7.2 The loop (pseudocode)

The autoresearch shape (one metric, keep/discard, auto-reinitiate) adapted to remote, Claude-driven execution: **Claude authors one change** to the editable surface, the **pod** is where the (hours-long) training happens, and "reinitiate after updates are pushed" = `podctl push` the change to the pod over git-SSH, `podctl train` to restart the run, then `podctl status`/`podctl results` to poll the results sentinel. The per-iteration `propose` step is the only non-deterministic step (it calls back to Claude); everything else is deterministic Python.

```
function autoresearch_loop(opts):
    env.require(ALL_RUNPOD_VARS)                      # fail-fast: no secret -> abort before any work
    state = ledger.load_or_init()                     # resumable: baseline SHA, baseline metric, history
    baseline = state.baseline                         # starts from the committed E1 CE baseline run

    while state.iters < opts.max_iters
          and state.gpu_hours < opts.budget_gpu_hours
          and baseline.macro_ndcg10 < state.target:

        # 1. PROPOSE - Claude authors ONE change in the working tree (configs/*.yaml, objectives.py, train.py).
        #    The only step that calls back to the Claude session; returns a staged diff + rationale.
        change = claude_propose(state, baseline, ledger.history())

        # 2. GUARD - deterministic static check of the staged diff (no LLM).
        if not guard.check(change):                   # path outside whitelist OR HP outside declared range
            git_restore(change); ledger.append(change, status="guard_rejected"); state.iters += 1; continue

        # 3. LOCAL CPU TEST GATE (mandatory, non-bypassable)
        if not run_local_gate():                      # `pytest -q` over tests/  (~60s, CPU)
            git_restore(change)                        # one auto-repair attempt, else record + skip
            if not run_local_gate():
                ledger.append(change, status="gate_failed"); state.iters += 1; continue

        # 4. PUSH - commit + push to the remote the pod pulls from (each experiment == one commit/SHA)
        sha = podctl("push")                           # git commit + git push; returns the pushed SHA

        # 5. TRAIN - (re)start the run on the pod; runs can take hours
        podctl("pod-up")                               # idempotent: resume_pod(id, gpu_count) if stopped
        podctl("train", sha, hours=opts.hours)         # remote: checkout <sha> && nohup pod_train_entry.sh ...
            #   -> trains until the earlier of max_steps / --hours, early-stops on dev nDCG@10,
            #   -> runs eval_beir on the headline subset,
            #   -> writes metrics.json then `touch DONE` LAST (atomic completion signal)

        # 6. POLL for the results sentinel, then pull metrics (backoff; survives multi-hour runs)
        if not podctl_wait("status", sha, timeout=opts.hours*3600 + slack):
            ledger.append(change, sha, status="timeout"); state.iters += 1; continue   # baseline preserved
        metrics = podctl("results", sha)               # scp metrics.json back, parse

        # 7. KEEP or DISCARD vs running baseline
        if metrics.macro_ndcg10 > baseline.macro_ndcg10 + NOISE_BAND:
            baseline = metrics; state.baseline_sha = sha; status = "kept"
        else:
            status = "discarded"                       # baseline unchanged; bad commit simply not promoted

        # 8. RECORD + advance (resumable checkpoint after every iteration)
        ledger.append(change, sha, metrics, status); state.iters += 1
        state.gpu_hours += metrics.gpu_hours; ledger.save(state)

    podctl("down")                                     # stop (not terminate) the pod; idempotent, non-destructive
    return ledger.summary()                            # best SHA, metric trajectory, kept/discarded counts
```

### 7.3 Propose (Claude) + `guard.py` (deterministic rail)

**The proposer is the Claude session**, not a script. Each iteration Claude reads the ledger history (what was tried, kept, discarded, and why) plus the latest metrics, and writes ONE change to the working tree aimed at the target metric — e.g. raise/lower `lr` within range, change `n_negatives`, switch `neg_scheme`, adjust `clamp`, toggle τ warm-start, switch aux-head capacity, tune margin `M`, or a small objective/loop edit. This is the true self-modify step: the model's own judgement drives the search, which is the point of the autoresearch framing.

`guard.py` is the deterministic safety rail that makes that autonomy safe: `check(staged_diff) -> bool` rejects any change that (a) touches a path outside `{configs/*.yaml, src/objectives.py, src/train.py}` or (b) sets an HP outside its declared range (§0.3.c). It runs **before** the test gate and before any push. The metric/eval/test code is immutable to the loop — Claude cannot move the ruler. `guard.py` has no LLM dependency, so it is fully unit-testable (§7.7).

### 7.4 `podctl` — the pod-control CLI (transport, Bash-callable)

A single CLI wraps the verified RunPod mechanism so Claude (or a human) drives the pod from the shell — no interactive RunPod terminal needed. `python -m podctl <cmd>` (or `scripts/podctl.py`); every subcommand reads secrets via `env.require` (fail-fast) and prints machine-parseable output (JSON on stdout) so `controller.py` and Claude can both consume it.

| Subcommand | Action | Mechanism (verified) |
|---|---|---|
| `podctl pod-up` | resume the pod if stopped; wait until SSH-ready | SDK `resume_pod(pod_id, gpu_count)` (**gpu_count required, positional**) + `get_pod` poll |
| `podctl down` | stop the pod (NOT terminate) | SDK `stop_pod(pod_id)` |
| `podctl pod-status` | print pod state as JSON | SDK `get_pod(pod_id)` |
| `podctl push [--sha S]` | `git commit -am` (if dirty) + `git push`; print the pushed SHA | local git → `AUTORESEARCH_REPO_URL` |
| `podctl train <sha> [--hours H]` | remote: `git fetch && git checkout <sha> && nohup pod_train_entry.sh <sha> <H> <out> &` | direct-TCP SSH |
| `podctl status <sha>` | exit 0 iff `<out>/DONE` exists (for poll loops) | SSH `test -f <out>/DONE` |
| `podctl results <sha>` | scp `<out>/metrics.json` back; print it | SCP over direct-TCP SSH |
| `podctl logs <sha> [--tail N]` | tail the remote run log | SSH `tail` |
| `podctl exec "<cmd>"` | run an arbitrary command on the pod, print stdout/stderr | direct-TCP SSH — **the escape hatch** for ad-hoc pod work |

**SSH base** (direct-TCP, TCP/22 exposed): `ssh -p $RUNPOD_SSH_PORT -i $RUNPOD_SSH_KEY $RUNPOD_SSH_USER@$RUNPOD_SSH_HOST`. The `runpod` SDK is used **only** for lifecycle (resume/stop/get) — it has no remote-exec; `terminate_pod` is never called by the CLI in-loop (guardrail).

- **"Push to the pod" is concretely:** `podctl push` = `git commit` + `git push` to `AUTORESEARCH_REPO_URL`; the pod `git fetch && git checkout <sha>` inside `podctl train`. Atomic at working-tree level; the SHA *is* the keep/discard identity.
- **"Results/updates available" is concretely:** `pod_train_entry.sh` writes `metrics.json` then `touch DONE` **last**, so `podctl status` never reports done on a half-written file and `podctl results` always reads a complete file.
- **Rejected alternatives (recorded):** runpodctl `send/receive` (interactive croc codes, no automation hook); the `ssh.runpod.io` proxy (no scp/rsync). rsync-over-SSH is the documented fallback if a non-git layout is preferred; `podctl` would gain an `--rsync` flag rather than change its interface.

**On-pod entry (`scripts/pod_train_entry.sh <sha> <hours> <out>`):** activates the GPU env, runs `python -m src.train --config <derived> --max-minutes <hours*60>` then `python -m src.eval_beir`, writes `metrics.json` `{macro_ndcg10, per_dataset, gpu_hours, sha}`, then `touch <out>/DONE`. Idempotent: re-running for the same SHA overwrites cleanly; no destructive global ops.

### 7.5 Ledger & resumable state (`ledger.py`)

- `state.json` (the resumable checkpoint): `{baseline_sha, baseline_metric, target, iters, gpu_hours, budget_gpu_hours, max_iters}`. Saved after **every** iteration (so an interrupted loop resumes from the next iteration, never re-running a completed one).
- `ledger.jsonl` (the experiment record, append-only): one line per iteration `{ts, sha, rationale, hp_deltas, status∈{kept,discarded,gate_failed,timeout}, metrics}`.
- **Keep/discard bookkeeping:** baseline advances only on `kept`; a discarded commit is simply never promoted (it remains in git history but `baseline_sha` doesn't point to it). No remote deletion needed → safe restarts.

**Signatures:**
```python
def load_or_init() -> State: ...           # reads state.json or seeds from the committed E1 CE baseline
def append(change, sha=None, metrics=None, status="") -> None: ...
def save(state: State) -> None: ...
def summary() -> dict: ...                  # best sha, trajectory, counts
```

### 7.6 Termination & guardrails

- **Target threshold:** stop when `baseline.macro_ndcg10 ≥ target` (default: E1 CE baseline + ≥0.01, confirmed over 2 runs).
- **Max iterations** (default 20) and **cumulative GPU-hours cap** (human-set, generous default 48; `controller.py` tracks `gpu_hours` from each run's reported duration and halts at the cap). Per-run wall-clock is set by `--hours` (runs may legitimately take hours). Whichever cap binds first stops the loop; otherwise it runs continuously until the target is met.
- **Allowed-edit whitelist:** `guard.py` (static check of the staged diff) + a pre-commit hook, both rejecting any change outside `{configs/*.yaml, src/objectives.py, src/train.py}` or any HP outside its declared range. The metric/eval/test code is immutable to the loop (cannot move the ruler).
- **Local pre-push gate:** mandatory `pytest -q` before any `podctl push`; red → restore/repair or record `gate_failed` and skip. The contract that a broken change never reaches the pod.
- **Idempotent/safe restarts:** `podctl` never calls `terminate_pod`, never `rm -rf` remotely, never force-pushes; pod resume/stop only; per-SHA out dirs so retries don't collide; `--resume` continues from `state.json`. A change that breaks the **pod env** (import error, bad HP) yields no `metrics.json`/`DONE` → `timeout` → discarded, baseline preserved.

### 7.7 Skill test contracts (`test_skill_controller.py`, `test_guard.py`) — CPU, mocked `podctl`

All loop logic is tested locally with a **fake `podctl`** (no real pod) and a **stubbed propose** step (a canned diff stands in for Claude):
- `test_keep_when_metric_improves`: fake metrics above baseline+band → baseline advances, status `kept`. **Mutation caught:** keep/discard comparison inverted (promotes worse runs).
- `test_discard_when_metric_regresses`: below band → baseline unchanged, `discarded`. **Mutation caught:** missing noise band (promoting seed noise).
- `test_guard_rejects_out_of_surface_edit`: a staged edit to `eval_beir.py` → `guard.check` returns False → no gate, no push, status `guard_rejected`. **Mutation caught:** whitelist not enforced (loop could rewrite the metric/ruler).
- `test_guard_rejects_out_of_range_hp`: `lr=1.0` (outside declared range) → rejected. **Mutation caught:** range check dropped (lets the loop set degenerate HPs).
- `test_gate_failure_aborts_push`: a staged edit that passes the guard but fails `pytest` → `podctl push` NOT invoked, status `gate_failed`. **Mutation caught:** pushing without passing the local gate (core safety property).
- `test_resume_skips_completed_iters`: load a mid-run `state.json` → loop continues at the right count, never re-runs a completed iteration. **Mutation caught:** resume re-running iteration 0 (wasted GPU + corrupt ledger).
- `test_budget_caps_halt_loop`: `max_iters=2` and a tiny `budget_gpu_hours` → loop halts at the cap. **Mutation caught:** budget check missing (runaway cost).
- `test_timeout_discards_and_preserves_baseline`: fake `DONE` never appears → status `timeout`, baseline preserved. **Mutation caught:** treating timeout as success.
- `test_env_fail_fast`: missing `RUNPOD_API_KEY` → `RuntimeError` before any `podctl` call. **Mutation caught:** silent default for a secret.
- `test_podctl_status_exit_code`: `podctl status` maps DONE-present→exit 0 / absent→non-zero (so shell poll loops work). **Mutation caught:** inverted sentinel logic.

**Coverage:** all skill *logic* + `guard.py` are fast CPU with a mocked `podctl`; the real `push→train→poll→pull` path and `podctl exec` are validated once on the pod via `scripts/smoke.sh`.

---

## Section 8 — Reproducibility & smoke test

- **`scripts/run_all.sh`:** (1) `gen_configs.py`; (2) `ensure_bm25_cache` for the BEIR subset (uses committed cache if present); (3) iterate E1/E3/E4 configs → `train.py` then `eval_beir.py`; (4) `analysis.build_all` → README table + figures. Single-GPU end-to-end.
- **`scripts/smoke.sh` (one command, scifact-only):** builds (or loads cached) scifact BM25 top-100, trains the CE config for a handful of steps on a 2k-query subset, reranks scifact, prints nDCG@10. Verifies the whole pipeline wiring fast. Also runnable on the pod as the `podctl` smoke.
- **Seeds:** `seed_everything(cfg.seed)` everywhere; data-order and negative-sampling seeded; ≥3 seeds for headline.
- **Cached BM25 committed** (`cache/bm25/*.jsonl`, ids only) so reranking is the only repeated step and candidates are identical across objectives/seeds.
- **Pinned versions** in `env/requirements-{cpu,gpu}.txt`; library versions logged into each run's CSV header for provenance.
- **README deliverables:** the E1 objective×dataset nDCG@10 table (mean±std, CE reference column) and the E2 grad-variance-vs-nDCG plot, up front, with reproduce steps. Self-contained (no reference to external/ephemeral files).

---

## Section 9 — Mutation-testing protocol summary

Each key test is proven to catch a specific injected fault (break the code → test must fail → restore → green). Applied to every changed area before it is considered complete.

| Mechanism | Test | Injected fault it catches |
|---|---|---|
| CE loss | `test_ce_matches_closed_form` | drop a negative from the denominator / wrong softmax target |
| Margin loss | `test_margin_closed_form` / `_sign_sensitivity` | wrong sign (`s⁺`/`s⁻` swapped); hinge off-by-one |
| Joint-Z loss | `test_joint_z_inner_closed_form` | drop the `−1`; **drop the `−E[s⁺]` positive-phase term** |
| Joint-Z optimum | `test_joint_z_optimum_recovers_logZ` | `+aux` vs `−aux` inside `exp` |
| Joint-Z stability | `test_joint_z_clamp_prevents_overflow` | clamp removed (exp overflow) |
| NCE loss | `test_nce_closed_form` | **drop the `−log(ν q_ref)` correction** |
| NCE normalizer | `test_nce_recovers_density_offset` | sign error on `c_φ` |
| All objectives | `test_all_objectives_gradcheck` | any analytic-vs-autograd gradient mismatch |
| χ² | `test_chi2_known_value` / `_zero_when_equal` | off-by-one in the `−1`; squaring/normalization error |
| Neg-phase variance | `test_neg_phase_var_increases_with_spread` | dropping the `exp` (loses e^{2Δ} amplification) |
| Instrument validity | `test_chi2_tracks_variance_directionally` | sign flip anti-correlating χ² and variance |
| nDCG@10 | `test_ndcg10_hand_example` | **off-by-one in the rank cutoff (@9/@11)** |
| Metric keys | `test_metric_keys_underscored` | indexing pytrec_eval output with the dotted request name |
| Negative sampler | `test_sampler_returns_n_negatives` | off-by-one in N; positive leaking into negatives |
| Collate alignment | `test_collate_alignment` | pos/neg reshape misalignment (scores↔labels) |
| BM25 id mapping | `test_index_to_id_mapping` | positional index not mapped to doc_id |
| Cache | `test_ensure_cache_idempotent` | cache never hit (BM25 re-run every eval) |
| Train resume | `test_checkpoint_resume_identical` | RNG/scheduler state not saved (resume drift) |
| Early stop | `test_early_stop_triggers` | patience off-by-one / never stops |
| E1 table | `test_e1_table_shape_and_reference_col` | wrong groupby (seeds into columns) |
| E2 scatter | `test_e2_scatter_pairs` / `_fit_sign` | x/y columns swapped; correlation sign error |
| Skill keep/discard | `test_keep_when_metric_improves` / `_discard_when_metric_regresses` | inverted comparison; missing noise band |
| Skill gate | `test_gate_failure_aborts_push` | pushing without passing the local gate |
| Guard whitelist/range | `test_guard_rejects_out_of_surface_edit` / `_out_of_range_hp` | loop editing the metric/eval (moving the ruler); degenerate HP |
| Skill resume | `test_resume_skips_completed_iters` | re-running completed iterations |
| Skill budget | `test_budget_caps_halt_loop` | runaway cost (cap not enforced) |
| Skill secrets | `test_env_fail_fast` | silent default for a missing secret |
| podctl sentinel | `test_podctl_status_exit_code` | inverted DONE-sentinel logic |

---

## Section 10 — Chunked implementation order (safe bottom-up build)

Each chunk is self-contained, testable in isolation, and only depends on already-built lower chunks. After each: show the diff, run its tests + the mutation check for its key test, and (if green, in-repo) commit.

1. **Repo scaffold + env contract + seeding.** `git init`; `.gitignore` (ignore `.env`, `results/*` except `.gitkeep`, checkpoints); `env/requirements-cpu.txt`; `src/env.py`, `src/seeding.py`; `pytest.ini`; `tests/conftest.py` fixtures. *Safe:* no dependencies; everything below imports these. Tests: `test_env_fail_fast`, seeding determinism.
2. **`config.py`.** Depends on nothing but dataclasses. *Safe:* pure, isolated. Tests: `test_config.py`.
3. **`model.py`.** Depends on transformers + config. *Safe:* tiny-encoder tests need no data/objectives. Tests: `test_model.py`.
4. **`objectives.py` + `variance.py`.** Depend only on torch (consume tensors, not the model). *Safe:* fully analytic tests; no data/training. **These two are independent of each other** and could be built in parallel, but both gate on torch only. Tests: `test_objectives.py`, `test_variance.py` (incl. gradcheck).
5. **`data.py`.** Depends on config + model's tokenizer. *Safe:* tested on synthetic store (no network). Tests: `test_data.py`.
6. **`firststage.py`.** Depends on bm25s + beir loader. *Safe:* tiny-corpus tests; cache format isolated. Tests: `test_firststage.py`.
7. **`eval_beir.py`.** Depends on model + firststage + pytrec_eval. *Safe:* metric correctness tested with stub scorer + tiny qrels. Tests: `test_eval_beir.py`.
8. **`train.py`.** Depends on config+model+objectives+variance+data+eval_beir. *Safe:* 1-step smoke on tiny encoder; resume tested. Tests: `test_train_smoke.py`.
9. **`analysis.py`.** Depends only on CSV schema (decoupled from models). *Safe:* synthetic-CSV tests; can be built any time after the CSV schema (chunk 8) is fixed — **parallelizable with the skill (chunk 10)**. Tests: `test_analysis.py`.
10. **The skill** (`.claude/skills/autoresearch/`: `ledger.py` → `guard.py` → `podctl.py` → `controller.py` + `SKILL.md`). Depends on the repo being trainable (configs + train + eval exist) but its *logic* is tested with a mocked `podctl` and a stubbed propose step, independent of the real pod. *Safe:* `controller.py` is built last and exercised entirely against fakes locally; `guard.py` and `podctl` arg-parsing are pure-unit. Tests: `test_skill_controller.py`, `test_guard.py`. **`scripts/pod_train_entry.sh`, `pod_up.py`** are thin and validated on the pod via `smoke.sh`.
11. **Config grid + `run_all.sh` + `smoke.sh` + README.** Glue; depends on all of the above. *Safe:* no new logic, only wiring; smoke test proves end-to-end.

**Parallelizable, zero-overlap chunks** (if dispatched to separate agents after their dependencies land): chunk 4's `objectives.py` and `variance.py` (both only need chunk 1+config); chunk 9 `analysis.py` and chunk 10 the skill (disjoint files once the CSV schema and trainability exist). Everything else is a linear dependency chain and must be sequential.

---

## Section 11 — Risks & mitigations

Extends OBJECTIVE.md §13 with skill/remote-execution-specific risks.

| Risk | Mitigation |
|---|---|
| **CE beats everything** (likely with hard negatives) | A valid, publishable result. Lead with the E2 variance explanation and show the random/large-pool regime (E3) where energy objectives differentiate. `analysis.e1_table` flags it explicitly. |
| **Energy objectives unstable** (exp blow-up in joint-Z/NCE) | Clamp `s−τ` to `±clamp`; warm-start `τ_φ` to `log N`; raise N; log `logZ_gap`; the `e^{2Δ}` corollary predicts and explains it → turned into an E6 finding. Tested by `test_joint_z_clamp_prevents_overflow`. |
| **Unfair comparison artifacts** | Identical backbone init, data order seed, step count, seq length, BM25 candidates across objectives; only the loss (+aux head) varies; controls reported. |
| **Eval cost on large BEIR sets** | Restrict to the small-corpus headline subset; cache BM25; rerank top-100 only; `score_candidates` tested to score *only* candidates. |
| **Prior-art overlap** | Position as the first modern MCMC-free objective comparison for text reranking with a variance-theory prediction; cite Bhattacharyya 2020 and Sander et al. 2025. |
| **Pod eviction / spot reclaim mid-run** | Missing `DONE` within timeout → iteration `timeout` → discarded, baseline preserved; controller resumes via `state.json`; per-SHA out dirs prevent collision; SDK `get_pod`/`resume_pod` re-readies the pod next iteration. |
| **Sync drift (local vs pod)** | git SHA is the single source of truth; pod does `git fetch && git checkout <sha>` — no partial-file states; no rsync ambiguity. Discard = baseline_sha simply not advanced. |
| **A proposed change breaks the pod env** (import error, bad HP) | Local CPU gate catches most breakage before push; anything that still fails on the pod produces no `metrics.json`/`DONE` → `timeout`/discarded, baseline intact; no destructive remote op runs. |
| **Runaway cost / infinite loop** | Hard caps: `max_iters`, cumulative `gpu_hours` budget, fixed per-iteration wall-clock; loop halts at whichever binds first; `stop_pod` between iterations optional to save idle cost; **no `terminate`/no auto-provision** in the loop. |
| **Loop "wins" by moving the ruler** | Allowed-edit whitelist forbids touching eval/metric/test code (`guard.py` static check + pre-commit hook + `test_guard_rejects_out_of_surface_edit`). |
| **Secret leakage / missing secret** | Secrets via env only; fail-fast `env.require` before any work; `.env` gitignored; nothing secret is committed or logged. |
| **MS MARCO id join mismatch** (int vs str) | Explicit cast on join (verified mismatch); `test_data` covers id handling on the synthetic store; real join validated on the pod smoke. |
| **datasets/beir version churn breaking loaders** | Pinned versions; loader shapes pinned to the verified API; "VERIFY" flags (below) resolved at pin time. |

---

## Appendix — Verified vs VERIFY API status

**Verified (real shapes confirmed from source/docs):**
- `beir`: `GenericDataLoader(data_folder=...).load(split="test") -> (corpus, queries, qrels)` with the exact dict shapes; `download_and_unzip(url, out_dir, chunk_size=1024) -> dir`; `EvaluateRetrieval.evaluate(qrels, results, k_values, ignore_identical_ids=True)` static → `(ndcg,_map,recall,precision)`, keys `"NDCG@10"`; **gotcha:** `ignore_identical_ids=True` silently drops query==doc id pairs.
- `pytrec_eval`: `RelevanceEvaluator(qrel, measures)` + `.evaluate(run)`; **gotcha:** dotted-in (`ndcg_cut.10`) / underscored-out (`ndcg_cut_10`).
- `bm25s`: `tokenize(texts, stopwords=, stemmer=)`, `BM25()`, `.index(tokens)`, `.retrieve(q_tokens, k=) -> (results, scores)`; **gotcha:** results are positional indices unless `corpus=` passed → we keep an id-order map.
- HF `sentence-transformers/msmarco-hard-negatives`: row `{qid:int, pos:[pid], neg:{system:[pid]}}`, **IDs only**; **join required** against `sentence-transformers/msmarco` (`corpus`: passage_id/passage; `queries`: query_id/query); **int↔str id cast** on join; load via `hf_hub_download` + gzip stream.
- `ir_datasets`: `msmarco-passage` `docs_iter().doc_id/.text`, `queries_iter().query_id/.text`, `qrels_iter().query_id/.doc_id/.relevance`; `msmarco-passage/train/triples-small` `docpairs_iter().query_id/.doc_id_a/.doc_id_b`.
- `transformers`: `AutoModelForSequenceClassification.from_pretrained(name, num_labels=1) -> .logits (B,1)` (recommended over manual AutoModel+CLS pooling); `tokenizer(q, d, truncation=True/"only_second", max_length=...)` → `[CLS] q [SEP] d [SEP]` + token_type_ids; `nreimers/MiniLM-L6-H384-uncased` and `cross-encoder/ms-marco-MiniLM-L6-v2` (BertForSequenceClassification, 1 label, 6 layers) both exist.
- RunPod SDK: `runpod.api_key=...`; `get_pod(pod_id)`, `get_pods()`, `resume_pod(pod_id, gpu_count)` (**gpu_count required, positional**), `stop_pod(pod_id)`, `terminate_pod(pod_id)`, `create_pod(...)`. **No remote-exec in SDK or runpodctl** (verified); runpodctl `send/receive` is interactive croc (rejected for the loop). Direct-TCP SSH (TCP/22 exposed) is the only channel doing both file move + exec; the `ssh.runpod.io` proxy cannot scp/rsync.

**VERIFY (resolve at pin/provision time — flagged, not invented):**
- Exact pinned patch versions for `torch` (CPU + matching CUDA build to the pod image), `transformers`, `beir`, `datasets` major (2.x vs 3.x default changes).
- Which PyPI name installs `pytrec_eval` cleanly on the box (`pytrec_eval` vs `pytrec-eval-terrier`).
- Whether `datasets.load_dataset(".../msmarco-hard-negatives", data_files="...jsonl.gz")` auto-loads cleanly vs the known-safe manual `hf_hub_download` + gzip stream (default to manual).
- The exact enumerated `neg` retriever-system sub-key names in the hard-negatives file (read off one decoded row to select mining systems; structure confirmed).
- RunPod REST endpoint JSON field names (`POST /pods/{id}/start|stop`) if REST is used instead of the SDK — SDK is the default, so REST fields are not on the critical path.
- arXiv IDs in OBJECTIVE.md §15 (the spec already marks Pyserini "(verify)"; verify all before publishing the repo).
