# Energy-Based Reranker: A Training-Objective Bake-Off

A search **re-ranker** takes the ~100 candidate documents a fast first stage retrieves and
reorders them so the most relevant float to the top. This project reframes a cross-encoder
re-ranker as a conditional **energy-based model** and asks a practical question: does training
it with **energy-based objectives** beat the plain, standard objective (softmax cross-entropy)?
Four objectives are trained identically from the same backbone and compared on MS MARCO → BEIR.

---

## Bottom line (read this first)

**For a practical retrieval / reranking component — including the retrieval layer of a RAG or
memory-augmented system — this study found no reason to adopt energy-based training objectives.**
Trained four ways under identical conditions, the energy-based variants did **not** beat plain
cross-entropy:

- The centerpiece **joint partition-function estimator tied** cross-entropy exactly (0.247 vs 0.247 macro nDCG@10).
- **Pairwise margin** was marginally worse (0.240).
- **NCE** (learned normalizer) was **unstable and collapsed** to near-random (0.035).
- The theoretical payoff we set out to validate — that a **gradient-variance signal predicts the
  winner** — **did not hold up**: variance was not a clean cross-objective predictor of quality.

So energy-based objectives add real implementation and stability complexity for **zero measured
benefit** over the simple, well-understood baseline. **If you want reranking in a retrieval/memory
system, use a standard cross-encoder — ideally a pretrained one — and don't reach for the
energy-based machinery on the strength of this evidence.**

**Scope / honesty.** This is a deliberately small, cheap study: one tiny model
(`MiniLM-L6-H384`), a 30k-query MS MARCO subset, ~1 epoch, 2 seeds, ~$5 of GPU. The trained
re-rankers are **modest in absolute terms — they approach but do not beat a plain BM25 keyword
baseline** (e.g. scifact 0.52 vs BM25 0.66). The negative result is about the *objective choice*,
observed at small scale; it is not a claim that reranking itself is useless, and it does not rule
out a benefit at large scale.

---

## Results

### E1 — the bake-off (macro nDCG@10, mean ± std over 2 seeds)

All four objectives trained identically: `MiniLM-L6-H384` backbone, fresh scoring head, 30k MS
MARCO queries, 1 positive + 8 **random** negatives, ~1 epoch, seq len 256. Evaluated zero-shot on
a 5-dataset BEIR subset, reranking BM25 top-100. CE is the reference column.

| Objective | scifact | nfcorpus | fiqa | arguana | scidocs | **macro (mean±std)** | Δ vs CE |
|---|---|---|---|---|---|---|---|
| cross-entropy (CE) | 0.521 | 0.287 | 0.193 | 0.112 | 0.120 | **0.247 ± 0.007** | — |
| joint-Z (Sander–Blondel) | 0.487 | 0.295 | 0.182 | 0.156 | 0.115 | **0.247 ± 0.007** | +0.000 |
| margin | 0.498 | 0.277 | 0.180 | 0.128 | 0.116 | **0.240 ± 0.008** | −0.007 |
| NCE | 0.024 | 0.051 | 0.039 | 0.031 | 0.030 | **0.035 ± 0.002** | −0.212 |

Reference: BM25 alone scores **0.66** nDCG@10 on scifact (recall@100 ≈ 0.88) — i.e. the trained
re-rankers do not beat the keyword baseline at this scale. The CE/joint-Z/margin gaps are within
the ~0.007 seed-to-seed noise, so those three are statistically indistinguishable; only NCE's
collapse is clearly outside noise.

### E2 — does gradient variance predict quality? (no)

The project's hypothesis was that an objective's negative-phase **gradient variance** would
predict its quality (more variance ⇒ less stable ⇒ worse). It does **not** hold across objectives:
NCE had the *lowest* variance (~2e-6) yet the *worst* quality, while joint-Z had the *highest*
variance (~1800) yet good quality. The metric is objective-scale-dependent — NCE's low variance
reflects **score collapse** (degenerate near-constant output), and joint-Z's high variance is
**clamped and tolerated**. The variance signal is meaningful *within* an objective (cross-entropy's
χ²/variance grows as it overfits) but is not a clean *cross-objective* predictor. See
`results/figures/e2_scatter.png`.

### How the re-ranker was made to work (the bigger story)

Out of the box the re-ranker was **broken** — it scrambled good BM25 candidates into near-random
order (worse than not reranking). An autonomous self-modify loop fixed it by proposing one change
at a time, gating each on a local test suite, training it on a GPU, and keeping it only if macro
nDCG@10 improved:

| Iteration | Change | macro nDCG@10 | Kept? |
|---|---|---|---|
| baseline | CE, **BM25-hard** negatives | 0.085 | — |
| 1 | gradient clipping | 0.068 | discarded |
| 2 | more data (100k / 3000 steps) | 0.044 | discarded |
| 3 | **random negatives** | **0.254** | **kept (3×)** |

The decisive finding: **in a small-data regime, random negatives beat BM25-hard negatives.** Hard
negatives (plausible near-misses) are too hard for a small model on little data; random negatives
teach the transferable *coarse* relevance that zero-shot BEIR rewards. This is the one result with
practical carry-over for anyone training a small re-ranker. (Before concluding the model was
weak rather than buggy, the loop ruled out every pipeline bug: BM25 alone scores the textbook
0.66, training pairs are correct, and train/eval share one tokenizer.)

---

## Method

- **Model.** `nreimers/MiniLM-L6-H384-uncased` (a raw masked-LM, *not* a pretrained re-ranker) +
  a fresh scalar scoring head. Score `s = −energy`; lower energy = more relevant. Starting from
  the raw LM isolates the effect of the training objective from any prior ranking pretraining.
- **Objectives** (one interface, `src/objectives.py`): `ce` (softmax cross-entropy / InfoNCE),
  `nce` (with a learned per-query log-normalizer head), `joint_z` (the Sander–Blondel joint
  partition-function estimator with a learned `τ≈log Z` head, clamped for stability), `margin`
  (pairwise hinge).
- **Training data.** MS MARCO passages via `sentence-transformers/msmarco-hard-negatives` joined
  to passage text; per query, 1 positive + 8 negatives (random or BM25-hard); AdamW, ~1 epoch.
- **Evaluation.** BEIR `scifact, nfcorpus, fiqa, arguana, scidocs`; rerank cached BM25 top-100;
  nDCG@10 via `pytrec_eval`.
- **Variance instrument** (`src/variance.py`): logs exact `χ²(p_θ‖q_ref)` and negative-phase
  gradient variance per training step (the E2 data).

---

## Caveats

- **Demo-grade scale.** One small model, 30k queries, ~1 epoch, 2 seeds. Absolute nDCG is below
  BM25 on several datasets. The contribution is the *relative* objective comparison, not a usable
  re-ranker. The obvious next lift is more training data with random negatives, and/or starting
  from a pretrained cross-encoder.
- **NCE** was run without the warm-start/stabilization that the literature recommends; its collapse
  is an honest as-run finding, not a tuned result.
- **2 seeds** give rough error bars; the CE/joint-Z/margin ordering is within seed noise.
- Energy-based objectives *might* differentiate at much larger negative pools or scale — untested
  here.

---

## Reproduce

```bash
pip install -r env/requirements-cpu.txt        # local: tests + analysis (CPU, no GPU needed)
python -m pytest -q                            # 152 hermetic CPU tests

# GPU runs (on any CUDA box): one config per objective, e.g.
python -m src.train     --config configs/e1_joint_z.yaml --out out/jz --max-minutes 30
python -m src.eval_beir --config configs/e1_joint_z.yaml --ckpt out/jz/best.pt --out out/jz

python scripts/build_artifacts.py              # rebuild the E1 table + E2 plot from results/
```

Per-run metrics, training logs, and checkpoints are saved under `results/`; the headline table and
plot are in `results/figures/`. Configs for every run are in `configs/` (one YAML per objective).
