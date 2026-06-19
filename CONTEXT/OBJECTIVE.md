# Project Context File — Energy-Based Reranker: A Training-Objective Bake-Off

**Repo working title:** `energy-reranker-objectives`
**One-line:** Train a cross-encoder reranker as a conditional energy-based model and determine, on a standard IR benchmark, which energy-based training objective produces the best reranker — and whether gradient-variance theory predicts the winner.
**Compute target:** single GPU (16–24 GB), runs in hours.
**Status:** complete project specification, v1. This document is self-contained: an agent can produce an end-to-end build plan from this file alone.

---

## 0. How to use this document

Sections 1–3 define the problem, the honest framing, and the hypotheses. Sections 4–5 specify the model and the four training objectives at implementation level (exact loss formulas). Sections 6–7 give datasets with exact retrieval sources and the evaluation protocol. Section 8 is the experiment/test register. Sections 9–12 cover training strategy, metrics tooling, repo layout, and reproducibility. Section 13 lists risks. Section 14 is compute budget. Section 15 is the citation-complete reference list. Section 16 is a glossary so no external definitions are needed.

> **Citation note.** arXiv IDs below are canonical and given from standard knowledge; the few less-common ones are marked *(verify)*. Verify all IDs against arxiv.org before publishing the repo, but they are sufficient to build the plan.

---

## 1. Project summary

A **reranker** scores how relevant a document is to a query; in a retrieval pipeline it reorders the ~100 candidates returned by a fast first stage (BM25 + dense) and keeps the top few for downstream use. The dominant reranker is a **cross-encoder**: query and document are concatenated and passed jointly through a transformer, which emits one scalar relevance score (`[CLS] query [SEP] document [SEP] → score`). The standard training loss is softmax cross-entropy over a positive and some sampled negatives.

This project reframes the cross-encoder's scalar output as an **energy** `E_θ(q,d) = −s_θ(q,d)` (lower energy = more relevant), making the reranker a **conditional energy-based model (EBM)** with Gibbs–Boltzmann form
$$
p_\theta(d\mid q) = \frac{\exp(s_\theta(q,d))}{Z(q)}, \qquad Z(q)=\sum_{d'\in\text{corpus}}\exp(s_\theta(q,d')).
$$
At inference the model is an ordinary reranker (sort candidates by score). The research content is entirely in **how it is trained**: we compare four training objectives that differ in how they handle the (intractable, corpus-level) normalizer `Z(q)`, and we test whether a gradient-variance prediction from energy-based estimation theory forecasts which objective wins.

---

## 2. Background and the honest framing

### 2.1 Why the normalizer is the crux
Conditional MLE training minimizes `−log p_θ(d⁺|q) = −s_θ(q,d⁺) + log Z(q)`. The gradient has a positive phase (pull energy down on the true relevant doc) and a negative phase (push energy up everywhere else, weighted by `p_θ`). The negative phase requires `Z(q)`, a sum over the **entire corpus** (millions of documents) — intractable.

### 2.2 The critical scoping fact (do not skip)
If you only ever normalize over a **small fixed candidate set** (e.g. K = 8–32 sampled negatives), then `Z(q)` is a sum over K terms, which is **tractable**, and plain softmax cross-entropy is already **exact MLE** over that set. In that regime the fancy energy objectives offer nothing. **The energy objectives only become meaningful when the negatives are meant to approximate the full corpus** — i.e., when you care that your K negatives are a sample from a large space and you want a principled treatment of the implied corpus-level normalizer. This is exactly the standard "in-batch / hard-negative softmax is a biased approximation to full-corpus softmax" situation in dense retrieval. So:

> **Framing the project must adopt:** the four objectives are competing principled treatments of the corpus-level normalizer when training from sampled negatives. The question is which treatment yields the best-generalizing reranker. This is a real, open, contained question; the tractable-K case is the trivial control.

### 2.3 Why this is a good portfolio/research artifact
It connects energy-based estimation theory (including the Sander–Blondel joint partition-function estimator and the χ²/gradient-variance result) to a practical, benchmarkable retrieval component, trains real models on one GPU, and yields a clean headline result whether the answer is positive ("an energy objective wins") or negative ("cross-entropy is best, and here's the variance reason why").

---

## 3. Research question and hypotheses

**RQ1 (headline).** Among {softmax cross-entropy, NCE with learned normalizer, joint partition-function estimator, pairwise margin energy}, which yields the best reranker (nDCG@10) on BEIR when trained from MS MARCO with sampled/hard negatives?

**RQ2 (theory hook).** Does the per-query gradient variance of the negative-phase estimator — predicted to scale with `χ²(p_θ(·|q) ‖ q_ref(·|q))` (the chi-square divergence between the model and the negative-sampling distribution) — correlate (negatively) with final reranking quality and training stability across objectives and negative-sampling schemes?

**RQ3 (ablations).** How do (a) number of negatives, (b) negative type (random vs BM25-hard), and (c) presence of a learned log-partition head affect each objective?

**Hypotheses.**
- **H1.** With *hard* negatives and a small K, cross-entropy is hard to beat (it is exact MLE over the sampled set). Energy objectives differentiate themselves mainly under *large/random* negative pools where the corpus-normalizer treatment matters.
- **H2.** Objectives/schemes whose negative-phase estimator has lower gradient variance (lower `χ²(p_θ‖q_ref)`) train more stably and reach higher nDCG — a real-task validation of the variance theory.
- **H3.** The joint partition-function estimator with a learned per-query `τ_φ(q)≈log Z(q)` head matches or beats cross-entropy specifically in the random/large-pool regime, where learning the normalizer helps.

All hypotheses are falsifiable from the experiments in §8; negative results are reportable.

---

## 4. Model architecture

- **Backbone:** a pretrained transformer encoder used as a cross-encoder. For fair objective comparison, **initialize every run from the same backbone**. Recommended: `cross-encoder/ms-marco-MiniLM-L6-v2` style architecture but **start from the raw LM** `nreimers/MiniLM-L6-H384-uncased` (or `distilbert-base-uncased` / `bert-base-uncased`) with a **fresh scoring head**, so differences are attributable to the objective, not to pretraining on ranking. Also evaluate the already-trained `cross-encoder/ms-marco-MiniLM-L6-v2` as an external upper-reference.
- **Input:** `[CLS] query [SEP] document [SEP]`, max sequence length 256 (512 for long-doc datasets).
- **Scoring head:** linear layer on the `[CLS]` (pooled) representation → scalar `s_θ(q,d)`. Energy `E_θ = −s_θ`.
- **Optional partition head (for the joint-Z objective only):** a second small head `τ_φ(q)` taking the *query-only* encoding (or a separate tiny encoder) → scalar approximating `log Z(q)`. Ablate {constant scalar, linear head, 2-layer MLP head}.

---

## 5. Training objectives (exact, implementable)

Notation: query `q`, positive document `d⁺`, negative set `N(q)={d⁻₁,…,d⁻ₙ}` sampled from a negative/reference distribution `q_ref(·|q)`. Score `s_θ(q,d)`; energy `E_θ(q,d)=−s_θ(q,d)`. `σ` = sigmoid.

### 5.1 Softmax cross-entropy / InfoNCE — BASELINE
$$
\mathcal{L}_{\text{CE}} = -\log \frac{\exp(s_\theta(q,d^+))}{\exp(s_\theta(q,d^+)) + \sum_{d^-\in N(q)} \exp(s_\theta(q,d^-))}.
$$
Exact conditional MLE over the sampled set `{d⁺}∪N(q)`. The control everyone uses.

### 5.2 Noise-Contrastive Estimation (NCE) with learned normalizer
Learn `s_θ` and a per-query log-normalizer `c_φ(q)` (scalar head) so the model log-density is `s_θ(q,d) − c_φ(q)`. With ν noise samples per positive drawn from a known `q_ref` (uniform over pool, or BM25 negatives with known sampling prob), binary-classify data vs noise:
$$
P(\text{data}\mid q,d) = \sigma\!\big(s_\theta(q,d) - c_\varphi(q) - \log(\nu\, q_{\text{ref}}(d\mid q))\big),
$$
$$
\mathcal{L}_{\text{NCE}} = -\log P(\text{data}\mid q,d^+) - \sum_{d^-\in N(q)} \log\big(1 - P(\text{data}\mid q,d^-)\big).
$$
Yields a self-normalized model; `c_φ(q)` learns `log Z(q)`. (Gutmann & Hyvärinen.)

### 5.3 Joint partition-function estimator — CENTERPIECE (Sander–Blondel)
Learn `s_θ(q,d)` and `τ_φ(q)≈log Z(q)` jointly, MCMC-free, with negatives `d'~q_ref(·|q)`:
$$
\ell(q) = \tau_\varphi(q) + \mathbb{E}_{d'\sim q_{\text{ref}}(\cdot\mid q)}\big[\exp(s_\theta(q,d') - \tau_\varphi(q))\big] - 1,
$$
$$
\mathcal{L}_{\text{JZ}} = \mathbb{E}_q[\ell(q)] - \mathbb{E}_{(q,d^+)}[s_\theta(q,d^+)].
$$
Estimate the inner expectation with the N(q) samples (doubly-stochastic gradient). At the optimum `τ_φ(q)→log Z(q)` over the reference support. Min over both `θ` and `φ` (joint SGD). This is the thesis object applied to reranking; the learned `τ_φ` head is the distinguishing feature to ablate (§8 E4).

### 5.4 Pairwise margin energy — classic energy reranking (EBR)
$$
\mathcal{L}_{\text{margin}} = \sum_{d^-\in N(q)} \max\big(0,\; M - s_\theta(q,d^+) + s_\theta(q,d^-)\big),
$$
margin hyperparameter `M` (e.g. 1.0). This is the established energy-based reranking objective (Bhattacharyya et al. 2020) and the natural prior-art comparison.

### 5.5 (Optional stretch) Energy discrepancy
Schröder et al.'s MCMC-free contrastive loss via perturbed positives. **Caveat:** it is defined for learning `p(x)`; instantiating it for conditional discrete `p(d|q)` over documents is non-obvious (what is a "perturbation" of a document in label space). Include only as a research stretch, and document the chosen perturbation explicitly if attempted. Do not block the project on it.

### 5.6 The variance instrument (shared across objectives, for RQ2)
For each objective, the negative-phase term is an expectation under `q_ref` of importance-like weights `w(d') = exp(s_θ(q,d') − τ(q))` (with `τ` the relevant normalizer: `log Z` est., `c_φ`, or implicit). Log, per training batch:
- the empirical **variance of the per-batch negative-phase gradient**;
- the exact **`χ²(p_θ(·|q) ‖ q_ref(·|q))`** computed over the finite negative pool (tractable since the pool is finite): `χ² = Σ_{d∈pool} q_ref(d)·(p_θ(d)/q_ref(d) − 1)²`.
Theory predicts gradient variance tracks `χ²` and that higher `χ²`/variance ⇒ less stable training ⇒ lower nDCG. This is the data for the RQ2 plot.

---

## 6. Datasets and exact sources

### 6.1 Training data — MS MARCO passage ranking
The standard reranker training corpus: ~500k training queries, ~8.8M passages, sparse relevance labels, large pool for negatives. Acquire via any of:
- **sentence-transformers mined hard negatives (recommended):** HuggingFace dataset `sentence-transformers/msmarco-hard-negatives` (file `msmarco-hard-negatives.jsonl.gz`) — each row has a query, positive passage(s), and hard negatives mined by multiple retrievers. Ideal for cross-encoder training. Also `sentence-transformers/msmarco` variants.
- **ir_datasets:** `ir_datasets.load("msmarco-passage/train")` (docs, queries, qrels); `msmarco-passage/train/triples-small` gives ready `(query, positive, negative)` triples.
- **HuggingFace:** `microsoft/ms_marco` (v1.1/v2.1) and `BeIR/msmarco` + `BeIR/msmarco-qrels`.

For a single-GPU budget, subsample to ~100k–500k training queries (or ~1–5M triples). Build, per query, one `d⁺` plus N negatives sampled under the scheme being tested (random-from-pool vs BM25-hard).

### 6.2 Evaluation data — BEIR (zero-shot IR benchmark)
BEIR is a heterogeneous suite for zero-shot retrieval evaluation; nDCG@10 is its headline metric. Acquire via:
- **`beir` pip package:** `from beir.util import download_and_unzip`; datasets at `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip`. `beir.datasets.data_loader.GenericDataLoader` loads `corpus`, `queries`, `qrels`.
- **HuggingFace mirror:** `BeIR/{name}` (corpus+queries) and `BeIR/{name}-qrels`.

**Recommended single-GPU subset** (small enough to retrieve + rerank quickly, diverse): `scifact`, `nfcorpus`, `fiqa`, `arguana`, `scidocs`, `trec-covid`, `touche2020`, `quora`. (Add `dbpedia-entity` or `cqadupstack` only if compute allows.) These give a robust mean nDCG@10 without large-corpus eval cost. Always also report MS MARCO dev (in-domain) for reference.

### 6.3 First-stage retrieval (to produce candidates to rerank)
Rerankers are evaluated on top-K candidates from a first stage. Use **BM25 top-100**:
- **`bm25s`** (pure-Python, lightweight, no Java) — simplest; or
- **`pyserini`** (Anserini/Lucene; needs Java) — BEIR-standard, reproducible; or
- BEIR's built-in BM25 via Elasticsearch/pyserini.
Cache the BM25 runs (top-100 doc ids per query per dataset) so reranking is the only repeated step.

---

## 7. Evaluation protocol

For each BEIR dataset: (1) load `corpus`, `queries`, `qrels`; (2) get BM25 top-100 per query (cached); (3) score each (query, candidate) with the trained reranker; (4) sort by score; (5) compute **nDCG@10** (headline), **MRR@10**, **Recall@100** using `pytrec_eval` (BEIR's `EvaluateRetrieval` wraps this). Report per-dataset and the macro-average across the subset. Run **≥3 seeds**; report mean ± std. Keep BM25 candidates identical across all objectives/seeds so only the reranker varies.

---

## 8. Experiment / test register

Each test isolates one question with a pre-registered output. Macro-average over the BEIR subset unless stated; ≥3 seeds; mean ± std.

| ID | Question | Procedure | Output artifact | Decision |
|---|---|---|---|---|
| **E1 (headline)** | Which objective makes the best reranker? | Train all four objectives from the same backbone on the same MS MARCO subset, identical steps/negatives; eval on BEIR subset | Table: objective × dataset → nDCG@10 (+ macro mean), CE as the reference column | Best objective; whether any beats CE beyond seed noise |
| **E2 (theory, RQ2)** | Does χ²/gradient-variance predict quality? | Log per-batch negative-phase gradient variance and exact `χ²(p_θ‖q_ref)` during training for every run in E1 (+ E3) | Scatter: mean gradient variance (x) vs final macro nDCG@10 (y), points = (objective × negative-scheme); fit | Negative correlation confirms/falsifies H2 |
| **E3 (ablation)** | Effect of negatives | Sweep N∈{4,8,16,31} and type∈{random, BM25-hard} per objective | nDCG vs N curves per objective × type | Confirms H1 (CE strong with hard negatives; energy objectives differentiate on random/large pools) |
| **E4 (ablation)** | Does learning log-Z help? | For joint-Z and NCE, ablate the normalizer head ∈ {constant, linear, MLP} | nDCG vs head-capacity; measured `τ_φ(q)` vs a brute-force `log Z` estimate on a few queries | Whether a learned per-query normalizer helps (H3) |
| **E5 (calibration, optional)** | Are energies calibrated probabilities? | Reliability diagram of `softmax(scores)` vs empirical relevance on held-out | Calibration plot + ECE per objective | Side-benefit claim of the energy framing |
| **E6 (stability)** | Training dynamics per objective | Log loss/grad-norm/nDCG-on-dev vs steps | Convergence curves; divergence incidents | Stability ranking; supports E2 narrative |

**Kill/■null criteria (report honestly):** if E1 shows CE strictly best across the board and E2 shows the variance reason (energy objectives have higher `χ²`/variance under the tested negative schemes), that is a complete, publishable negative result — "for reranking with hard negatives, exact-MLE cross-entropy dominates; energy objectives only help in the random/large-pool regime, as variance theory predicts."

---

## 9. Training strategy

- **Optimizer:** AdamW, lr 1e-5–2e-5 (full fine-tune) with linear warmup (10% steps) + linear decay; weight decay 0.01.
- **Precision/throughput:** fp16/bf16 mixed precision; gradient checkpointing if memory-bound.
- **Batch construction:** per step, B queries (B=16–32), each with 1 positive + N negatives → effective B×(1+N) cross-encoder forward passes; tune B,N to GPU memory (seq len 256).
- **Negatives:** two regimes per §8 E3 — (a) **BM25-hard** (mined; the realistic regime where CE is strong), (b) **random-from-pool** (the large-corpus-proxy regime where energy objectives should differentiate). For NCE/joint-Z, record the sampling prob `q_ref(d|q)` (uniform for random; for BM25-hard, treat as the reference and note the approximation).
- **Schedule:** 1–3 epochs over the chosen MS MARCO subset; early-stop on MS MARCO dev nDCG@10.
- **Fairness controls:** identical backbone init, data order seed, step count, sequence length, and negative pool across objectives; only the loss (and, for joint-Z/NCE, the extra normalizer head) changes.
- **Hyperparameter notes per objective:** margin `M` (margin loss) tuned in {0.5,1,2}; ν (NCE noise ratio) = N; joint-Z: same N as the inner-expectation sample size; for joint-Z/NCE consider a slightly higher lr on the normalizer head.

---

## 10. Metrics and tooling

- **Metrics:** nDCG@10 (headline), MRR@10, Recall@100, plus training-side gradient variance and `χ²` (the RQ2 instrument).
- **Libraries:** `transformers` + `torch` (model/training); `sentence-transformers` (cross-encoder utilities, MS MARCO data, hard negatives); `beir` (eval datasets + `EvaluateRetrieval`); `pytrec_eval` (metrics); `bm25s` or `pyserini` (first stage); `datasets`/`ir_datasets` (data access); `matplotlib`/`pandas` (plots/tables); `wandb` or CSV logging (curves).
- **Determinism:** seed `torch`, `numpy`, `random`; log library versions; fixed BM25 runs.

---

## 11. Repository structure & deliverables

```
energy-reranker-objectives/
  README.md                # RQ up front; headline table + RQ2 plot; how to reproduce
  configs/                 # one YAML per (objective × negative-scheme × seed)
  src/
    model.py               # cross-encoder + scoring head + optional tau/c head
    objectives.py          # ce, nce, joint_z, margin behind ONE interface(objective=...)
    data.py                # MS MARCO loading, negative sampling (random / BM25-hard)
    train.py               # training loop; logs grad-variance + chi^2
    firststage.py          # BM25 top-100, cached
    eval_beir.py           # rerank + pytrec_eval over the BEIR subset
    analysis.py            # builds E1 table, E2 scatter, E3/E4 curves, E6 dynamics
  results/                 # CSVs (seed-level) + figures
  scripts/                 # run_all.sh (single-GPU end-to-end)
  env/                     # requirements.txt / environment.yml, versions pinned
```

**Primary deliverable:** `README.md` leading with (1) the E1 objective×dataset nDCG@10 table (mean±std, CE reference column) and (2) the E2 gradient-variance-vs-nDCG plot. **Secondary deliverable:** the `objectives.py` single-interface implementation (signals understanding that these are one EBM estimator with different negative-phase treatments). **Tertiary:** trained checkpoints (demo-grade).

---

## 12. Reproducibility checklist

Pinned `requirements.txt`; fixed seeds; cached BM25 runs committed (ids only); `run_all.sh` reproduces all tables/figures on one GPU; per-figure CSV provenance; documented dataset versions (MS MARCO v1.1/v2.1; BEIR snapshot date); a one-command smoke test on `scifact` only.

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| CE beats everything (likely with hard negatives) | This is a *valid result*; lead with the variance explanation (E2) and show the random/large-pool regime (E3) where energy objectives differentiate. The project is designed to be informative either way. |
| Energy objectives unstable (exp blow-up in joint-Z/NCE) | Clamp `s−τ`; warm-start `τ_φ` to `log N`; raise N; the `e^{2Δ}` variance corollary predicts and explains instability — turn it into an E6 finding. |
| Unfair comparison artifacts | Identical backbone/data/steps/negatives; only the loss varies; report the controls explicitly. |
| Eval cost on large BEIR sets | Restrict to the small-corpus subset (§6.2); cache BM25; rerank only top-100. |
| Prior art overlap (energy reranking exists) | Position as the first *modern MCMC-free objective* comparison for text reranking with a variance-theory prediction; cite Bhattacharyya 2020 and Sander 2025 explicitly. |

---

## 14. Compute budget (single GPU, 16–24 GB)

- First stage (BM25 top-100, 8 small BEIR sets + MS MARCO dev): minutes–1 hr, CPU-ok.
- Training one objective×scheme×seed (MiniLM-L6, ~200k–500k pairs, 1–2 epochs, fp16): ~1–4 hrs.
- Full grid (4 objectives × 2 schemes × 3 seeds = 24 runs): ~1–4 GPU-days; trim by reducing seeds/schemes for the headline, expand for the appendix.
- Eval (rerank top-100 across subset per checkpoint): minutes per checkpoint.

---

## 15. References (citation-complete, annotated)

**Energy-based estimation (the objectives)**
- Sander, Roulet, Liu, Blondel. *Joint Learning of Energy-Based Models and their Partition Function.* ICML 2025. arXiv:**2501.18528**. — The centerpiece joint-Z objective (§5.3).
- Gutmann, Hyvärinen. *Noise-Contrastive Estimation.* AISTATS 2010 (JMLR 2012). — NCE with learned normalizer (§5.2).
- Bhattacharyya et al. *Energy-Based Reranking: Improving Neural Machine Translation Using Energy-Based Models.* arXiv:**2009.13267** (2020). — Prior art; the margin energy reranking objective (§5.4).
- Schröder et al. *Energy Discrepancies: A Score-Independent Loss for Energy-Based Models* (NeurIPS 2023) / *Training Discrete EBMs with Energy Discrepancy* arXiv:**2307.07595**. — Optional stretch objective (§5.5).
- LeCun, Chopra, Hadsell, Ranzato, Huang. *A Tutorial on Energy-Based Learning.* 2006. — Foundational EBM framing.
- Grathwohl et al. *Your Classifier is Secretly an Energy-Based Model (JEM).* ICLR 2020. arXiv:**1912.03263**. — Classifier-as-EBM precedent for the reframing.

**Rerankers / retrieval architecture**
- Nogueira, Cho. *Passage Re-ranking with BERT.* arXiv:**1901.04085** (2019). — The canonical BERT cross-encoder reranker (baseline architecture, §4).
- Reimers, Gurevych. *Sentence-BERT.* EMNLP 2019. arXiv:**1908.10084**. — `sentence-transformers` / cross-encoder tooling.
- Karpukhin et al. *Dense Passage Retrieval (DPR).* EMNLP 2020. arXiv:**2004.04906**. — In-batch negatives; softmax-CE contrastive training (§5.1).
- Xiong et al. *Approximate Nearest Neighbor Negative Contrastive Learning (ANCE).* ICLR 2021. arXiv:**2007.00808**. — Hard-negative mining (§9).
- Khattab, Zaharia. *ColBERT.* SIGIR 2020. arXiv:**2004.12832**. — Late-interaction context (related work).
- Formal et al. *SPLADE.* SIGIR 2021. arXiv:**2107.05720** (v2: **2109.10086**). — Learned sparse context (related work).
- Robertson, Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* 2009. — First-stage BM25 (§6.3).
- Cormack, Clarke, Buettcher. *Reciprocal Rank Fusion.* SIGIR 2009. — Hybrid fusion context.

**Datasets / evaluation**
- Thakur, Reimers, Rücklé, Srivastava, Gurevych. *BEIR: A Heterogeneous Benchmark for Zero-shot IR.* NeurIPS 2021 Datasets. arXiv:**2104.08663**. — Evaluation suite + nDCG@10 protocol (§6.2, §7).
- Nguyen et al. *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset.* arXiv:**1611.09268** (2016). — Training data (§6.1).
- Van Gysel, de Rijke. *pytrec_eval.* SIGIR 2018. — Metric computation (§10).
- Lin et al. *Pyserini.* SIGIR 2021 *(verify)*. — Reproducible BM25 first stage (§6.3).

**Theory hook (variance / χ²)**
- (From this project's parent thesis) the result that the negative-phase importance-weight variance equals `χ²(p_θ‖q_ref)` at the optimum, amplified by `e^{2Δ}` under normalizer under-estimation — used to predict E2 and explain E6. See the companion proofs document `proofs_lemma0_TA_TC.md`; primary external anchor is Sander et al. 2025 above. Background: standard importance-sampling-variance ↔ χ² relation (textbook Monte Carlo).

---

## 16. Glossary (so no external lookup is needed)

- **Reranker:** model that scores (query, document) relevance to reorder first-stage candidates.
- **Cross-encoder:** transformer that encodes query and document *jointly* and outputs one relevance score; accurate but not precomputable (run at query time on a candidate shortlist).
- **Bi-encoder:** encodes query and document separately into vectors compared by dot/cosine; precomputable, used for first-stage retrieval.
- **First stage:** fast retriever (BM25 and/or dense) returning ~100 candidates.
- **BM25:** classic sparse lexical ranking function (TF-IDF-like), no training, inverted-index efficient.
- **Energy / EBM:** model assigning a scalar energy (lower = better); probability `∝ exp(−energy)` (Gibbs–Boltzmann).
- **Partition function `Z(q)`:** normalizer summing `exp(score)` over all documents; intractable at corpus scale.
- **Negative phase:** the term in the MLE gradient requiring `Z(q)` / model-distribution expectation; the source of all difficulty.
- **NCE:** trains an unnormalized model by classifying data vs noise, learning the normalizer as a parameter.
- **Joint partition-function estimator:** learns the score model and a network `τ(q)≈log Z(q)` jointly, MCMC-free (Sander et al. 2025).
- **χ² divergence:** `Σ q (p/q − 1)²`; here it controls the variance of the negative-phase estimator.
- **nDCG@10:** normalized discounted cumulative gain at rank 10; standard IR ranking-quality metric.
- **MRR:** mean reciprocal rank of the first relevant result.
- **BEIR:** zero-shot IR benchmark suite (many domains).
- **MS MARCO:** large passage-ranking dataset used to train rerankers.
- **Hard negatives:** plausible-but-wrong documents (e.g. BM25 top hits that aren't relevant); make training informative.
