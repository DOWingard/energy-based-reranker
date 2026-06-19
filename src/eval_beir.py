"""Rerank first-stage candidates with the trained model and compute IR metrics.

pytrec_eval is the canonical ruler: measures are requested with dotted names
(``ndcg_cut.10``) and read back with underscored keys (``ndcg_cut_10``); results
are macro-averaged over queries.
"""

from __future__ import annotations

import os

import pytrec_eval
import torch

from src.firststage import _doc_text
from src.model import encode_pair


def _measure_names(k_values: list[int]) -> set[str]:
    measures = {"recip_rank"}
    for k in k_values:
        measures.add(f"ndcg_cut.{k}")
        measures.add(f"recall.{k}")
    return measures


def score_candidates(model, tokenizer, queries: dict[str, str], corpus: dict[str, dict],
                     candidates: dict[str, list[str]], max_len: int = 256,
                     batch_size: int = 32) -> dict[str, dict[str, float]]:
    """Return run: query_id -> {doc_id -> reranker_score} over the candidates only."""
    model.eval()
    run: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for qid, doc_ids in candidates.items():
            if not doc_ids:
                run[qid] = {}
                continue
            query = queries[qid]
            scores: dict[str, float] = {}
            for start in range(0, len(doc_ids), batch_size):
                chunk = doc_ids[start:start + batch_size]
                docs = [_doc_text(corpus[d]) for d in chunk]
                enc = encode_pair(tokenizer, [query] * len(chunk), docs, max_len)
                out = model.score(**enc)
                for d, s in zip(chunk, out.tolist()):
                    scores[d] = float(s)
            run[qid] = scores
    return run


def compute_metrics(qrels: dict[str, dict[str, int]], run: dict[str, dict[str, float]],
                    k_values: list[int]) -> dict[str, float]:
    """Macro-average nDCG / MRR / Recall over queries via pytrec_eval."""
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, _measure_names(k_values))
    per_query = evaluator.evaluate(run)

    out_keys = {"recip_rank"}
    for k in k_values:
        out_keys.add(f"ndcg_cut_{k}")
        out_keys.add(f"recall_{k}")

    n = len(per_query)
    averaged: dict[str, float] = {}
    for key in out_keys:
        total = sum(q_metrics.get(key, 0.0) for q_metrics in per_query.values())
        averaged[key] = total / n if n else 0.0
    return averaged


def evaluate_dataset(model, tokenizer, dataset: str, cfg) -> dict[str, float]:
    """Rerank one BEIR dataset's cached candidates and score it. Network path."""
    from beir.datasets.data_loader import GenericDataLoader

    from src.firststage import ensure_bm25_cache

    data_dir = os.path.join(cfg.eval.bm25_cache_dir, "beir", dataset)
    corpus, queries, qrels = GenericDataLoader(data_folder=data_dir).load(split="test")
    candidates = ensure_bm25_cache(dataset, "test", cfg.eval.bm25_cache_dir)
    run = score_candidates(model, tokenizer, queries, corpus, candidates,
                           max_len=cfg.model.max_len, batch_size=cfg.optim.batch_size)
    return compute_metrics(qrels, run, list(cfg.eval.k_values))


def evaluate_subset(model, tokenizer, cfg) -> dict[str, dict[str, float]]:
    """Per-dataset metrics plus the macro mean over the configured BEIR subset."""
    per_dataset: dict[str, dict[str, float]] = {}
    for dataset in cfg.eval.beir_datasets:
        per_dataset[dataset] = evaluate_dataset(model, tokenizer, dataset, cfg)

    macro: dict[str, float] = {}
    if per_dataset:
        keys = next(iter(per_dataset.values())).keys()
        for key in keys:
            macro[key] = sum(d[key] for d in per_dataset.values()) / len(per_dataset)
    per_dataset["macro"] = macro
    return per_dataset
