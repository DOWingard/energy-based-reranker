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


def _model_device(model):
    """Device of the model's parameters, or None for a stub with no parameters."""
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return None


def score_candidates(model, tokenizer, queries: dict[str, str], corpus: dict[str, dict],
                     candidates: dict[str, list[str]], max_len: int = 256,
                     batch_size: int = 32) -> dict[str, dict[str, float]]:
    """Return run: query_id -> {doc_id -> reranker_score} over the candidates only."""
    model.eval()
    device = _model_device(model)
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
                if device is not None:
                    enc = {k: v.to(device) for k, v in enc.items()}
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
    """Rerank one BEIR dataset's cached candidates and score it. Network path.

    Loads the BEIR corpus/queries/qrels once and feeds the corpus/queries into
    the BM25 cache builder so the candidate set is computed over exactly the same
    text that is reranked (no separate download path that could drift).
    """
    from beir.datasets.data_loader import GenericDataLoader
    from beir.util import download_and_unzip

    from src.firststage import ensure_bm25_cache

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    data_dir = download_and_unzip(url, cfg.eval.bm25_cache_dir)
    corpus, queries, qrels = GenericDataLoader(data_folder=data_dir).load(split="test")
    candidates = ensure_bm25_cache(dataset, "test", cfg.eval.bm25_cache_dir,
                                   corpus=corpus, queries=queries)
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


def load_model_for_eval(ckpt_path: str, cfg):
    """Rebuild the model from cfg and load a training checkpoint's weights.

    Returns (model, tokenizer) with the model on GPU when available, in eval mode.
    """
    from src.model import CrossEncoderEBM, build_tokenizer

    model = CrossEncoderEBM(cfg.model.backbone, cfg.model.max_len, aux_head=cfg.model.aux_head)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    tokenizer = build_tokenizer(cfg.model.backbone)
    return model, tokenizer


def write_beir_json(per_dataset: dict[str, dict[str, float]], out_dir: str) -> dict:
    """Write ``<out_dir>/beir.json`` to the contract and return what was written.

    Shape: {"macro_ndcg10": float, "per_dataset": {name: ndcg10}}. The pod entry
    script lifts these into metrics.json; the autoresearch loop reads macro_ndcg10.
    """
    import json

    per_ndcg10 = {
        name: metrics.get("ndcg_cut_10", 0.0)
        for name, metrics in per_dataset.items()
        if name != "macro"
    }
    macro_ndcg10 = per_dataset.get("macro", {}).get("ndcg_cut_10", 0.0)
    payload = {"macro_ndcg10": macro_ndcg10, "per_dataset": per_ndcg10}

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "beir.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main(config_path: str, ckpt_path: str, out_dir: str) -> dict:
    """CLI entry: load cfg + checkpoint, rerank the BEIR subset, write beir.json."""
    from src.config import load_config, validate_config

    cfg = load_config(config_path)
    validate_config(cfg)
    model, tokenizer = load_model_for_eval(ckpt_path, cfg)
    per_dataset = evaluate_subset(model, tokenizer, cfg)
    payload = write_beir_json(per_dataset, out_dir)
    print(f"eval done: macro_ndcg10={payload['macro_ndcg10']} per_dataset={payload['per_dataset']}")
    return payload


def _cli(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="src.eval_beir",
                                     description="Rerank BEIR candidates and score nDCG@10.")
    parser.add_argument("--config", required=True, help="path to the run config YAML")
    parser.add_argument("--ckpt", required=True, help="path to the training checkpoint (best.pt)")
    parser.add_argument("--out", required=True, help="output dir for beir.json")
    args = parser.parse_args(argv)
    main(args.config, args.ckpt, args.out)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_cli())
