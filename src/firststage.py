"""BM25 first stage: build an index over a corpus and cache top-k candidate
doc-ids per query.

bm25s returns positional indices into the indexed corpus, not doc-ids, so an
explicit id-order map is kept and applied on retrieval.
"""

from __future__ import annotations

import json
import os

import bm25s


def _doc_text(doc: dict) -> str:
    title = doc.get("title", "") or ""
    text = doc.get("text", "") or ""
    return (title + " " + text).strip()


def build_bm25(corpus: dict[str, dict], stopwords: str = "en"):
    """Index the corpus; return (retriever, doc_id_order).

    ``doc_id_order[i]`` is the doc-id of positional index ``i`` in the index.
    """
    doc_id_order = list(corpus.keys())
    texts = [_doc_text(corpus[d]) for d in doc_id_order]
    tokens = bm25s.tokenize(texts, stopwords=stopwords, show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    return retriever, doc_id_order


def bm25_topk(retriever, doc_id_order: list[str], queries: dict[str, str],
              k: int = 100, stopwords: str = "en") -> dict[str, list[tuple[str, float]]]:
    """Return query_id -> [(doc_id, score), ...] top-k, mapping indices to ids."""
    qids = list(queries.keys())
    q_texts = [queries[q] for q in qids]
    eff_k = min(k, len(doc_id_order))
    q_tokens = bm25s.tokenize(q_texts, stopwords=stopwords, show_progress=False)
    results, scores = retriever.retrieve(q_tokens, k=eff_k, show_progress=False)

    run: dict[str, list[tuple[str, float]]] = {}
    for row, qid in enumerate(qids):
        ranked = []
        for col in range(eff_k):
            idx = int(results[row, col])
            ranked.append((doc_id_order[idx], float(scores[row, col])))
        run[qid] = ranked
    return run


def cache_run(run: dict[str, list[tuple[str, float]]], path: str) -> None:
    """Write a run to JSONL: one row per query with doc_ids (and scores)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, ranked in run.items():
            row = {
                "query_id": qid,
                "doc_ids": [d for d, _ in ranked],
                "scores": [s for _, s in ranked],
            }
            f.write(json.dumps(row) + "\n")


def load_run(path: str) -> dict[str, list[str]]:
    """Load a cached run, returning query_id -> [doc_id, ...] (ids only)."""
    run: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            run[row["query_id"]] = list(row["doc_ids"])
    return run


def ensure_bm25_cache(dataset: str, split: str, cache_dir: str,
                      corpus: dict[str, dict] | None = None,
                      queries: dict[str, str] | None = None,
                      k: int = 100) -> dict[str, list[str]]:
    """Build + cache the BM25 top-k run if missing, else load it.

    ``corpus``/``queries`` may be supplied directly (hermetic path); when both
    are None the BEIR dataset is downloaded and loaded.
    """
    path = os.path.join(cache_dir, f"{dataset}__{split}.jsonl")
    if os.path.exists(path):
        return load_run(path)

    if corpus is None or queries is None:
        corpus, queries = _load_beir(dataset, split, cache_dir)

    retriever, order = build_bm25(corpus)
    run = bm25_topk(retriever, order, queries, k=k)
    cache_run(run, path)
    return load_run(path)


def _load_beir(dataset: str, split: str, cache_dir: str):
    """Download + load a BEIR dataset. Network path; not exercised in tests."""
    from beir.datasets.data_loader import GenericDataLoader
    from beir.util import download_and_unzip

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    data_dir = download_and_unzip(url, cache_dir)
    corpus, queries, _ = GenericDataLoader(data_folder=data_dir).load(split=split)
    return corpus, queries
