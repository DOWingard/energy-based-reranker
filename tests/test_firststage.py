"""Tests for the BM25 first stage and its cache. CPU, tiny corpus/queries."""

import json
import os

import pytest

from src.firststage import (
    bm25_topk,
    build_bm25,
    cache_run,
    ensure_bm25_cache,
    load_run,
)


@pytest.mark.cpu
def test_topk_returns_k_or_corpus_size(tiny_corpus, tiny_queries):
    retriever, order = build_bm25(tiny_corpus)
    run = bm25_topk(retriever, order, tiny_queries, k=100)
    for qid, ranked in run.items():
        # corpus has 6 docs, so min(k, 6) == 6 results, descending score.
        assert len(ranked) == len(tiny_corpus)
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.cpu
def test_topk_respects_small_k(tiny_corpus, tiny_queries):
    retriever, order = build_bm25(tiny_corpus)
    run = bm25_topk(retriever, order, tiny_queries, k=2)
    for ranked in run.values():
        assert len(ranked) == 2


@pytest.mark.cpu
def test_index_to_id_mapping(tiny_corpus, tiny_queries):
    retriever, order = build_bm25(tiny_corpus)
    run = bm25_topk(retriever, order, {"q2": tiny_queries["q2"]}, k=6)
    ranked = run["q2"]  # "quantum physics"
    doc_ids = [d for d, _ in ranked]
    # results must be corpus doc_ids (strings like 'd3'), never raw int indices.
    assert all(isinstance(d, str) and d in tiny_corpus for d in doc_ids)
    # the lexical match for "quantum physics" is d3 / d6; the top hit is one of them.
    assert doc_ids[0] in {"d3", "d6"}


@pytest.mark.cpu
def test_cache_roundtrip(tmp_path):
    run = {
        "q1": [("d3", 4.2), ("d1", 1.1)],
        "q2": [("d6", 5.0)],
    }
    path = os.path.join(str(tmp_path), "run.jsonl")
    cache_run(run, path)
    loaded = load_run(path)
    assert loaded == {"q1": ["d3", "d1"], "q2": ["d6"]}
    # file is JSONL; each row carries ids (and may carry scores).
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert {r["query_id"] for r in rows} == {"q1", "q2"}
    assert rows[0]["doc_ids"] == ["d3", "d1"]


@pytest.mark.cpu
def test_ensure_cache_idempotent(tmp_path, tiny_corpus, tiny_queries, monkeypatch):
    import src.firststage as fs

    calls = {"n": 0}
    real_build = fs.build_bm25

    def counting_build(corpus, **kw):
        calls["n"] += 1
        return real_build(corpus, **kw)

    monkeypatch.setattr(fs, "build_bm25", counting_build)

    cache_dir = str(tmp_path)
    first = ensure_bm25_cache(
        "toy", "test", cache_dir, corpus=tiny_corpus, queries=tiny_queries, k=5
    )
    second = ensure_bm25_cache(
        "toy", "test", cache_dir, corpus=tiny_corpus, queries=tiny_queries, k=5
    )
    assert first == second
    # second call must hit the cache file, not rebuild the index.
    assert calls["n"] == 1


@pytest.mark.cpu
def test_ensure_cache_writes_expected_path(tmp_path, tiny_corpus, tiny_queries):
    cache_dir = str(tmp_path)
    ensure_bm25_cache("toy", "test", cache_dir, corpus=tiny_corpus, queries=tiny_queries, k=5)
    expected = os.path.join(cache_dir, "toy__test.jsonl")
    assert os.path.exists(expected)
