"""Tests for reranking + metric computation. CPU, tiny fixtures + a stub scorer
with hand-set scores. pytrec_eval is the ruler; its loaders are never called.
"""

import math

import pytest
import torch

from src.eval_beir import compute_metrics, score_candidates


class _StubModel:
    """Returns a fixed score per (query, doc) from a lookup table."""

    def __init__(self, table):
        self._table = table  # {(qid, doc_id): score} keyed by encode order

    def eval(self):
        return self  # no-op stand-in for nn.Module.eval()

    def score(self, input_ids, attention_mask, token_type_ids=None):
        # The harness encodes candidates in a known order; the stub reads the
        # scores threaded through input_ids[:, 0] as integer keys.
        keys = input_ids[:, 0].tolist()
        return torch.tensor([self._table[int(k)] for k in keys], dtype=torch.double)


# ----------------------------- metrics -----------------------------

@pytest.mark.cpu
def test_ndcg10_hand_example():
    # Two relevant docs (grade 1) ranked at positions 1 and 3 of 5.
    # trec_eval linear-gain nDCG: DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5;
    # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.63092975... ; nDCG = 0.9197207891...
    qrels = {"q": {"dR1": 1, "dR2": 1}}
    run = {"q": {"dR1": 5.0, "dX": 4.0, "dR2": 3.0, "dY": 2.0, "dZ": 1.0}}
    metrics = compute_metrics(qrels, run, k_values=[10, 100])
    dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected = dcg / idcg
    assert metrics["ndcg_cut_10"] == pytest.approx(expected, abs=1e-9)


@pytest.mark.cpu
def test_ndcg10_cutoff_is_exactly_ten():
    # A relevant doc at rank 11 must NOT count toward nDCG@10 (guards @9/@11).
    run = {"q": {f"d{i}": float(20 - i) for i in range(12)}}  # d0 best ... d11 worst
    qrels = {"q": {"d0": 1, "d10": 1}}                        # relevant at ranks 1 and 11
    metrics = compute_metrics(qrels, run, k_values=[10])
    # value computed from pytrec_eval's @10 (rank-11 doc excluded).
    assert metrics["ndcg_cut_10"] == pytest.approx(0.6131471927654584, abs=1e-9)


@pytest.mark.cpu
def test_metric_keys_underscored():
    qrels = {"q": {"dR1": 1}}
    run = {"q": {"dR1": 2.0, "dX": 1.0}}
    metrics = compute_metrics(qrels, run, k_values=[10, 100])
    assert "ndcg_cut_10" in metrics       # underscored output, not "ndcg_cut.10"
    assert "ndcg_cut.10" not in metrics
    assert "recall_100" in metrics
    assert "recip_rank" in metrics


@pytest.mark.cpu
def test_metrics_match_pytrec_reference():
    import pytrec_eval

    qrels = {"q1": {"a": 1, "b": 1}, "q2": {"c": 1}}
    run = {
        "q1": {"a": 3.0, "z": 2.0, "b": 1.0},
        "q2": {"c": 5.0, "w": 1.0},
    }
    metrics = compute_metrics(qrels, run, k_values=[10, 100])
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    per_q = ev.evaluate(run)
    ref = (per_q["q1"]["ndcg_cut_10"] + per_q["q2"]["ndcg_cut_10"]) / 2.0
    assert metrics["ndcg_cut_10"] == pytest.approx(ref, abs=1e-12)


@pytest.mark.cpu
def test_perfect_ranking_ndcg_1():
    qrels = {"q": {"a": 1, "b": 1}}
    run = {"q": {"a": 9.0, "b": 8.0, "c": 1.0}}
    metrics = compute_metrics(qrels, run, k_values=[10])
    assert metrics["ndcg_cut_10"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.cpu
def test_recall100_counts():
    # 3 relevant total, 2 of them inside the run -> recall_100 = 2/3.
    qrels = {"q": {"a": 1, "b": 1, "c": 1}}
    run = {"q": {"a": 3.0, "b": 2.0, "x": 1.0}}
    metrics = compute_metrics(qrels, run, k_values=[100])
    assert metrics["recall_100"] == pytest.approx(2.0 / 3.0, abs=1e-9)


# --------------------------- scoring ---------------------------

@pytest.mark.cpu
def test_score_candidates_only_candidates(tiny_corpus, tiny_queries, tiny_tokenizer, monkeypatch):
    import src.eval_beir as eb

    # candidates: q1 -> [d1, d3]; q2 -> [d6]. The run must contain exactly these.
    candidates = {"q1": ["d1", "d3"], "q2": ["d6"]}

    # Stub encode_pair to thread a stable integer key (the doc index) so the stub
    # model can return deterministic scores; never touch a real transformer.
    # score_candidates passes _doc_text(corpus[d]) to encode_pair, so the key map
    # is built over the doc *text* the harness actually produces.
    from src.firststage import _doc_text

    doc_key = {_doc_text(tiny_corpus[d]): i for i, d in enumerate(tiny_corpus)}

    def fake_encode_pair(tokenizer, queries, docs, max_len):
        keys = [doc_key[d] for d in docs]
        ids = torch.tensor([[k, 0, 0] for k in keys])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    monkeypatch.setattr(eb, "encode_pair", fake_encode_pair)
    table = {i: float(10 - i) for i in range(len(tiny_corpus))}
    model = _StubModel(table)

    run = score_candidates(model, tiny_tokenizer, tiny_queries, tiny_corpus, candidates,
                           max_len=16, batch_size=8)
    assert set(run.keys()) == {"q1", "q2"}
    assert set(run["q1"].keys()) == {"d1", "d3"}     # only candidates, nothing else
    assert set(run["q2"].keys()) == {"d6"}


@pytest.mark.cpu
def test_score_candidates_scores_are_model_outputs(tiny_corpus, tiny_queries, tiny_tokenizer, monkeypatch):
    import src.eval_beir as eb

    from src.firststage import _doc_text

    candidates = {"q1": ["d1", "d3", "d5"]}
    doc_key = {_doc_text(tiny_corpus[d]): i for i, d in enumerate(tiny_corpus)}
    idx = {d: i for i, d in enumerate(tiny_corpus)}

    def fake_encode_pair(tokenizer, queries, docs, max_len):
        keys = [doc_key[d] for d in docs]
        ids = torch.tensor([[k, 0, 0] for k in keys])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    monkeypatch.setattr(eb, "encode_pair", fake_encode_pair)
    table = {idx["d1"]: 1.0, idx["d3"]: 9.0, idx["d5"]: 5.0}
    model = _StubModel(table)
    run = score_candidates(model, tiny_tokenizer, tiny_queries, tiny_corpus, candidates,
                           max_len=16, batch_size=2)
    assert run["q1"]["d3"] == pytest.approx(9.0)
    assert run["q1"]["d1"] == pytest.approx(1.0)
    assert run["q1"]["d5"] == pytest.approx(5.0)
