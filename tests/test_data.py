"""Tests for MS MARCO store, negative sampling, and collate. CPU, synthetic
in-memory store; never downloads real data (from_hf is exercised only behind the
integration marker or via a mocked downloader).
"""

import math

import pytest
import torch

from src.data import MarcoStore, NegativeSampler, collate, make_dataloader


def _synthetic_store():
    queries = {1: "cats on the mat", 2: "quantum physics", 3: "red mat sat"}
    # 12 passages so the random pool is comfortably larger than N.
    passages = {pid: f"passage text number {pid} word{pid % 5}" for pid in range(100, 112)}
    relations = {
        1: {"pos": [100], "neg": {"bm25": [101, 102, 103, 104], "dense": [105, 106]}},
        2: {"pos": [107], "neg": {"bm25": [108, 109, 110], "dense": [100, 101]}},
        3: {"pos": [111], "neg": {"bm25": [100, 105, 106, 108, 109], "dense": [102]}},
    }
    return MarcoStore(queries=queries, passages=passages, relations=relations)


@pytest.fixture
def store():
    return _synthetic_store()


@pytest.fixture
def pool(store):
    return list(store.passages.keys())


@pytest.mark.cpu
def test_store_text_lookup(store):
    assert store.query_text(1) == "cats on the mat"
    assert store.passage_text(100).startswith("passage text number 100")
    assert set(store.qids()) == {1, 2, 3}


@pytest.mark.cpu
def test_sampler_returns_n_negatives(store, pool):
    sampler = NegativeSampler(store, scheme="bm25_hard", n=3, seed=0, pool_pids=pool)
    pos_pid, neg_pids, log_qref = sampler.sample(1)
    assert len(neg_pids) == 3
    assert len(set(neg_pids)) == 3           # distinct
    assert pos_pid not in neg_pids           # positive never leaks into negatives
    assert pos_pid in store.relations[1]["pos"]


@pytest.mark.cpu
def test_sampler_random_excludes_positive(store, pool):
    sampler = NegativeSampler(store, scheme="random", n=5, seed=1, pool_pids=pool)
    for qid in store.qids():
        pos_pid, neg_pids, _ = sampler.sample(qid)
        assert pos_pid not in neg_pids
        assert len(set(neg_pids)) == 5


@pytest.mark.cpu
def test_sampler_determinism(store, pool):
    a = NegativeSampler(store, scheme="bm25_hard", n=3, seed=7, pool_pids=pool)
    b = NegativeSampler(store, scheme="bm25_hard", n=3, seed=7, pool_pids=pool)
    assert a.sample(1)[1] == b.sample(1)[1]
    c = NegativeSampler(store, scheme="bm25_hard", n=3, seed=8, pool_pids=pool)
    # different seed should (very likely) differ across the three queries
    same = all(a.sample(q)[1] == c.sample(q)[1] for q in store.qids())
    assert not same


@pytest.mark.cpu
def test_qref_uniform_random_scheme(store, pool):
    n = 4
    sampler = NegativeSampler(store, scheme="random", n=n, seed=0, pool_pids=pool)
    _, _, log_qref = sampler.sample(1)
    assert log_qref.shape == (1 + n,)
    expected = math.log(1.0 / len(pool))
    assert torch.allclose(log_qref, torch.full((1 + n,), expected, dtype=log_qref.dtype), atol=1e-9)


@pytest.mark.cpu
def test_qref_bm25_scheme_normalized(store, pool):
    n = 3
    sampler = NegativeSampler(store, scheme="bm25_hard", n=n, seed=0, pool_pids=pool)
    _, _, log_qref = sampler.sample(1)
    # exp(log_qref) over the sampled support (pos + negs) sums to 1.
    total = torch.exp(log_qref).sum().item()
    assert total == pytest.approx(1.0, abs=1e-9)


@pytest.mark.cpu
def test_collate_shapes(store, tiny_tokenizer):
    sampler = NegativeSampler(store, scheme="bm25_hard", n=3, seed=0, pool_pids=list(store.passages))
    rows = [sampler.sample(q) for q in store.qids()]
    batch_rows = [
        (store.query_text(q), store.passage_text(pos), [store.passage_text(p) for p in negs], lq)
        for q, (pos, negs, lq) in zip(store.qids(), rows)
    ]
    out = collate(batch_rows, tiny_tokenizer, max_len=16)
    B, N = 3, 3
    assert out["pos_enc"]["input_ids"].shape[0] == B
    assert out["neg_enc"]["input_ids"].shape[0] == B * N
    assert out["log_qref_pos"].shape == (B,)
    assert out["log_qref_neg"].shape == (B, N)


@pytest.mark.cpu
def test_collate_emits_query_only_encoding(store, tiny_tokenizer):
    # The aux objectives (nce/joint_z) read a query-only encoding via train_step's
    # batch["q_enc"]; collate must build it (one row per query, single-text, not a
    # pair) so the aux head can run on the pod. Without this the aux stays None and
    # the loss raises. q_enc rows align with the positives (same query order).
    sampler = NegativeSampler(store, scheme="bm25_hard", n=3, seed=0, pool_pids=list(store.passages))
    rows = [sampler.sample(q) for q in store.qids()]
    batch_rows = [
        (store.query_text(q), store.passage_text(pos), [store.passage_text(p) for p in negs], lq)
        for q, (pos, negs, lq) in zip(store.qids(), rows)
    ]
    out = collate(batch_rows, tiny_tokenizer, max_len=16)
    B = len(store.qids())
    assert "q_enc" in out
    assert out["q_enc"]["input_ids"].shape[0] == B
    assert "attention_mask" in out["q_enc"]
    # query-only encoding has no doc segment: every token_type_id is 0 (if present).
    if "token_type_ids" in out["q_enc"]:
        assert int(out["q_enc"]["token_type_ids"].sum().item()) == 0


@pytest.mark.cpu
def test_collate_alignment(store, tiny_tokenizer):
    # Marker test: positives are the long docs, and each row's negatives carry a
    # distinct per-row token-length signature (row 0 short, row 1 long). A
    # row-major flatten preserves both; any cross-row or column-major flatten
    # scrambles the per-row signature and fails.
    rows = [
        ("query one", "the cat sat on the mat warm red blue",
         ["red", "mat", "dog"], torch.zeros(4)),
        ("query two", "quantum physics mechanics hard fast slow big small",
         ["red warm mat sat", "cat dog red mat", "dog cat warm red"], torch.zeros(4)),
    ]
    out = collate(rows, tiny_tokenizer, max_len=24)
    B, N = 2, 3
    pos_lens = out["pos_enc"]["attention_mask"].sum(dim=1)             # (B,)
    neg_lens = out["neg_enc"]["attention_mask"].sum(dim=1).view(B, N)  # (B, N)
    # positive longer than every negative in its row
    for b in range(B):
        assert (pos_lens[b] > neg_lens[b]).all()
    # row 1's negatives (multi-token) are all longer than row 0's (single-token):
    # this pins the per-row grouping after reshape.
    assert (neg_lens[1].min() > neg_lens[0].max())


@pytest.mark.cpu
def test_make_dataloader_yields_batches(store, tiny_tokenizer):
    sampler = NegativeSampler(store, scheme="bm25_hard", n=2, seed=0, pool_pids=list(store.passages))
    loader = make_dataloader(store, sampler, tiny_tokenizer, batch_size=2, max_len=16, n_negatives=2)
    batches = list(loader)
    assert len(batches) >= 1
    first = batches[0]
    assert first["pos_enc"]["input_ids"].shape[0] <= 2


@pytest.mark.cpu
def test_from_hf_mocked(monkeypatch, tmp_path):
    """from_hf must not hit the network; mock the downloader and dataset loader."""
    import gzip
    import json

    import src.data as data_mod

    # Fake hard-negatives gz file with the verified {qid,pos,neg} schema.
    gz_path = tmp_path / "hn.jsonl.gz"
    rows = [
        {"qid": 1, "pos": [100], "neg": {"bm25": [101, 102]}},
        {"qid": 2, "pos": [103], "neg": {"bm25": [104, 105]}},
    ]
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    monkeypatch.setattr(data_mod, "hf_hub_download", lambda **kw: str(gz_path))

    class _FakeDS:
        def __init__(self, mapping):
            self._m = mapping

        def __iter__(self):
            return iter(self._m)

    def fake_load_dataset(repo, subset, **kw):
        if subset == "corpus":
            return _FakeDS([{"passage_id": str(p), "passage": f"text {p}"} for p in range(100, 106)])
        return _FakeDS([{"query_id": str(q), "query": f"query {q}"} for q in (1, 2)])

    monkeypatch.setattr(data_mod, "load_dataset", fake_load_dataset)

    s = MarcoStore.from_hf(train_queries=2, seed=0, cache_dir=str(tmp_path))
    assert set(s.qids()) == {1, 2}
    assert s.passage_text(100) == "text 100"     # int->str join handled
    assert s.query_text(1) == "query 1"


@pytest.mark.cpu
def test_from_hf_caches_store(monkeypatch, tmp_path):
    """A second from_hf with the same (train_queries, seed) loads from disk and
    does not re-stream: the corpus/queries scan is the per-run bottleneck, so it
    must run once per key. The cached store is identical to the freshly built one.
    """
    import gzip
    import json

    import src.data as data_mod

    gz_path = tmp_path / "hn.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        for r in [{"qid": 1, "pos": [100], "neg": {"bm25": [101, 102]}},
                  {"qid": 2, "pos": [103], "neg": {"bm25": [104, 105]}}]:
            f.write(json.dumps(r) + "\n")
    monkeypatch.setattr(data_mod, "hf_hub_download", lambda **kw: str(gz_path))

    calls = {"n": 0}

    class _FakeDS:
        def __init__(self, mapping):
            self._m = mapping

        def __iter__(self):
            return iter(self._m)

    def fake_load_dataset(repo, subset, **kw):
        calls["n"] += 1
        if subset == "corpus":
            return _FakeDS([{"passage_id": str(p), "passage": f"text {p}"} for p in range(100, 106)])
        return _FakeDS([{"query_id": str(q), "query": f"query {q}"} for q in (1, 2)])

    monkeypatch.setattr(data_mod, "load_dataset", fake_load_dataset)

    s1 = MarcoStore.from_hf(train_queries=2, seed=0, cache_dir=str(tmp_path))
    first_calls = calls["n"]
    assert first_calls > 0                       # built fresh: loaders ran

    s2 = MarcoStore.from_hf(train_queries=2, seed=0, cache_dir=str(tmp_path))
    assert calls["n"] == first_calls             # cache hit: loaders did NOT run again
    # identical content
    assert s2.relations == s1.relations
    assert s2.queries == s1.queries
    assert s2.passages == s1.passages

    # a different key must NOT hit the first key's cache (re-streams).
    MarcoStore.from_hf(train_queries=1, seed=0, cache_dir=str(tmp_path))
    assert calls["n"] > first_calls
