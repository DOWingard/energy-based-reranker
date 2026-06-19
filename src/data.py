"""MS MARCO loading, negative sampling under two schemes, and collate.

Tests use a synthetic in-memory store; ``from_hf`` (the real network path) joins
the IDs-only hard-negatives file against the companion text dataset and is
exercised only behind an integration marker or with mocked loaders.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import random
from dataclasses import dataclass
from typing import Iterable

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download


_HARD_NEG_REPO = "sentence-transformers/msmarco-hard-negatives"
_HARD_NEG_FILE = "msmarco-hard-negatives.jsonl.gz"
_TEXT_REPO = "sentence-transformers/msmarco"


class MarcoStore:
    """Holds query text, passage text, and per-query positive/negative relations."""

    def __init__(self, queries: dict, passages: dict, relations: dict):
        self.queries = queries        # qid(int) -> query text
        self.passages = passages      # pid(int) -> passage text
        self.relations = relations    # qid -> {"pos": [pid], "neg": {system: [pid]}}

    def query_text(self, qid: int) -> str:
        return self.queries[qid]

    def passage_text(self, pid: int) -> str:
        return self.passages[pid]

    def qids(self) -> list[int]:
        return list(self.relations.keys())

    def _state(self) -> dict:
        return {"queries": self.queries, "passages": self.passages, "relations": self.relations}

    @classmethod
    def _from_state(cls, state: dict) -> "MarcoStore":
        return cls(queries=state["queries"], passages=state["passages"],
                   relations=state["relations"])

    @classmethod
    def from_hf(cls, train_queries: int, seed: int, cache_dir: str) -> "MarcoStore":
        """Load and join the hard-negatives file with the companion text dataset.

        IDs in the negatives file are int; the text dataset exposes str, so the
        join casts on lookup. Deterministic subset by seeded shuffle of qids.

        The fully built store is cached to disk keyed by (train_queries, seed):
        the corpus/queries streaming scan is the per-run bottleneck, so a second
        run with the same key loads the store instead of re-streaming.
        """
        store_path = os.path.join(cache_dir, f"marco_store_q{train_queries}_s{seed}.pkl")
        if os.path.exists(store_path):
            with open(store_path, "rb") as f:
                return cls._from_state(pickle.load(f))

        gz = hf_hub_download(
            repo_id=_HARD_NEG_REPO, filename=_HARD_NEG_FILE, repo_type="dataset",
            cache_dir=cache_dir,
        )
        # ~38% of qids in this file carry an empty "pos" list, and a few have a
        # too-thin bm25 list; both are unusable for sampling, so drop them before
        # subsetting (otherwise the seeded subset includes dead queries that crash
        # the sampler). Keep only qids with a positive and a non-empty bm25 list.
        relations: dict[int, dict] = {}
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                pos = [int(p) for p in row.get("pos", [])]
                neg = {sys: [int(p) for p in pids] for sys, pids in row.get("neg", {}).items()}
                if not pos or not neg.get("bm25"):
                    continue
                relations[int(row["qid"])] = {"pos": pos, "neg": neg}

        rng = random.Random(seed)
        all_qids = sorted(relations.keys())
        rng.shuffle(all_qids)
        kept = set(all_qids[:train_queries])
        relations = {q: relations[q] for q in all_qids if q in kept}

        # Only the positive and bm25 passages are ever materialized as text (the
        # only ids the schemes sample), so the corpus scan stays small instead of
        # pulling text for all 13 mining systems' negatives.
        needed_pids: set[int] = set()
        for rel in relations.values():
            needed_pids.update(rel["pos"])
            needed_pids.update(rel["neg"].get("bm25", []))

        passages: dict[int, str] = {}
        for row in load_dataset(_TEXT_REPO, "corpus", split="train", streaming=True):
            pid = int(row["passage_id"])
            if pid in needed_pids:
                passages[pid] = row["passage"]
                if len(passages) == len(needed_pids):
                    break

        queries: dict[int, str] = {}
        for row in load_dataset(_TEXT_REPO, "queries", split="train", streaming=True):
            qid = int(row["query_id"])
            if qid in relations:
                queries[qid] = row["query"]

        store = cls(queries=queries, passages=passages, relations=relations)
        os.makedirs(cache_dir, exist_ok=True)
        tmp = store_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(store._state(), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, store_path)      # atomic: a partial dump never looks complete
        return store


class NegativeSampler:
    """Samples one positive and N negatives per query under the chosen scheme."""

    def __init__(self, store: MarcoStore, scheme: str, n: int, seed: int,
                 pool_pids: list[int] | None):
        if scheme not in {"random", "bm25_hard"}:
            raise ValueError(f"unknown scheme: {scheme!r}")
        self.store = store
        self.scheme = scheme
        self.n = n
        self.seed = seed
        self.pool_pids = pool_pids
        self._rng = random.Random(seed)

    def sample(self, qid: int) -> "tuple[int, list[int], torch.Tensor]":
        """Return (pos_pid, neg_pids, log_qref) where log_qref is over [pos]+negs."""
        rel = self.store.relations[qid]
        pos_pid = self._rng.choice(rel["pos"])

        if self.scheme == "random":
            if self.pool_pids is None:
                raise ValueError("random scheme requires pool_pids")
            neg_pids = self._sample_distinct(self.pool_pids, pos_pid)
            # uniform over the pool: q_ref(d) = 1/|pool| for every entry.
            log_p = math.log(1.0 / len(self.pool_pids))
            log_qref = torch.full((1 + self.n,), log_p, dtype=torch.double)
        else:  # bm25_hard
            bm25_negs = rel["neg"]["bm25"]
            neg_pids = self._sample_distinct(bm25_negs, pos_pid)
            # empirical reference: uniform over the sampled support of size 1+N,
            # so exp(log_qref) sums to 1. The approximation is noted in logs.
            log_p = math.log(1.0 / (1 + self.n))
            log_qref = torch.full((1 + self.n,), log_p, dtype=torch.double)

        return pos_pid, neg_pids, log_qref

    def _sample_distinct(self, candidates: list[int], exclude: int) -> list[int]:
        eligible = [c for c in candidates if c != exclude]
        if len(eligible) < self.n:
            raise ValueError(
                f"need {self.n} negatives but only {len(eligible)} eligible candidates"
            )
        return self._rng.sample(eligible, self.n)


@dataclass
class Batch:
    queries: list[str]
    pos_docs: list[str]
    neg_docs: list[list[str]]
    log_qref_pos: torch.Tensor  # (B,)
    log_qref_neg: torch.Tensor  # (B, N)


def collate(batch_rows, tokenizer, max_len: int) -> dict:
    """Tokenize a batch of (query, pos_doc, neg_docs, log_qref) rows.

    Returns separate positive and negative encodings plus split log q_ref tensors.
    Negatives are flattened row-major: row b occupies neg rows [b*N : (b+1)*N], so
    the caller reshapes neg scores to (B, N) and the positive stays in slot 0.

    Also emits ``q_enc``: a query-only (single-text) encoding aligned row-for-row
    with the positives, which the aux objectives (nce/joint_z) read in train_step
    to compute the per-query normalizer head tau_phi/c_phi.
    """
    from src.model import encode_pair

    queries, pos_docs = [], []
    neg_queries, neg_docs = [], []
    log_qref_pos, log_qref_neg = [], []
    n = len(batch_rows[0][2])

    for query, pos_doc, row_negs, log_qref in batch_rows:
        queries.append(query)
        pos_docs.append(pos_doc)
        log_qref_pos.append(log_qref[0])
        log_qref_neg.append(log_qref[1:])
        for neg in row_negs:
            neg_queries.append(query)
            neg_docs.append(neg)

    pos_enc = encode_pair(tokenizer, queries, pos_docs, max_len)
    neg_enc = encode_pair(tokenizer, neg_queries, neg_docs, max_len)
    q_enc = tokenizer(
        queries, truncation=True, max_length=max_len, padding=True, return_tensors="pt"
    )
    B = len(batch_rows)
    return {
        "pos_enc": pos_enc,
        "neg_enc": neg_enc,
        "q_enc": q_enc,
        "log_qref_pos": torch.stack(log_qref_pos).to(torch.double),
        "log_qref_neg": torch.stack(log_qref_neg).to(torch.double).view(B, n),
        "batch_size": B,
        "n_negatives": n,
    }


def make_dataloader(store: MarcoStore, sampler: NegativeSampler, tokenizer,
                    batch_size: int, max_len: int, n_negatives: int) -> Iterable[dict]:
    """Yield collated batches over all queries in the store, in qid order."""
    qids = store.qids()
    for start in range(0, len(qids), batch_size):
        chunk = qids[start:start + batch_size]
        rows = []
        for qid in chunk:
            pos_pid, neg_pids, log_qref = sampler.sample(qid)
            rows.append((
                store.query_text(qid),
                store.passage_text(pos_pid),
                [store.passage_text(p) for p in neg_pids],
                log_qref,
            ))
        yield collate(rows, tokenizer, max_len)
