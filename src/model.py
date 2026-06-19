"""The EBM scorer: a cross-encoder producing s_theta(q, d), with an optional
query-only normalizer head (c_phi for NCE, tau_phi for joint-Z).

One class; the head is selected by config. Energy is E_theta = -s_theta.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedTokenizerBase,
)


class CrossEncoderEBM(nn.Module):
    """Cross-encoder relevance scorer with an optional query-only aux head.

    The backbone is an ``AutoModelForSequenceClassification`` with a single
    output label, so its logit is the scalar score s_theta(q, d). The aux head,
    when present, reads a query-only encoding through the same backbone and emits
    a per-query scalar approximating log Z(q).

    ``config`` injects a pre-built (e.g. tiny, random-init) config for hermetic
    tests; when ``None`` the backbone is loaded from the pretrained ``backbone``.
    """

    def __init__(
        self,
        backbone: str,
        max_len: int,
        aux_head: str = "none",
        config: PretrainedConfig | None = None,
    ):
        super().__init__()
        if aux_head not in {"none", "constant", "linear", "mlp"}:
            raise ValueError(f"unknown aux_head: {aux_head!r}")
        self.max_len = max_len
        self.aux_head_kind = aux_head

        if config is not None:
            self.encoder = AutoModelForSequenceClassification.from_config(config=config)
        else:
            self.encoder = AutoModelForSequenceClassification.from_pretrained(
                backbone, num_labels=1
            )
        hidden = self.encoder.config.hidden_size

        if aux_head == "none":
            self._aux = None
        elif aux_head == "constant":
            # A single query-independent scalar (broadcast to the batch).
            self._aux = nn.Parameter(torch.zeros(1))
        elif aux_head == "linear":
            self._aux = nn.Linear(hidden, 1)
        else:  # mlp
            self._aux = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, 1),
            )

    @property
    def has_aux(self) -> bool:
        return self.aux_head_kind != "none"

    def score(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        """Return s_theta of shape (B,) by squeezing the (B, 1) logit."""
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        logits = self.encoder(**kwargs).logits  # (B, 1)
        return logits[:, 0]

    def aux(self, q_input_ids, q_attention_mask) -> torch.Tensor | None:
        """Return tau_phi/c_phi of shape (B,), or None when aux_head == 'none'."""
        if self._aux is None:
            return None
        if self.aux_head_kind == "constant":
            batch = q_input_ids.shape[0]
            return self._aux.expand(batch)
        pooled = self._query_repr(q_input_ids, q_attention_mask)  # (B, H)
        return self._aux(pooled)[:, 0]

    def _query_repr(self, input_ids, attention_mask) -> torch.Tensor:
        """[CLS] representation of a query-only encoding through the backbone."""
        out = self.encoder.base_model(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0]


def build_tokenizer(backbone: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(backbone)


def encode_pair(
    tokenizer: PreTrainedTokenizerBase,
    queries: list[str],
    docs: list[str],
    max_len: int,
) -> dict[str, torch.Tensor]:
    """Tokenize (query, doc) pairs into ``[CLS] q [SEP] d [SEP]``.

    ``truncation='only_second'`` protects the query and truncates the document.
    """
    return tokenizer(
        queries,
        docs,
        truncation="only_second",
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    )
