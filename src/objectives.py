"""The four training objectives behind one interface.

Each objective treats the corpus-level normalizer Z(q) differently, but they are
one EBM estimator with different negative-phase handling. All are pure torch
functions (no custom backward), so autograd gradients are exact and gradcheck is
meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass
class LossInputs:
    """Batch view passed to every objective; scores precomputed by the caller."""

    pos_scores: torch.Tensor            # (B,)     s_theta(q, d+)
    neg_scores: torch.Tensor            # (B, N)   s_theta(q, d-_j)
    aux: torch.Tensor | None            # (B,)     tau_phi(q) / c_phi(q), or None
    log_qref_pos: torch.Tensor | None   # (B,)     log q_ref(d+ | q)  (NCE only)
    log_qref_neg: torch.Tensor | None   # (B, N)   log q_ref(d-_j | q) (NCE only)
    margin: float
    clamp: float
    nu: int                             # NCE noise ratio (== N by default)


def _ce(inp: LossInputs) -> tuple[torch.Tensor, dict[str, float]]:
    # logits = [pos, neg_1, ..., neg_N]; target is the positive at index 0.
    logits = torch.cat([inp.pos_scores.unsqueeze(1), inp.neg_scores], dim=1)
    lse = torch.logsumexp(logits, dim=1)              # (B,)
    loss = (lse - inp.pos_scores).mean()
    return loss, {"neg_phase": float(lse.mean().item())}


def _margin(inp: LossInputs) -> tuple[torch.Tensor, dict[str, float]]:
    # hinge per (query, negative): max(0, M - s+ + s-).
    hinge = torch.clamp(inp.margin - inp.pos_scores.unsqueeze(1) + inp.neg_scores, min=0.0)
    loss = hinge.sum(dim=1).mean()
    frac_active = float((hinge > 0).double().mean().item())
    return loss, {"frac_margin_active": frac_active}


def _joint_z(inp: LossInputs) -> tuple[torch.Tensor, dict[str, float]]:
    if inp.aux is None:
        raise ValueError("joint_z requires aux (tau_phi)")
    tau = inp.aux.unsqueeze(1)                          # (B, 1)
    shifted = torch.clamp(inp.neg_scores - tau, -inp.clamp, inp.clamp)
    inner = torch.exp(shifted).mean(dim=1)             # (B,) E_{q_ref}[exp(s - tau)]
    ell = inp.aux + inner - 1.0                        # (B,)
    loss = ell.mean() - inp.pos_scores.mean()          # positive phase: -E[s+]
    return loss, {
        "tau_mean": float(inp.aux.mean().item()),
        "inner_mean": float(inner.mean().item()),
        "neg_phase": float(inner.mean().item()),
    }


def _nce(inp: LossInputs) -> tuple[torch.Tensor, dict[str, float]]:
    if inp.aux is None or inp.log_qref_pos is None or inp.log_qref_neg is None:
        raise ValueError("nce requires aux, log_qref_pos and log_qref_neg")
    log_nu = torch.log(torch.tensor(float(inp.nu), dtype=inp.pos_scores.dtype))
    logit_pos = inp.pos_scores - inp.aux - log_nu - inp.log_qref_pos          # (B,)
    logit_neg = inp.neg_scores - inp.aux.unsqueeze(1) - log_nu - inp.log_qref_neg  # (B, N)
    # -log sigmoid(logit_pos) - sum_j log(1 - sigmoid(logit_neg_j))
    pos_term = -F.logsigmoid(logit_pos)                # (B,)
    neg_term = -F.logsigmoid(-logit_neg).sum(dim=1)    # (B,)
    loss = (pos_term + neg_term).mean()
    return loss, {
        "c_mean": float(inp.aux.mean().item()),
        "neg_phase": float(neg_term.mean().item()),
    }


ObjectiveFn = Callable[[LossInputs], "tuple[torch.Tensor, dict[str, float]]"]

OBJECTIVES: dict[str, ObjectiveFn] = {
    "ce": _ce,
    "nce": _nce,
    "joint_z": _joint_z,
    "margin": _margin,
}


def compute_loss(name: str, inputs: LossInputs) -> tuple[torch.Tensor, dict[str, float]]:
    """Single entry point: dispatch by name to the registered objective."""
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective: {name!r}; known: {sorted(OBJECTIVES)}")
    return OBJECTIVES[name](inputs)
