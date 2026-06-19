"""The RQ2 variance instrument: exact chi-square divergence over the finite
negative pool, and the empirical variance of the negative-phase estimator.

These are diagnostics logged per batch, not part of any loss; chi-square is
computed without gradients.
"""

from __future__ import annotations

import torch


def chi2_divergence(p_theta: torch.Tensor, q_ref: torch.Tensor) -> torch.Tensor:
    """Per-query chi-square divergence over the finite pool.

    p_theta, q_ref: (B, P) distributions whose rows sum to 1.
    Returns (B,) where chi2 = sum_d q_ref * (p_theta/q_ref - 1)^2.
    """
    ratio = p_theta / q_ref
    return (q_ref * (ratio - 1.0) ** 2).sum(dim=1)


def p_theta_over_pool(scores_pool: torch.Tensor) -> torch.Tensor:
    """Softmax of pool scores: the model's distribution restricted to the pool."""
    return torch.softmax(scores_pool, dim=1)


def neg_phase_grad_variance(
    neg_scores: torch.Tensor, aux: torch.Tensor | None, clamp: float
) -> torch.Tensor:
    """Empirical variance of the negative-phase weights, averaged over the batch.

    Weight w(d') = exp(clamp(s_theta(q,d') - tau(q))); the variance is taken
    across the N negatives per query (population variance, so all-equal -> 0),
    then averaged over queries. Detached: a logged statistic, not a loss term.
    """
    with torch.no_grad():
        if aux is not None:
            shifted = neg_scores - aux.unsqueeze(1)
        else:
            shifted = neg_scores
        shifted = torch.clamp(shifted, -clamp, clamp)
        weights = torch.exp(shifted)                       # (B, N)
        per_query_var = weights.var(dim=1, unbiased=False)  # (B,)
        return per_query_var.mean()


def batch_variance_report(
    inputs, scores_pool: torch.Tensor, q_ref_pool: torch.Tensor
) -> dict[str, float]:
    """Convenience bundle for the logger: chi2 mean, neg-phase variance, logZ gap."""
    with torch.no_grad():
        p = p_theta_over_pool(scores_pool)
        chi2_mean = float(chi2_divergence(p, q_ref_pool).mean().item())
        var = float(neg_phase_grad_variance(inputs.neg_scores, inputs.aux, inputs.clamp).item())
        if inputs.aux is not None:
            log_z = torch.logsumexp(scores_pool, dim=1)
            logz_gap = float((inputs.aux - log_z).mean().item())
        else:
            logz_gap = 0.0
    return {"chi2_mean": chi2_mean, "neg_phase_grad_var": var, "logZ_gap": logz_gap}
