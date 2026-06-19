"""Tests for the chi-square + negative-phase gradient-variance instrument.
CPU, hand-set distributions.
"""

import pytest
import torch
from scipy.stats import spearmanr

from src.variance import (
    batch_variance_report,
    chi2_divergence,
    neg_phase_grad_variance,
    p_theta_over_pool,
)


@pytest.mark.cpu
def test_chi2_zero_when_equal():
    q = torch.tensor([[0.5, 0.5], [0.25, 0.75]], dtype=torch.double)
    p = q.clone()
    chi2 = chi2_divergence(p, q)
    assert torch.allclose(chi2, torch.zeros_like(chi2), atol=1e-12)


@pytest.mark.cpu
def test_chi2_known_value():
    # q=[.5,.5], p=[.75,.25] -> p/q-1 = [.5,-.5] -> sum q*(p/q-1)^2 = .5*.25+.5*.25 = .25
    q = torch.tensor([[0.5, 0.5]], dtype=torch.double)
    p = torch.tensor([[0.75, 0.25]], dtype=torch.double)
    chi2 = chi2_divergence(p, q)
    assert chi2.item() == pytest.approx(0.25, abs=1e-12)


@pytest.mark.cpu
def test_chi2_nonnegative_random():
    torch.manual_seed(0)
    p = torch.rand(5, 7, dtype=torch.double)
    p = p / p.sum(dim=1, keepdim=True)
    q = torch.rand(5, 7, dtype=torch.double)
    q = q / q.sum(dim=1, keepdim=True)
    chi2 = chi2_divergence(p, q)
    assert (chi2 >= -1e-12).all()


@pytest.mark.cpu
def test_p_theta_over_pool_is_softmax():
    scores = torch.tensor([[2.0, 1.0, 0.0], [0.5, 0.5, 0.5]], dtype=torch.double)
    p = p_theta_over_pool(scores)
    assert torch.allclose(p.sum(dim=1), torch.ones(2, dtype=torch.double), atol=1e-12)
    assert torch.allclose(p, torch.softmax(scores, dim=1), atol=1e-12)


@pytest.mark.cpu
def test_neg_phase_var_zero_when_uniform_scores():
    neg = torch.full((2, 5), 1.3, dtype=torch.double)
    var = neg_phase_grad_variance(neg, aux=None, clamp=20.0)
    assert var.item() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.cpu
def test_neg_phase_var_increases_with_spread():
    narrow = torch.tensor([[0.0, 0.1, -0.1, 0.05]], dtype=torch.double)
    wide = torch.tensor([[0.0, 2.0, -2.0, 1.0]], dtype=torch.double)
    v_narrow = neg_phase_grad_variance(narrow, aux=None, clamp=20.0)
    v_wide = neg_phase_grad_variance(wide, aux=None, clamp=20.0)
    assert v_wide.item() > v_narrow.item()


@pytest.mark.cpu
def test_chi2_tracks_variance_directionally():
    # Across a temperature sweep, chi^2 and neg-phase variance move together.
    base = torch.tensor([2.0, 1.0, 0.5, 0.0, -0.5], dtype=torch.double)
    q = torch.full((1, 5), 0.2, dtype=torch.double)
    chi2s, vars = [], []
    for temp in [0.25, 0.5, 1.0, 2.0, 4.0]:
        scores = (base * temp).unsqueeze(0)
        p = p_theta_over_pool(scores)
        chi2s.append(chi2_divergence(p, q).item())
        vars.append(neg_phase_grad_variance(scores, aux=None, clamp=50.0).item())
    rho, _ = spearmanr(chi2s, vars)
    assert rho > 0


@pytest.mark.cpu
def test_neg_phase_var_uses_exp_amplification():
    # The instrument must exponentiate scores. For linear weights, doubling the
    # scores scales the variance by exactly 4 (var(2s) = 4 var(s)); the exp
    # weights amplify strictly beyond that, so v2 > 4 v1 holds only with the exp.
    s1 = torch.tensor([[0.0, 1.0, -1.0, 0.5, -0.5]], dtype=torch.double)
    s2 = s1 * 2.0
    v1 = neg_phase_grad_variance(s1, aux=None, clamp=50.0).item()
    v2 = neg_phase_grad_variance(s2, aux=None, clamp=50.0).item()
    assert v2 > 4.0 * v1


@pytest.mark.cpu
def test_batch_variance_report_keys():
    from src.objectives import LossInputs

    pos = torch.tensor([1.0], dtype=torch.double)
    neg = torch.tensor([[0.5, 0.0, 1.0]], dtype=torch.double)
    aux = torch.tensor([0.2], dtype=torch.double)
    inp = LossInputs(pos, neg, aux, None, None, 1.0, 20.0, 3)
    scores_pool = torch.cat([pos.unsqueeze(1), neg], dim=1)  # (1, 4)
    q_ref_pool = torch.full((1, 4), 0.25, dtype=torch.double)
    report = batch_variance_report(inp, scores_pool, q_ref_pool)
    assert set(report) >= {"chi2_mean", "neg_phase_grad_var", "logZ_gap"}
    assert all(isinstance(v, float) for v in report.values())
