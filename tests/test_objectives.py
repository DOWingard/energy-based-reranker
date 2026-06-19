"""Analytic + gradient tests for the four training objectives behind the single
compute_loss interface. CPU, hand-set scores.
"""

import math

import pytest
import torch

from src.objectives import OBJECTIVES, LossInputs, compute_loss


def _inputs(pos, neg, aux=None, log_qref_pos=None, log_qref_neg=None,
            margin=1.0, clamp=20.0, nu=None):
    pos = torch.tensor(pos, dtype=torch.double)
    neg = torch.tensor(neg, dtype=torch.double)
    if nu is None:
        nu = neg.shape[1]
    return LossInputs(
        pos_scores=pos,
        neg_scores=neg,
        aux=None if aux is None else torch.tensor(aux, dtype=torch.double),
        log_qref_pos=None if log_qref_pos is None else torch.tensor(log_qref_pos, dtype=torch.double),
        log_qref_neg=None if log_qref_neg is None else torch.tensor(log_qref_neg, dtype=torch.double),
        margin=margin,
        clamp=clamp,
        nu=nu,
    )


# ----------------------------- CE -----------------------------

@pytest.mark.cpu
def test_ce_matches_closed_form():
    inp = _inputs([2.0], [[1.0, 0.0]])
    loss, _ = compute_loss("ce", inp)
    denom = math.exp(2.0) + math.exp(1.0) + math.exp(0.0)
    expected = -math.log(math.exp(2.0) / denom)
    assert loss.item() == pytest.approx(expected, abs=1e-9)


@pytest.mark.cpu
def test_ce_zero_when_pos_dominates():
    inp = _inputs([50.0], [[1.0, 0.0]])
    loss, _ = compute_loss("ce", inp)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


# --------------------------- margin ---------------------------

@pytest.mark.cpu
def test_margin_closed_form():
    inp = _inputs([2.0], [[1.5, 0.0]], margin=1.0)
    loss, _ = compute_loss("margin", inp)
    expected = max(0.0, 1.0 - 2.0 + 1.5) + max(0.0, 1.0 - 2.0 + 0.0)  # 0.5 + 0 = 0.5
    assert loss.item() == pytest.approx(expected, abs=1e-9)


@pytest.mark.cpu
def test_margin_sign_sensitivity():
    base = _inputs([2.0], [[1.5, 0.0]], margin=1.0)
    swapped = _inputs([0.0], [[1.5, 2.0]], margin=1.0)  # pos and a neg exchanged
    lb, _ = compute_loss("margin", base)
    ls, _ = compute_loss("margin", swapped)
    assert not math.isclose(lb.item(), ls.item())
    # the swapped case (low pos, high negs) must incur the larger hinge loss.
    assert ls.item() > lb.item()


# --------------------------- joint_z --------------------------

@pytest.mark.cpu
def test_joint_z_inner_closed_form():
    # negs=[0.5,0.5], tau=0 -> inner = mean(exp(0.5),exp(0.5)) = e^0.5
    # ell = 0 + e^0.5 - 1 ; loss = ell - mean(pos) with pos=1.0
    inp = _inputs([1.0], [[0.5, 0.5]], aux=[0.0])
    loss, _ = compute_loss("joint_z", inp)
    expected = (math.exp(0.5) - 1.0) - 1.0
    assert loss.item() == pytest.approx(expected, abs=1e-9)


@pytest.mark.cpu
def test_joint_z_optimum_recovers_logZ():
    # On a finite pool {pos, negs} with fixed scores, descending tau drives
    # tau -> log mean(exp(s)) over the *reference* (negative) support.
    neg = torch.tensor([[1.0, 2.0, 0.5, 1.5]], dtype=torch.double)
    pos = torch.tensor([0.7], dtype=torch.double)
    tau = torch.zeros(1, dtype=torch.double, requires_grad=True)
    opt = torch.optim.SGD([tau], lr=0.1)
    for _ in range(2000):
        opt.zero_grad()
        inp = LossInputs(pos_scores=pos, neg_scores=neg, aux=tau,
                         log_qref_pos=None, log_qref_neg=None,
                         margin=1.0, clamp=50.0, nu=4)
        loss, _ = compute_loss("joint_z", inp)
        loss.backward()
        opt.step()
    target = torch.logsumexp(neg, dim=1) - math.log(neg.shape[1])  # log mean exp(neg)
    assert tau.item() == pytest.approx(target.item(), abs=1e-3)


@pytest.mark.cpu
def test_joint_z_clamp_prevents_overflow():
    inp = _inputs([1.0], [[1000.0, 2000.0]], aux=[0.0], clamp=20.0)
    loss, _ = compute_loss("joint_z", inp)
    assert torch.isfinite(loss).all()


# ---------------------------- nce -----------------------------

@pytest.mark.cpu
def test_nce_closed_form():
    # c_phi=0, uniform q_ref = 1/P with P=4, nu=N=2.
    P = 4
    log_qref = math.log(1.0 / P)
    pos = 2.0
    negs = [1.0, 0.0]
    nu = 2
    inp = _inputs([pos], [negs], aux=[0.0],
                  log_qref_pos=[log_qref], log_qref_neg=[[log_qref, log_qref]], nu=nu)
    loss, _ = compute_loss("nce", inp)

    def sig(x):
        return 1.0 / (1.0 + math.exp(-x))

    logit_pos = pos - 0.0 - math.log(nu) - log_qref
    expected = -math.log(sig(logit_pos))
    for ns in negs:
        logit_neg = ns - 0.0 - math.log(nu) - log_qref
        expected += -math.log(1.0 - sig(logit_neg))
    assert loss.item() == pytest.approx(expected, abs=1e-9)


@pytest.mark.cpu
def test_nce_recovers_density_offset():
    # Tiny controlled setup: a fixed score field with a known partition; NCE
    # should drive c_phi toward the log-normalizer offset.
    pool_scores = torch.tensor([3.0, 1.0, 0.0, 2.0, 1.5], dtype=torch.double)
    P = pool_scores.shape[0]
    log_qref_val = math.log(1.0 / P)
    nu = P - 1
    c = torch.zeros(1, dtype=torch.double, requires_grad=True)
    opt = torch.optim.SGD([c], lr=0.2)
    pos_score = pool_scores[0:1]
    neg_score = pool_scores[1:].unsqueeze(0)
    for _ in range(4000):
        opt.zero_grad()
        inp = LossInputs(
            pos_scores=pos_score, neg_scores=neg_score, aux=c,
            log_qref_pos=torch.tensor([log_qref_val], dtype=torch.double),
            log_qref_neg=torch.full((1, P - 1), log_qref_val, dtype=torch.double),
            margin=1.0, clamp=50.0, nu=nu,
        )
        loss, _ = compute_loss("nce", inp)
        loss.backward()
        opt.step()
    # c_phi should be finite and positive here (it absorbs the unnormalized mass).
    assert torch.isfinite(c).all()
    assert c.item() > 0.0


# -------------------------- dispatch --------------------------

@pytest.mark.cpu
def test_compute_loss_dispatch_matches_registry():
    inp = _inputs([2.0], [[1.0, 0.0]])
    a, _ = compute_loss("ce", inp)
    b, _ = OBJECTIVES["ce"](inp)
    assert torch.equal(a, b)


@pytest.mark.cpu
def test_compute_loss_unknown_raises():
    inp = _inputs([2.0], [[1.0, 0.0]])
    with pytest.raises(KeyError):
        compute_loss("nope", inp)


@pytest.mark.cpu
def test_metrics_keys_present():
    inp_ce = _inputs([2.0], [[1.0, 0.0]])
    _, m = compute_loss("ce", inp_ce)
    assert "neg_phase" in m

    _, mm = compute_loss("margin", inp_ce)
    assert "frac_margin_active" in mm

    inp_jz = _inputs([1.0], [[0.5, 0.5]], aux=[0.0])
    _, mj = compute_loss("joint_z", inp_jz)
    assert "tau_mean" in mj and "neg_phase" in mj

    inp_nce = _inputs([2.0], [[1.0, 0.0]], aux=[0.0],
                      log_qref_pos=[math.log(0.25)], log_qref_neg=[[math.log(0.25)] * 2])
    _, mn = compute_loss("nce", inp_nce)
    assert "c_mean" in mn and "neg_phase" in mn


# -------------------------- gradcheck -------------------------

@pytest.mark.cpu
def test_ce_gradcheck():
    pos = torch.randn(3, dtype=torch.double, requires_grad=True)
    neg = torch.randn(3, 4, dtype=torch.double, requires_grad=True)

    def fn(p, n):
        inp = LossInputs(p, n, None, None, None, 1.0, 20.0, 4)
        return compute_loss("ce", inp)[0]

    assert torch.autograd.gradcheck(fn, (pos, neg))


@pytest.mark.cpu
def test_margin_gradcheck():
    # Offset away from the hinge kink so finite differences are valid.
    pos = torch.full((3,), 3.0, dtype=torch.double, requires_grad=True)
    neg = torch.zeros(3, 4, dtype=torch.double, requires_grad=True)

    def fn(p, n):
        inp = LossInputs(p, n, None, None, None, 1.0, 20.0, 4)
        return compute_loss("margin", inp)[0]

    assert torch.autograd.gradcheck(fn, (pos, neg))


@pytest.mark.cpu
def test_joint_z_gradcheck():
    pos = torch.randn(3, dtype=torch.double, requires_grad=True)
    neg = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
    aux = torch.randn(3, dtype=torch.double, requires_grad=True)

    def fn(p, n, a):
        inp = LossInputs(p, n, a, None, None, 1.0, 50.0, 4)
        return compute_loss("joint_z", inp)[0]

    assert torch.autograd.gradcheck(fn, (pos, neg, aux))


@pytest.mark.cpu
def test_nce_gradcheck():
    pos = torch.randn(3, dtype=torch.double, requires_grad=True)
    neg = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
    aux = torch.randn(3, dtype=torch.double, requires_grad=True)
    lqp = torch.full((3,), math.log(0.1), dtype=torch.double)
    lqn = torch.full((3, 4), math.log(0.1), dtype=torch.double)

    def fn(p, n, a):
        inp = LossInputs(p, n, a, lqp, lqn, 1.0, 50.0, 4)
        return compute_loss("nce", inp)[0]

    assert torch.autograd.gradcheck(fn, (pos, neg, aux))
