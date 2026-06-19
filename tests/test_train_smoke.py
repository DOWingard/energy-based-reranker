"""1-step CPU smoke tests for the training loop: wiring, checkpoint/resume
identity, early-stop, aux param group, warmup/decay, and the wall-clock cap.
All on the tiny encoder + synthetic batches. No network.
"""

import copy
import os

import pytest
import torch
from transformers import BertConfig

from src.model import CrossEncoderEBM, encode_pair
from src.seeding import seed_everything
from src.train import (
    build_optimizer,
    load_checkpoint,
    save_checkpoint,
    train,
    train_step,
)


def _tiny_config(vocab_size):
    cfg = BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, vocab_size=vocab_size, max_position_embeddings=64,
        type_vocab_size=2, pad_token_id=0,
    )
    cfg.num_labels = 1
    return cfg


def _model(tiny_vocab_size, aux_head="none", seed=0):
    seed_everything(seed)
    return CrossEncoderEBM("tiny", 32, aux_head=aux_head, config=_tiny_config(tiny_vocab_size))


def _batch(tiny_tokenizer):
    """One synthetic collated batch: B=2, N=2."""
    queries = ["the cat sat", "quantum physics"]
    pos = ["the cat sat on the mat", "physics quantum mechanics"]
    negs = [["red mat", "dog warm"], ["cats love", "blue sky"]]
    pos_enc = encode_pair(tiny_tokenizer, queries, pos, 16)
    neg_q, neg_d = [], []
    for q, row in zip(queries, negs):
        for d in row:
            neg_q.append(q)
            neg_d.append(d)
    neg_enc = encode_pair(tiny_tokenizer, neg_q, neg_d, 16)
    return {
        "pos_enc": pos_enc,
        "neg_enc": neg_enc,
        "log_qref_pos": torch.full((2,), -2.0, dtype=torch.double),
        "log_qref_neg": torch.full((2, 2), -2.0, dtype=torch.double),
        "batch_size": 2,
        "n_negatives": 2,
    }


class _Obj:
    def __init__(self, name="ce", margin=1.0, clamp=20.0):
        self.name = name
        self.margin = margin
        self.clamp = clamp
        self.tau_init = "log_n"


class _Optim:
    def __init__(self, lr=1e-3, aux_lr=2e-3, max_steps=10, batch_size=2,
                 weight_decay=0.0, warmup_frac=0.0):
        self.lr = lr
        self.aux_lr = aux_lr
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.warmup_frac = warmup_frac


class _Cfg:
    def __init__(self, objective_name="ce", max_steps=10, seed=0):
        self.objective = _Obj(objective_name)
        self.optim = _Optim(max_steps=max_steps)
        self.seed = seed


# ------------------------------ wiring ------------------------------

@pytest.mark.smoke
def test_one_step_runs(tiny_vocab_size, tiny_tokenizer):
    model = _model(tiny_vocab_size)
    cfg = _Cfg()
    opt, sched = build_optimizer(model, cfg.optim)
    before = copy.deepcopy([p.detach().clone() for p in model.parameters()])
    metrics = train_step(model, _batch(tiny_tokenizer), cfg, opt, sched)
    assert "loss" in metrics and torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["grad_norm"] > 0
    after = [p.detach().clone() for p in model.parameters()]
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


@pytest.mark.smoke
def test_one_step_logs_variance_keys(tiny_vocab_size, tiny_tokenizer):
    model = _model(tiny_vocab_size)
    cfg = _Cfg()
    opt, sched = build_optimizer(model, cfg.optim)
    metrics = train_step(model, _batch(tiny_tokenizer), cfg, opt, sched)
    assert "chi2_mean" in metrics and "neg_phase_grad_var" in metrics


def _aux_batch(tiny_tokenizer):
    """A collated batch carrying q_enc, exactly as the pod's build_run produces it.

    Built through src.data.collate so the query-only encoding the aux objectives
    need is present; the broken pre-fix path omits q_enc and the aux stays None.
    """
    from src.data import collate

    rows = [
        ("the cat sat", "the cat sat on the mat", ["red mat", "dog warm"],
         torch.full((3,), -2.0, dtype=torch.double)),
        ("quantum physics", "physics quantum mechanics", ["cats love", "blue sky"],
         torch.full((3,), -2.0, dtype=torch.double)),
    ]
    return collate(rows, tiny_tokenizer, max_len=16)


@pytest.mark.smoke
@pytest.mark.parametrize("objective_name", ["joint_z", "nce"])
def test_aux_objective_step_runs_end_to_end(tiny_vocab_size, tiny_tokenizer, objective_name):
    # Integration: an aux objective trained through train_step on a collated batch
    # must produce a finite loss with the aux head actually engaged (params change,
    # incl. the aux head). The pre-fix collate omitted q_enc, so aux was None and
    # _nce/_joint_z raised ValueError; this pins the end-to-end aux wiring.
    model = _model(tiny_vocab_size, aux_head="linear")
    cfg = _Cfg(objective_name=objective_name)
    opt, sched = build_optimizer(model, cfg.optim)
    aux_before = [p.detach().clone() for p in model._aux.parameters()]
    metrics = train_step(model, _aux_batch(tiny_tokenizer), cfg, opt, sched)
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    aux_after = [p.detach().clone() for p in model._aux.parameters()]
    assert any(not torch.equal(b, a) for b, a in zip(aux_before, aux_after))


# --------------------- checkpoint / resume identity ---------------------

@pytest.mark.smoke
def test_checkpoint_resume_identical(tiny_vocab_size, tiny_tokenizer, tmp_path):
    # Uninterrupted 3-step run.
    m_ref = _model(tiny_vocab_size, seed=0)
    cfg = _Cfg(max_steps=3)
    opt_ref, sch_ref = build_optimizer(m_ref, cfg.optim)
    for _ in range(3):
        train_step(m_ref, _batch(tiny_tokenizer), cfg, opt_ref, sch_ref)
    ref_params = [p.detach().clone() for p in m_ref.parameters()]

    # Interrupted run: 2 steps, checkpoint, fresh model, resume, 1 more step.
    m_a = _model(tiny_vocab_size, seed=0)
    opt_a, sch_a = build_optimizer(m_a, cfg.optim)
    for _ in range(2):
        train_step(m_a, _batch(tiny_tokenizer), cfg, opt_a, sch_a)
    ckpt = os.path.join(str(tmp_path), "ckpt.pt")
    save_checkpoint(ckpt, m_a, opt_a, sch_a, step=2, best=0.0)

    m_b = _model(tiny_vocab_size, seed=999)  # different init; must be overwritten
    opt_b, sch_b = build_optimizer(m_b, cfg.optim)
    state = load_checkpoint(ckpt, m_b, opt_b, sch_b)
    assert state["step"] == 2
    train_step(m_b, _batch(tiny_tokenizer), cfg, opt_b, sch_b)

    resumed_params = [p.detach().clone() for p in m_b.parameters()]
    for r, s in zip(ref_params, resumed_params):
        assert torch.equal(r, s)


@pytest.mark.smoke
def test_resume_restores_scheduler_lr(tiny_vocab_size, tmp_path):
    # Use a warmup schedule so the lr trajectory is non-constant, then confirm
    # that AFTER resume the scheduler continues from the right epoch: its next
    # step must match the uninterrupted schedule's lr at the same point. (The
    # optimizer restore alone fixes the live lr; only restoring scheduler state
    # makes the *next* step correct.)
    cfg = _Cfg(max_steps=10)
    cfg.optim.warmup_frac = 0.5  # warmup over 5 steps -> rising lr each step

    # Reference: a single scheduler advanced to step 5.
    m_ref = _model(tiny_vocab_size)
    opt_ref, sch_ref = build_optimizer(m_ref, cfg.optim)
    for _ in range(5):
        opt_ref.step()
        sch_ref.step()
    ref_lr_at_5 = [g["lr"] for g in opt_ref.param_groups]

    # Interrupted: advance to step 4, checkpoint, resume, take one more step.
    m = _model(tiny_vocab_size)
    opt, sch = build_optimizer(m, cfg.optim)
    for _ in range(4):
        opt.step()
        sch.step()
    ckpt = os.path.join(str(tmp_path), "c.pt")
    save_checkpoint(ckpt, m, opt, sch, step=4, best=0.0)

    m2 = _model(tiny_vocab_size, seed=5)
    opt2, sch2 = build_optimizer(m2, cfg.optim)
    load_checkpoint(ckpt, m2, opt2, sch2)
    opt2.step()
    sch2.step()  # the 5th step; must land on the reference lr
    assert [g["lr"] for g in opt2.param_groups] == pytest.approx(ref_lr_at_5)


# ----------------------------- early stop -----------------------------

@pytest.mark.smoke
def test_early_stop_triggers(tiny_vocab_size, tiny_tokenizer, tmp_path, monkeypatch):
    import src.train as tr

    # dev metric strictly decreasing forever -> patience exhausts and the loop
    # stops well before max_steps. An unbounded generator means a loop that never
    # early-stops would run to max_steps (caught by the assertions) rather than
    # raising on an exhausted sequence.
    def _decreasing():
        v = 0.5
        while True:
            yield v
            v -= 0.001

    gen = _decreasing()
    monkeypatch.setattr(tr, "evaluate_dev", lambda *a, **k: {"ndcg_cut_10": next(gen)})

    cfg = _make_runcfg(tiny_vocab_size, max_steps=100, eval_every=1, patience=2,
                       out_dir=str(tmp_path))
    model = _model(tiny_vocab_size)
    summary = tr.train(cfg, model=model, batches=[_batch(tiny_tokenizer)],
                       dev_data=object(), max_seconds=None)
    # stopped well before max_steps due to no improvement.
    assert summary["stopped_early"] is True
    assert summary["step"] < 100


# --------------------------- aux param group ---------------------------

@pytest.mark.smoke
def test_aux_param_group_lr(tiny_vocab_size):
    model = _model(tiny_vocab_size, aux_head="linear")
    optim_cfg = _Optim(lr=1e-5, aux_lr=7e-4)
    opt, _ = build_optimizer(model, optim_cfg)
    # one group carries the aux lr; the aux head params live there. The scheduler
    # zeroes the live lr during warmup, so the configured base is in initial_lr.
    base_lrs = {g["initial_lr"] for g in opt.param_groups}
    assert 7e-4 in base_lrs
    assert 1e-5 in base_lrs
    # the aux head params are the ones in the 7e-4 group.
    aux_group = next(g for g in opt.param_groups if g["initial_lr"] == 7e-4)
    aux_param_ids = {id(p) for p in model._aux.parameters()}
    assert all(id(p) in aux_param_ids for p in aux_group["params"])


# --------------------------- warmup / decay ---------------------------

@pytest.mark.smoke
def test_optimizer_warmup_decay(tiny_vocab_size):
    model = _model(tiny_vocab_size)
    optim_cfg = _Optim(lr=1e-3, aux_lr=2e-3, max_steps=10, warmup_frac=0.3)
    opt, sched = build_optimizer(model, optim_cfg)
    main_group = 0
    lr0 = opt.param_groups[main_group]["lr"]
    assert lr0 == pytest.approx(0.0, abs=1e-9)  # warmup starts at ~0
    peak = 0.0
    lrs = [lr0]
    for _ in range(10):
        sched.step()
        lrs.append(opt.param_groups[main_group]["lr"])
        peak = max(peak, opt.param_groups[main_group]["lr"])
    # rises to a peak near warmup end (step 3), then decays below the peak.
    assert peak == pytest.approx(1e-3, abs=1e-9)
    assert lrs[-1] < peak


# --------------------------- wall-clock cap ---------------------------

@pytest.mark.smoke
def test_walltime_cap_stops(tiny_vocab_size, tiny_tokenizer, tmp_path, monkeypatch):
    import src.train as tr

    monkeypatch.setattr(tr, "evaluate_dev", lambda *a, **k: {"ndcg_cut_10": 0.5})
    # max_steps well above zero but a zero-second budget -> the loop must stop on
    # the wall clock at the very first check (step 0), not run to max_steps.
    max_steps = 200
    cfg = _make_runcfg(tiny_vocab_size, max_steps=max_steps, eval_every=1000,
                       patience=1000, out_dir=str(tmp_path))
    model = _model(tiny_vocab_size)
    summary = tr.train(cfg, model=model, batches=[_batch(tiny_tokenizer)],
                       dev_data=None, max_seconds=0.0)
    assert summary["step"] < max_steps
    assert summary["stopped_on_walltime"] is True


# --------------------------- helpers ---------------------------

def _make_runcfg(tiny_vocab_size, max_steps, eval_every, patience, out_dir):
    """A minimal config object carrying everything train() reads."""

    class _Eval:
        beir_datasets = ()
        k_values = (10,)
        bm25_cache_dir = "cache/bm25"

    class _Model:
        backbone = "tiny"
        max_len = 16
        aux_head = "none"

    class _RC:
        def __init__(self):
            self.seed = 0
            self.objective = _Obj("ce")
            self.optim = _Optim(lr=1e-3, max_steps=max_steps)
            self.eval = _Eval()
            self.model = _Model()
            self.out_dir = out_dir
            self.eval_every = eval_every
            self.patience = patience
            self._vocab = tiny_vocab_size

    return _RC()
