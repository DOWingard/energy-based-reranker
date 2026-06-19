"""Contracts for keep/discard, termination caps, and resumable state."""

from src.autoresearch import ledger
from src.autoresearch.ledger import State


def test_decide_keep_improves_beyond_band():
    assert ledger.decide_keep(0.50, 0.48, band=0.005)


def test_decide_keep_within_band_discards():
    # An improvement inside the noise band is seed noise, not a win.
    assert not ledger.decide_keep(0.481, 0.48, band=0.005)


def test_decide_keep_first_run_seeds_baseline():
    assert ledger.decide_keep(0.30, None)


def test_decide_keep_timeout_never_wins():
    assert not ledger.decide_keep(None, 0.10)


def test_should_continue_runs_under_caps():
    ok, _ = ledger.should_continue(State(iters=0, max_iters=20, gpu_hours=0.0, budget_gpu_hours=48.0))
    assert ok


def test_should_continue_halts_on_max_iters():
    ok, why = ledger.should_continue(State(iters=20, max_iters=20))
    assert not ok and "max_iters" in why


def test_should_continue_halts_on_gpu_budget():
    ok, why = ledger.should_continue(State(gpu_hours=48.0, budget_gpu_hours=48.0))
    assert not ok and "gpu" in why


def test_should_continue_halts_on_target_reached():
    assert not ledger.should_continue(State(target=0.5, baseline_metric=0.51))[0]
    assert ledger.should_continue(State(target=0.5, baseline_metric=0.49))[0]


def test_state_roundtrip_resumes(tmp_path):
    p = str(tmp_path / "state.json")
    s = ledger.load_or_init(p, target=0.5, max_iters=10)
    s.iters = 3
    s.baseline_sha = "abc123"
    s.baseline_metric = 0.42
    ledger.save(p, s)
    s2 = ledger.load_or_init(p)          # second call must read the file, not re-init
    assert s2.iters == 3 and s2.baseline_sha == "abc123" and s2.max_iters == 10


def test_append_and_summary(tmp_path):
    lp = str(tmp_path / "ledger.jsonl")
    ledger.append(lp, {"sha": "a", "status": "kept"})
    ledger.append(lp, {"sha": "b", "status": "discarded"})
    ledger.append(lp, {"sha": "c", "status": "kept"})
    s = ledger.summary(lp)
    assert s["iterations"] == 3 and s["kept"] == 2 and s["discarded"] == 1 and s["best_sha"] == "c"
