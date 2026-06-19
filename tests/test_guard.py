"""Contracts for the edit/HP safety rail."""

from src.autoresearch import guard


def test_path_allowed_whitelist():
    assert guard.path_allowed("configs/minimized.yaml")
    assert guard.path_allowed("src/objectives.py")
    assert guard.path_allowed("src/train.py")


def test_guard_rejects_out_of_surface_edit():
    ok, reasons = guard.check(["src/eval_beir.py"])
    assert not ok
    assert any("eval_beir" in r for r in reasons)


def test_guard_rejects_metric_eval_and_test_edits():
    # The ruler and the harness must be immutable to the loop.
    for p in ("src/eval_beir.py", "src/variance.py", "src/firststage.py",
              "src/data.py", "tests/test_objectives.py", "configs/base.txt"):
        assert not guard.check([p])[0], p


def test_guard_rejects_out_of_range_hp():
    ok, reasons = guard.check(["configs/minimized.yaml"], {"lr": 1.0})
    assert not ok
    assert any("lr" in r for r in reasons)


def test_guard_accepts_in_range_hp():
    ok, _ = guard.check(
        ["configs/minimized.yaml", "src/train.py"],
        {"lr": 2e-5, "n_negatives": 8, "margin": 1.0, "clamp": 20.0, "objective": "joint_z"},
    )
    assert ok


def test_guard_rejects_bad_set_membership():
    assert not guard.check(["configs/minimized.yaml"], {"n_negatives": 7})[0]
    assert not guard.check(["configs/minimized.yaml"], {"objective": "bogus"})[0]
    assert not guard.check(["configs/minimized.yaml"], {"neg_scheme": "shuffled"})[0]


def test_bool_not_accepted_as_numeric_hp():
    # True == 1 in Python; a boolean must not sneak past a numeric range check.
    assert not guard.hp_in_range("lr", True)


def test_unknown_hp_is_unconstrained():
    assert guard.hp_in_range("some_future_knob", 123456)
