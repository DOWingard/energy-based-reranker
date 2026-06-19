"""Hermetic CPU tests for the train + eval_beir argparse CLIs.

These assert the CLI contract that ``scripts/pod_train_entry.sh`` depends on:
the exact flags parse and route to ``main`` with the right arguments. ``main``
is monkeypatched so nothing downloads, builds, or trains — only arg wiring is
under test. The real build/train/eval paths are validated on the pod.
"""

import pytest

import src.eval_beir as eb
import src.train as tr


# ------------------------------ train CLI ------------------------------

@pytest.mark.cpu
def test_train_cli_routes_args(monkeypatch):
    captured = {}

    def fake_main(config_path, max_minutes=None, out_dir=None):
        captured["config"] = config_path
        captured["max_minutes"] = max_minutes
        captured["out"] = out_dir
        return {}

    monkeypatch.setattr(tr, "main", fake_main)
    rc = tr._cli(["--config", "configs/smoke_scifact.yaml",
                  "--out", "/workspace/out/smoke", "--max-minutes", "8"])
    assert rc == 0
    assert captured["config"] == "configs/smoke_scifact.yaml"
    assert captured["out"] == "/workspace/out/smoke"
    assert captured["max_minutes"] == 8.0


@pytest.mark.cpu
def test_train_cli_defaults(monkeypatch):
    captured = {}
    monkeypatch.setattr(tr, "main", lambda c, max_minutes=None, out_dir=None: captured.update(
        config=c, max_minutes=max_minutes, out=out_dir) or {})
    tr._cli(["--config", "configs/base.yaml"])
    assert captured["out"] is None          # optional; falls back to cfg.out_dir
    assert captured["max_minutes"] is None  # unbounded when omitted


@pytest.mark.cpu
def test_train_cli_requires_config():
    with pytest.raises(SystemExit):
        tr._cli(["--out", "/tmp/x"])  # --config is mandatory


# ---------------------------- eval_beir CLI ----------------------------

@pytest.mark.cpu
def test_eval_cli_routes_args(monkeypatch):
    captured = {}

    def fake_main(config_path, ckpt_path, out_dir):
        captured["config"] = config_path
        captured["ckpt"] = ckpt_path
        captured["out"] = out_dir
        return {}

    monkeypatch.setattr(eb, "main", fake_main)
    rc = eb._cli(["--config", "configs/smoke_scifact.yaml",
                  "--ckpt", "/workspace/out/smoke/best.pt", "--out", "/workspace/out/smoke"])
    assert rc == 0
    assert captured["config"] == "configs/smoke_scifact.yaml"
    assert captured["ckpt"] == "/workspace/out/smoke/best.pt"
    assert captured["out"] == "/workspace/out/smoke"


@pytest.mark.cpu
def test_eval_cli_requires_ckpt_and_out():
    with pytest.raises(SystemExit):
        eb._cli(["--config", "configs/smoke_scifact.yaml"])  # missing --ckpt/--out


# ---------------------- beir.json writer contract ----------------------

@pytest.mark.cpu
def test_write_beir_json_contract(tmp_path):
    import json

    per_dataset = {
        "scifact": {"ndcg_cut_10": 0.62, "recall_100": 0.9},
        "nfcorpus": {"ndcg_cut_10": 0.30, "recall_100": 0.5},
        "macro": {"ndcg_cut_10": 0.46, "recall_100": 0.7},
    }
    payload = eb.write_beir_json(per_dataset, str(tmp_path))
    assert payload["macro_ndcg10"] == pytest.approx(0.46)
    assert payload["per_dataset"] == {"scifact": pytest.approx(0.62), "nfcorpus": pytest.approx(0.30)}
    assert "macro" not in payload["per_dataset"]  # macro is lifted to the top key

    written = json.load(open(tmp_path / "beir.json"))
    assert written["macro_ndcg10"] == pytest.approx(0.46)
