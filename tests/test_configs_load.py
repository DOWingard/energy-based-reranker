"""Every committed config must load against the real schema and pass validation,
including the cross-field rule that only nce/joint_z carry a normalizer head."""

import glob
import os

import pytest

from src.config import load_config, validate_config

CONFIGS = sorted(glob.glob(os.path.join("configs", "*.yaml")))


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.basename(p) for p in CONFIGS])
def test_config_loads_and_validates(path):
    cfg = load_config(path)
    validate_config(cfg)


def test_objective_configs_are_distinct():
    names = {os.path.basename(p): load_config(p).objective.name for p in CONFIGS}
    assert names["base.yaml"] == "ce"
    assert names["e1_nce.yaml"] == "nce"
    assert names["e1_joint_z.yaml"] == "joint_z"
    assert names["e1_margin.yaml"] == "margin"


def test_aux_head_only_on_normalizer_objectives():
    # e1_nce / e1_joint_z set aux_head=linear; base/margin keep none.
    assert load_config("configs/e1_nce.yaml").model.aux_head == "linear"
    assert load_config("configs/e1_joint_z.yaml").model.aux_head == "linear"
    assert load_config("configs/base.yaml").model.aux_head == "none"
    assert load_config("configs/e1_margin.yaml").model.aux_head == "none"
