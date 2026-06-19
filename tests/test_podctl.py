"""Contracts for podctl arg-parsing, command construction, and the DONE sentinel
exit code. Transport is mocked — no real pod is touched."""

import subprocess

import pytest

from src.autoresearch import podctl


def test_parser_dispatches_train():
    args = podctl.build_parser().parse_args(
        ["train", "run1", "--config", "configs/minimized.yaml", "--hours", "2"]
    )
    assert args.cmd == "train" and args.run_id == "run1"
    assert args.config == "configs/minimized.yaml" and args.hours == 2.0
    assert args.func is podctl.cmd_train


def test_ssh_base_command(monkeypatch):
    monkeypatch.setenv("RUNPOD_SSH_KEY", "/k")
    monkeypatch.setenv("RUNPOD_SSH_USER", "root")
    cmd = podctl.ssh_base("1.2.3.4", 2222)
    assert cmd[0] == "ssh" and "2222" in cmd and "root@1.2.3.4" in cmd and "/k" in cmd


def test_status_exit_code(monkeypatch):
    monkeypatch.setenv("RUNPOD_SSH_KEY", "/k")
    monkeypatch.setattr(podctl, "resolve_ssh", lambda: ("h", 22))
    args = podctl.build_parser().parse_args(["status", "r1"])

    monkeypatch.setattr(podctl.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0))
    assert args.func(args) == 0          # DONE present -> exit 0

    monkeypatch.setattr(podctl.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 1))
    assert args.func(args) == 1          # DONE absent -> non-zero


def test_require_missing_env_exits(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        podctl._pod_id()


def test_pod_up_refuses_when_halt_present(monkeypatch, tmp_path):
    # If the balance guard wrote HALT, pod-up must refuse before any SDK/resume call.
    halt = tmp_path / "HALT"
    halt.write_text("balance guard tripped")
    monkeypatch.setattr(podctl, "HALT_FILE", str(halt))
    args = podctl.build_parser().parse_args(["pod-up"])
    with pytest.raises(SystemExit):
        args.func(args)
