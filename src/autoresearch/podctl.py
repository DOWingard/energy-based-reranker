"""podctl — drive the RunPod pod from the shell.

The direct-TCP SSH port is reassigned whenever the pod restarts, so every call
resolves the live host/port from the RunPod SDK before running ssh/scp/rsync.
Lifecycle (status/up/down) uses the SDK; file sync is rsync-over-SSH; the run
is launched detached and reports completion via a DONE sentinel the pod writes
last. All secrets come from the environment; a missing one exits non-zero.

Usage: python -m src.autoresearch.podctl <command> [...]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import runpod

REPO_REMOTE = "/workspace/repo"
OUT_REMOTE = "/workspace/out"
HALT_FILE = ".autoresearch/HALT"   # written by the balance guard; blocks resume


def _require(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        sys.exit(f"missing env var: {name}")
    return v


def _pod_id() -> str:
    runpod.api_key = _require("RUNPOD_API_KEY")
    return _require("RUNPOD_POD_ID")


def resolve_ssh() -> tuple[str, int]:
    """Live (host, port) for direct-TCP SSH: the public mapping of private port 22."""
    pod = runpod.get_pod(_pod_id())
    runtime = pod.get("runtime") or {}
    for p in runtime.get("ports") or []:
        if str(p.get("privatePort")) == "22" and p.get("isIpPublic"):
            return p["ip"], int(p["publicPort"])
    sys.exit("no public SSH port (pod stopped or still booting)")


def _user() -> str:
    return os.environ.get("RUNPOD_SSH_USER", "root")


def ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh", "-i", _require("RUNPOD_SSH_KEY"), "-p", str(port),
        "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=20", f"{_user()}@{host}",
    ]


def _remote(host: str, port: int, command: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(ssh_base(host, port) + [command], **kw)


def cmd_pod_status(args) -> int:
    pod = runpod.get_pod(_pod_id())
    print(json.dumps({
        "name": pod.get("name"),
        "desiredStatus": pod.get("desiredStatus"),
        "runtime": bool(pod.get("runtime")),
    }))
    return 0


def cmd_pod_up(args) -> int:
    if os.path.exists(HALT_FILE):
        sys.exit(f"{HALT_FILE} present (balance guard tripped); refusing to resume the pod")
    pod = runpod.get_pod(_pod_id())
    if pod.get("desiredStatus") != "RUNNING":
        runpod.resume_pod(_pod_id(), 1)
    deadline = time.monotonic() + args.wait
    while time.monotonic() < deadline:
        try:
            host, port = resolve_ssh()
            if _remote(host, port, "true", capture_output=True, timeout=25).returncode == 0:
                print(json.dumps({"host": host, "port": port, "status": "ready"}))
                return 0
        except SystemExit:
            pass
        except Exception:
            pass
        time.sleep(5)
    sys.exit("pod did not become SSH-ready in time")


def cmd_down(args) -> int:
    runpod.stop_pod(_pod_id())
    print("stopped")
    return 0


def cmd_ssh_info(args) -> int:
    host, port = resolve_ssh()
    print(json.dumps({"host": host, "port": port}))
    return 0


def cmd_exec(args) -> int:
    host, port = resolve_ssh()
    return _remote(host, port, args.command).returncode


def cmd_push(args) -> int:
    """rsync the working tree to the pod; print the committed git SHA (run identity)."""
    host, port = resolve_ssh()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rsh = (f"ssh -i {_require('RUNPOD_SSH_KEY')} -p {port} "
           f"-o BatchMode=yes -o StrictHostKeyChecking=accept-new")
    # -rltz (not -a): skip owner/group/perms so chown on the pod's network FS does not
    # warn-and-fail; rc 23/24 are benign partial/vanished-file codes there.
    r = subprocess.run(
        ["rsync", "-rltz", "--delete",
         "--exclude", ".git", "--exclude", ".venv", "--exclude", "results/",
         "--exclude", "__pycache__", "--exclude", ".pytest_cache", "--exclude", "*.pyc",
         "-e", rsh, "./", f"{_user()}@{host}:{REPO_REMOTE}/"],
    )
    if r.returncode not in (0, 23, 24):
        sys.exit(f"rsync push failed (rc={r.returncode})")
    print(sha)
    return 0


def cmd_train(args) -> int:
    host, port = resolve_ssh()
    out = f"{OUT_REMOTE}/{args.run_id}"
    remote = (
        f"mkdir -p {out} && cd {REPO_REMOTE} && "
        f"setsid bash scripts/pod_train_entry.sh {args.config} {out} {args.hours} "
        f"< /dev/null > {out}/run.log 2>&1 & echo started"
    )
    _remote(host, port, remote, check=True)
    print(json.dumps({"run_id": args.run_id, "out": out}))
    return 0


def cmd_status(args) -> int:
    """Exit 0 iff the run's DONE sentinel exists (for shell poll loops)."""
    host, port = resolve_ssh()
    rc = _remote(host, port, f"test -f {OUT_REMOTE}/{args.run_id}/DONE").returncode
    return 0 if rc == 0 else 1


def cmd_results(args) -> int:
    host, port = resolve_ssh()
    r = _remote(host, port, f"cat {OUT_REMOTE}/{args.run_id}/metrics.json",
                capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("metrics.json not available")
    sys.stdout.write(r.stdout)
    return 0


def cmd_logs(args) -> int:
    host, port = resolve_ssh()
    return _remote(host, port, f"tail -n {args.tail} {OUT_REMOTE}/{args.run_id}/run.log").returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="podctl")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("pod-status").set_defaults(func=cmd_pod_status)
    up = sub.add_parser("pod-up"); up.add_argument("--wait", type=int, default=180); up.set_defaults(func=cmd_pod_up)
    sub.add_parser("down").set_defaults(func=cmd_down)
    sub.add_parser("ssh-info").set_defaults(func=cmd_ssh_info)

    ex = sub.add_parser("exec"); ex.add_argument("command"); ex.set_defaults(func=cmd_exec)
    sub.add_parser("push").set_defaults(func=cmd_push)

    tr = sub.add_parser("train")
    tr.add_argument("run_id"); tr.add_argument("--config", required=True)
    tr.add_argument("--hours", type=float, default=3.0); tr.set_defaults(func=cmd_train)

    for name in ("status", "results"):
        sp = sub.add_parser(name); sp.add_argument("run_id")
        sp.set_defaults(func={"status": cmd_status, "results": cmd_results}[name])

    lg = sub.add_parser("logs"); lg.add_argument("run_id"); lg.add_argument("--tail", type=int, default=40)
    lg.set_defaults(func=cmd_logs)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
