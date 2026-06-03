"""
SSH-based execution for cloud queues: run `main.py` on a remote Ubuntu GPU host,
then pull the result tree with `scp` for optional local `--eval_only`.

Environment (see `SSHConfig.from_env`):

  OSR_SSH_HOST          — required (public IP or hostname)
  OSR_SSH_USER          — default ubuntu
  OSR_SSH_PORT          — default 22
  OSR_SSH_IDENTITY_FILE — path to private key (required)
  OSR_SSH_REMOTE_ROOT   — absolute path to project root on the GPU box, e.g. /home/ubuntu/OpenSetRecognition_By_Siddiqui
  OSR_SSH_REMOTE_PYTHON — default python3
  OSR_SSH_STRICT_HOST_KEY_CHECKING — default accept-new (yes | no | accept-new)

  OSR_SSH_DELETE_REMOTE_AFTER_SUCCESS — if 1/true/yes/y, remove the remote job directory
  (under results/ssh_queue_runs/...) after scp pull succeeds and, when enabled, local
  eval_only also succeeds. Never deletes if transfer or eval failed.

Sweep configs should use a `datadir` (and paths) valid on the remote machine.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import List, Optional, Sequence


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    here = Path(__file__).resolve().parent
    for p in (here.parent / ".env", here / ".env"):
        if p.is_file():
            load_dotenv(p, override=False)


class CloudSSHError(RuntimeError):
    """Raised when SSH/scp configuration or remote execution fails."""


@dataclass(frozen=True)
class SSHConfig:
    host: str
    user: str
    port: int
    identity_file: Path
    remote_root: str
    remote_python: str
    strict_host_key_checking: str

    @classmethod
    def from_env(cls) -> "SSHConfig":
        _load_dotenv_if_available()
        host = (os.environ.get("OSR_SSH_HOST") or "").strip()
        user = (os.environ.get("OSR_SSH_USER") or "ubuntu").strip()
        try:
            port = int(os.environ.get("OSR_SSH_PORT", "22"))
        except ValueError:
            port = 22
        key = (os.environ.get("OSR_SSH_IDENTITY_FILE") or os.environ.get("OSR_SSH_KEY") or "").strip()
        remote_root = (os.environ.get("OSR_SSH_REMOTE_ROOT") or "").strip().rstrip("/")
        remote_python = (os.environ.get("OSR_SSH_REMOTE_PYTHON") or "python3").strip()
        strict = (os.environ.get("OSR_SSH_STRICT_HOST_KEY_CHECKING") or "accept-new").strip()

        if not host:
            raise CloudSSHError("Missing OSR_SSH_HOST.")
        if not key:
            raise CloudSSHError("Missing OSR_SSH_IDENTITY_FILE (or OSR_SSH_KEY) path to your SSH private key.")
        p = Path(key).expanduser()
        if not p.is_file():
            raise CloudSSHError(f"SSH identity file not found: {p}")
        if not remote_root.startswith("/"):
            raise CloudSSHError("OSR_SSH_REMOTE_ROOT must be an absolute path on the remote host (e.g. /home/ubuntu/proj).")

        return cls(
            host=host,
            user=user,
            port=port,
            identity_file=p.resolve(),
            remote_root=remote_root,
            remote_python=remote_python,
            strict_host_key_checking=strict,
        )

    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def ssh_base(self) -> List[str]:
        return [
            "ssh",
            "-p",
            str(self.port),
            "-i",
            str(self.identity_file),
            "-o",
            "BatchMode=yes",
            "-o",
            f"StrictHostKeyChecking={self.strict_host_key_checking}",
            self.target(),
        ]

    def scp_base(self) -> List[str]:
        return [
            "scp",
            "-P",
            str(self.port),
            "-i",
            str(self.identity_file),
            "-o",
            "BatchMode=yes",
            "-o",
            f"StrictHostKeyChecking={self.strict_host_key_checking}",
        ]


def remote_main_py_posix(cfg: SSHConfig) -> str:
    return str(PurePosixPath(cfg.remote_root) / "main.py")


def build_remote_exec_argv(
    local_cmd: Sequence[str],
    cfg: SSHConfig,
) -> List[str]:
    """
    `local_cmd` is from `build_cmd(...)` with local paths for main.py and python.
    Replace interpreter and main.py with remote equivalents; keep other args.
    """
    if len(local_cmd) < 2:
        raise CloudSSHError("Invalid local command list for remote mapping.")
    out = [cfg.remote_python, remote_main_py_posix(cfg)] + list(local_cmd[2:])
    return out


def build_remote_shell_command(remote_argv: Sequence[str], cfg: SSHConfig) -> str:
    """Single argument to `ssh ... '...'` executed by the remote login shell."""
    rp = shlex.quote(cfg.remote_root)
    inner = shlex.join(list(remote_argv))
    return f"cd {rp} && exec {inner}"


def delete_remote_run_dir(cfg: SSHConfig, remote_dir_posix: str) -> None:
    """
    Remove a single remote run tree created by the SSH queue runner.

    Only paths under ``<remote_root>/results/ssh_queue_runs/`` are allowed.
    """
    rd = remote_dir_posix.strip().rstrip("/")
    root = cfg.remote_root.strip().rstrip("/")
    if not rd.startswith(root + "/") and rd != root:
        raise CloudSSHError(f"Refusing to delete path outside OSR_SSH_REMOTE_ROOT: {remote_dir_posix!r}")
    tail = rd[len(root) :].lstrip("/")
    if not tail.startswith("results/ssh_queue_runs/"):
        raise CloudSSHError(
            f"Refusing to delete (expected under results/ssh_queue_runs/): {tail!r}"
        )
    quoted = shlex.quote(rd)
    cmd = [*cfg.ssh_base(), "bash", "-lc", f"rm -rf -- {quoted}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise CloudSSHError(
            f"Remote rm failed (rc={proc.returncode}): {proc.stderr or proc.stdout or ''}"
        )


def scp_pull_dir(cfg: SSHConfig, remote_dir_posix: str, local_dest: Path) -> None:
    """Recursive scp remote_dir_posix into local_dest.parent (creates local_dest basename)."""
    parent = local_dest.parent
    parent.mkdir(parents=True, exist_ok=True)
    if local_dest.exists():
        shutil.rmtree(local_dest, ignore_errors=True)
    src = f"{cfg.target()}:{remote_dir_posix}"
    cmd = [*cfg.scp_base(), "-r", src, str(parent)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise CloudSSHError(
            f"scp pull failed (rc={proc.returncode}): {proc.stderr or proc.stdout or ''}"
        )


def find_leaf_run_dir_with_model_weights(result_root: Path) -> Path:
    """Newest model_weights directory under result_root; return its parent (experiment run dir)."""
    best_parent: Optional[Path] = None
    best_mtime: float = 0.0
    for mw in result_root.rglob("model_weights"):
        if not mw.is_dir():
            continue
        try:
            st = mw.stat().st_mtime
        except OSError:
            continue
        if st >= best_mtime:
            best_mtime = st
            best_parent = mw.parent
    if best_parent is None:
        raise CloudSSHError(f"No model_weights directory under {result_root}")
    return best_parent.resolve()
