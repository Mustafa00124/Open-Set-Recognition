"""
Background runner for latent visualization jobs.

Reads a JSON spec containing the command and cwd, executes it, streams
stdout/stderr to a log file, and writes job status JSON for the UI.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path


CHILD = None
STOP_REQUESTED = False


def _utc_now():
    return datetime.utcnow().isoformat() + "Z"


def _write_status(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _handle_signal(_signum, _frame):
    global STOP_REQUESTED, CHILD
    STOP_REQUESTED = True
    if CHILD is not None and CHILD.poll() is None:
        try:
            CHILD.terminate()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, help="Path to job spec JSON")
    parser.add_argument("--status", required=True, help="Path to status JSON")
    parser.add_argument("--log", required=True, help="Path to stdout/stderr log")
    args = parser.parse_args()

    spec_path = Path(args.spec)
    status_path = Path(args.status)
    log_path = Path(args.log)

    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    cmd = spec["cmd"]
    cwd = spec["cwd"]
    job_id = spec.get("job_id", "unknown")

    _write_status(
        status_path,
        {
            "job_id": job_id,
            "state": "running",
            "started_at": _utc_now(),
            "runner_pid": os.getpid(),
            "cmd": cmd,
            "cwd": cwd,
        },
    )

    signal.signal(signal.SIGTERM, _handle_signal)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_signal)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    rc = 1
    state = "failed"
    global CHILD
    with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
        logf.write(f"[{_utc_now()}] Starting latent job: {' '.join(cmd)}\n")
        logf.flush()
        try:
            CHILD = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
            )
            rc = CHILD.wait()
            if STOP_REQUESTED:
                state = "stopped"
            else:
                state = "succeeded" if rc == 0 else "failed"
        except Exception as e:
            logf.write(f"[{_utc_now()}] Runner error: {e}\n")
            rc = 1
            state = "stopped" if STOP_REQUESTED else "failed"
        finally:
            logf.write(f"[{_utc_now()}] Job finished with state={state}, returncode={rc}\n")
            logf.flush()

    _write_status(
        status_path,
        {
            "job_id": job_id,
            "state": state,
            "returncode": rc,
            "started_at": spec.get("started_at"),
            "finished_at": _utc_now(),
            "runner_pid": os.getpid(),
            "cmd": cmd,
            "cwd": cwd,
            "log_path": str(log_path),
        },
    )

    return 0 if state == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
