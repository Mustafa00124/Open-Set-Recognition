"""Queue runner process-control services for Home.

This module starts, pauses, and resets queue runner processes without requiring
Streamlit. The Home page calls these functions from buttons; agents can call
the same functions after creating/enqueuing sweeps.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil

from dashboard import cloud_queues_local as cloud_ql
from dashboard import data


DASHBOARD_DIR = Path(__file__).resolve().parents[2]


def queue_runner_active():
    try:
        queues = list(data.load_queues() or [])
    except Exception:
        queues = []
    return any(str(q.get("status") or "").lower() == "running" for q in queues)


def start_queue_runner(queue_id, *, clear_preview_cache=None):
    """Spawn a separate process to run this queue."""
    if callable(clear_preview_cache):
        clear_preview_cache()
    runner_script = DASHBOARD_DIR / "runner.py"
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logs_dir = DASHBOARD_DIR / "queue_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    q = cloud_ql.get_cloud_queue(queue_id) if cloud_ql.is_cloud_queue_id(queue_id) else data.get_queue(queue_id)
    q = q or {}
    q_name = str(q.get("name") or queue_id)
    q_slug = "".join(ch if ch.isalnum() else "_" for ch in q_name).strip("_") or queue_id
    log_path = logs_dir / f"runner_{q_slug}.log"
    env["OSR_QUEUE_LOG_PATH"] = str(log_path)
    env["OSR_DELETE_SUCCESS_LOG"] = "1"

    runner_python = os.environ.get("OSR_RUNNER_PYTHON")
    if not runner_python:
        venv = os.environ.get("VIRTUAL_ENV")
        if venv:
            venv_python = Path(venv) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            if venv_python.exists():
                runner_python = str(venv_python)
    if not runner_python:
        runner_python = sys.executable

    if sys.platform == "win32":
        launcher_bat = logs_dir / f"launch_{q_slug}.bat"
        bat_lines = [
            "@echo off",
            f"cd /d \"{DASHBOARD_DIR}\"",
            f"\"{runner_python}\" \"{runner_script}\" --queue_id \"{queue_id}\"",
            "rem Exit 0 = queue finished all experiments cleanly.",
            "if errorlevel 1 (",
            "echo.",
            "echo Runner stopped before a clean finish. See queue_logs for this queue.",
            "pause",
            ")",
        ]
        launcher_bat.write_text("\r\n".join(bat_lines) + "\r\n", encoding="utf-8")
        subprocess.Popen(["cmd", "/c", "start", f"OSR Queue {str(queue_id)[:8]}", str(launcher_bat)], cwd=str(DASHBOARD_DIR), env=env)
        return {"runner_python": runner_python, "log_path": str(log_path), "launcher": str(launcher_bat)}

    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== Queue {queue_id} started at {datetime.now().isoformat()} ===\n")
    log_fh = open(log_path, "a", encoding="utf-8")
    subprocess.Popen(
        [runner_python, str(runner_script), "--queue_id", queue_id],
        cwd=str(DASHBOARD_DIR),
        env=env,
        start_new_session=True,
        stdout=log_fh,
        stderr=log_fh,
    )
    log_fh.close()
    return {"runner_python": runner_python, "log_path": str(log_path), "launcher": None}


def queue_play_updates(q):
    """Build queue updates for Play, preserving crash-recovery resume index."""
    try:
        resume_index = int(q.get("current_index") or 0)
    except (TypeError, ValueError):
        resume_index = 0
    should_resume = str(q.get("status") or "").lower() == "pending" and resume_index > 0
    updates = {
        "status": "running",
        "started_at": datetime.now().isoformat(),
        "current_index": resume_index if should_resume else 0,
        "current": None,
        "cancel_requested": False,
        "runner_pid": None,
    }
    if not should_resume:
        updates["completed"] = []
        updates["failed"] = []
    return updates


def terminate_runner_process_tree(runner_pid):
    """Stop queue runner and child processes best-effort."""
    if runner_pid is None:
        return
    try:
        proc = psutil.Process(int(runner_pid))
    except (psutil.NoSuchProcess, ValueError, TypeError):
        return
    targets = proc.children(recursive=True) + [proc]
    for target in targets:
        try:
            target.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(targets, timeout=10)
    for target in alive:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            pass


def reset_queue_to_idle(queue_id):
    """Kill runner, remove sweeps from this queue, clear results/progress."""
    if cloud_ql.is_cloud_queue_id(queue_id):
        q = cloud_ql.get_cloud_queue(queue_id)
        if q:
            terminate_runner_process_tree(q.get("runner_pid"))
            pf = q.get("progress_file")
            if pf:
                try:
                    Path(pf).unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            (DASHBOARD_DIR / f"current_progress_{queue_id}.json").unlink(missing_ok=True)
        except OSError:
            pass
        try:
            data.clear_queue_results(queue_id)
        except Exception:
            pass
        cloud_ql.update_cloud_queue(
            queue_id,
            status="idle",
            sweep_ids=[],
            current_index=0,
            current=None,
            current_sweep_id=None,
            current_exp_index=None,
            progress_file=None,
            runner_pid=None,
            cancel_requested=False,
            started_at=None,
            ended_at=None,
            completed=[],
            failed=[],
        )
        return

    q = data.get_queue(queue_id)
    if q:
        terminate_runner_process_tree(q.get("runner_pid"))
        pf = q.get("progress_file")
        if pf:
            try:
                Path(pf).unlink(missing_ok=True)
            except OSError:
                pass
    try:
        (DASHBOARD_DIR / f"current_progress_{queue_id}.json").unlink(missing_ok=True)
    except OSError:
        pass
    data.update_queue(
        queue_id,
        status="idle",
        sweep_ids=[],
        current_index=0,
        current=None,
        progress_file=None,
        runner_pid=None,
        cancel_requested=False,
        started_at=None,
        ended_at=None,
        completed=[],
        failed=[],
    )


def read_progress(queue_id):
    path = DASHBOARD_DIR / f"current_progress_{queue_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
