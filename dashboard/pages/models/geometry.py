"""Workspace-wide learned-representation geometry runner for the Models page."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import streamlit as st

try:
    import psutil
except Exception:
    psutil = None

from dashboard.model_bank import (
    MB_FIXED_DATADIR,
    MB_FIXED_DEVICE,
    WORKSPACE_CONFIGS,
    _pid_alive,
    _read_log_tail,
    discover_model_runs,
    format_hparams_line,
    format_known_label,
    latent_metrics_json_path,
    normalize_result_dir,
)

MODEL_GEOM_QUEUE_LABELS = ("Queue A", "Queue B", "Queue C", "Queue D")
MODEL_GEOM_QUEUE_DIR = Path(__file__).resolve().parents[2] / "runtime" / "model_geometry_queues"
MODEL_GEOM_RUNNER_SPACES = ("penultimate", "classifier", "circuit")
MODEL_GEOM_SPACE_LABELS = {
    "penultimate": "Penultimate",
    "classifier": "Circuit",
    "circuit": "Circuit",
}
MODEL_GEOM_METRIC_GROUPS = {
    "inter_centroid_geometry": {
        "label": "Inter-centroid geometry",
        "keys": (
            "inter_centroid_euclidean_mean",
            "inter_centroid_euclidean_min",
            "inter_centroid_angular_deg_mean",
            "inter_centroid_angular_deg_min",
            "inter_centroid_distance",
            "min_centroid_distance",
        ),
    },
    "prototype_geometry": {
        "label": "Prototype geometry",
        "keys": (
            "prototype_euclidean_mean",
            "prototype_euclidean_min",
            "prototype_angular_deg_mean",
            "prototype_angular_deg_min",
        ),
    },
}


def _run_label(run: Any) -> str:
    known = format_known_label(run.known_folder)
    hp = format_hparams_line(run.hparams_ordered)
    return (
        f"{run.dataset} | {run.path_method} | {run.model} | {run.optimizer} | "
        f"epochs {run.epochs} | known {known} | {hp}"
    )


@st.cache_resource(show_spinner=False, ttl=30)
def _cached_model_runs(project_root_text: str) -> list[Any]:
    return discover_model_runs(Path(project_root_text))


def _metric_cmd(project_root: Path, run: Any, spaces: Iterable[str], metric_keys: Iterable[str]) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "geometric.rerun",
        "--run_dir",
        str(run.base_dir),
        "--datadir",
        MB_FIXED_DATADIR,
        "--device",
        MB_FIXED_DEVICE,
        "--spaces",
        *[str(s) for s in spaces],
    ]
    for key in metric_keys:
        key = str(key).strip()
        if key:
            cmd.extend(["--metric", key])
    return cmd


def _read_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _queue_slot_path(slot_index: int, filename: str) -> Path:
    return MODEL_GEOM_QUEUE_DIR / f"q{slot_index + 1}" / filename


def _queue_read_json(path: str | Path | None) -> dict[str, Any]:
    data = _read_json(path)
    return data if isinstance(data, dict) else {}


def _queue_write_json(path: str | Path | None, payload: dict[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _queue_pid_alive(pid: Any) -> bool:
    try:
        pid_i = int(pid)
    except Exception:
        return False
    if pid_i <= 0:
        return False
    if psutil is not None:
        try:
            return psutil.pid_exists(pid_i)
        except Exception:
            pass
    return _pid_alive(pid_i)


def _queue_kill_pid(pid: Any) -> None:
    try:
        pid_i = int(pid)
    except Exception:
        return
    if pid_i <= 0:
        return
    if psutil is not None:
        try:
            proc = psutil.Process(pid_i)
            targets = proc.children(recursive=True) + [proc]
            for target in targets:
                try:
                    target.terminate()
                except Exception:
                    pass
            try:
                psutil.wait_procs(targets, timeout=5)
            except Exception:
                pass
            for target in targets:
                try:
                    if target.is_running():
                        target.kill()
                except Exception:
                    pass
            return
        except Exception:
            pass
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid_i), "/T", "/F"], check=False)


def _ensure_queue_slots() -> list[dict[str, str]]:
    slots = []
    for idx, label in enumerate(MODEL_GEOM_QUEUE_LABELS):
        slot_dir = MODEL_GEOM_QUEUE_DIR / f"q{idx + 1}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        state_path = _queue_slot_path(idx, "state.json")
        slot = {
            "queue_label": label,
            "state_path": str(state_path),
            "progress_path": str(_queue_slot_path(idx, "progress.json")),
            "log_path": str(_queue_slot_path(idx, "queue.log")),
            "launcher_path": str(_queue_slot_path(idx, "launch.py")),
            "bat_path": str(_queue_slot_path(idx, "launch.bat")),
        }
        if not state_path.exists():
            _queue_write_json(
                state_path,
                {
                    "status": "idle",
                    "queue_label": label,
                    "label": "No job",
                    "task_kind": "model_geometry",
                    "job_count": 0,
                    "pending_jobs": [],
                    "completed_jobs": [],
                    "failed_jobs": [],
                    "log_path": slot["log_path"],
                    "progress_path": slot["progress_path"],
                },
            )
        slots.append(slot)
    st.session_state["_model_geom_queue_slots"] = slots
    return slots


def _queue_slot_state(slot: dict[str, str]) -> dict[str, Any]:
    state = _queue_read_json(slot.get("state_path"))
    status = str(state.get("status") or "idle").strip().lower()
    if status in {"launching", "running"} and not _queue_pid_alive(state.get("pid")):
        started = state.get("started_at")
        grace = False
        if status == "launching" and started:
            try:
                grace = (datetime.now() - datetime.fromisoformat(str(started))).total_seconds() < 120
            except Exception:
                grace = False
        if not grace:
            state["status"] = "failed"
            state.setdefault("ended_at", datetime.now().isoformat(timespec="seconds"))
            state.setdefault("error", "Job process is no longer running.")
            _queue_write_json(slot.get("state_path"), state)
    return state


def _queue_status_color(status: str) -> tuple[str, str, str]:
    colors = {
        "idle": ("#1a2a3d", "#2d3d5a", "#60a5fa"),
        "pending": ("#3d3500", "#5c4d00", "#facc15"),
        "launching": ("#3d3500", "#5c4d00", "#facc15"),
        "running": ("#1a3d1a", "#2d5a2d", "#4ade80"),
        "completed": ("#122b1b", "#1f5f36", "#34d399"),
        "completed_with_failures": ("#3d3500", "#5c4d00", "#facc15"),
        "failed": ("#2b1515", "#5a2d2d", "#f87171"),
        "cancelled": ("#2b1515", "#5a2d2d", "#f87171"),
    }
    return colors.get(str(status or "idle").lower(), ("#2a2a2a", "#3d3d3d", "#94a3b8"))


def _queue_pct(done: Any, total: Any) -> int:
    try:
        done_i = max(int(done or 0), 0)
        total_i = max(int(total or 0), 0)
    except Exception:
        return 0
    if total_i <= 0:
        return 0
    return max(0, min(100, round(100 * done_i / total_i)))


def _queue_bar_html(label: str, done: Any, total: Any, *, fill: str, text: str | None = None) -> str:
    pct = _queue_pct(done, total)
    text = text if text is not None else (f"{done}/{total}" if total else "-")
    return (
        "<div style='margin-top:6px;'>"
        "<div style='display:flex;justify-content:space-between;gap:8px;font-size:0.72rem;color:rgba(255,255,255,0.85);'>"
        f"<span>{html.escape(str(label))}</span><span>{html.escape(str(text))}</span></div>"
        "<div style='margin-top:4px;height:7px;background:rgba(255,255,255,0.12);border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);'>"
        f"<div style='height:100%;width:{pct}%;background:{fill};opacity:0.95;'></div>"
        "</div></div>"
    )


def _queue_progress_values(state: dict[str, Any], progress: dict[str, Any]) -> tuple[str, int, int, str]:
    unit_label = str(state.get("job_unit") or "job(s)")
    status = str(state.get("status") or "idle").lower()
    if status == "pending":
        queued = int(state.get("pending_count") or len(state.get("pending_jobs") or []) or 0)
        return "Queued", queued, queued, f"{queued} {unit_label} queued"
    total = int(progress.get("job_total") or progress.get("total") or state.get("job_count") or 0)
    current = int(progress.get("job_index") or progress.get("current") or state.get("current_job_index") or 0)
    if status == "completed" and total:
        current = total
    stage = str(progress.get("stage_label") or state.get("stage_label") or status.replace("_", " ").title())
    current_label = str(progress.get("current_label") or state.get("current_job_label") or "").strip()
    bits = [stage]
    if total:
        bits.append(f"{unit_label} {min(current, total)}/{total}")
    if current_label:
        bits.append(current_label)
    return "Job progress", current, total, " | ".join(bits)


def _queue_jobs_pending(slot_index: int, jobs: list[dict[str, Any]], *, label: str, meta: dict[str, Any] | None = None) -> None:
    slots = _ensure_queue_slots()
    slot = slots[slot_index]
    state = _queue_slot_state(slot)
    if str(state.get("status") or "").lower() in {"launching", "running"}:
        raise RuntimeError(f"{MODEL_GEOM_QUEUE_LABELS[slot_index]} is busy. Pick an idle queue or wait.")
    pending_jobs = list(state.get("pending_jobs") or [])

    def _job_key(job: dict[str, Any]) -> tuple[str, str]:
        try:
            payload = json.dumps(job.get("argv") or [], sort_keys=True, default=str)
        except Exception:
            payload = str(job.get("argv") or [])
        return str(job.get("label") or ""), payload

    existing = {_job_key(job) for job in pending_jobs if isinstance(job, dict)}
    for job in jobs:
        key = _job_key(job)
        if key not in existing:
            pending_jobs.append(job)
            existing.add(key)
    meta = dict(meta or {})
    _queue_write_json(
        slot.get("state_path"),
        {
            "status": "pending",
            "queue_label": slot["queue_label"],
            "task_kind": "model_geometry",
            "label": str(label)[:220],
            **meta,
            "pending_jobs": pending_jobs,
            "pending_count": len(pending_jobs),
            "job_count": len(pending_jobs),
            "current_job_index": 0,
            "current_job_label": None,
            "completed_jobs": [],
            "failed_jobs": [],
            "log_path": slot["log_path"],
            "progress_path": slot["progress_path"],
            "launcher_path": slot["launcher_path"],
        },
    )
    Path(slot["progress_path"]).write_text("", encoding="utf-8")


def _queue_launcher_script_text(
    *,
    project_root: Path,
    state_path: Path,
    progress_path: Path,
    log_path: Path,
    jobs: list[dict[str, Any]],
    queue_label: str,
    launch_label: str,
) -> str:
    jobs_blob = json.dumps(jobs, ensure_ascii=False)
    return "\n".join(
        [
            "from __future__ import annotations",
            "import json, os, subprocess, sys",
            "from datetime import datetime",
            "from pathlib import Path",
            f"PROJECT_ROOT = Path({str(project_root)!r})",
            f"STATE_PATH = Path({str(state_path)!r})",
            f"PROGRESS_PATH = Path({str(progress_path)!r})",
            f"LOG_PATH = Path({str(log_path)!r})",
            f"JOBS = json.loads({jobs_blob!r})",
            f"QUEUE_LABEL = {queue_label!r}",
            f"LAUNCH_LABEL = {launch_label!r}",
            "def _stamp(): return datetime.now().isoformat(timespec='seconds')",
            "def _read(path):",
            "    try: return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}",
            "    except Exception: return {}",
            "def _write(path, payload):",
            "    path.parent.mkdir(parents=True, exist_ok=True)",
            "    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')",
            "def _merge(**updates):",
            "    state = _read(STATE_PATH)",
            "    state.update(updates)",
            "    _write(STATE_PATH, state)",
            "    return state",
            "def _progress(**updates):",
            "    payload = {'task': 'model_geometry', 'queue_label': QUEUE_LABEL, 'launch_label': LAUNCH_LABEL}",
            "    payload.update(updates)",
            "    _write(PROGRESS_PATH, payload)",
            "    _merge(progress=payload, stage=payload.get('stage'), stage_label=payload.get('stage_label'))",
            "def main():",
            "    total = len(JOBS)",
            "    completed, failed = [], []",
            "    _merge(status='running', pid=os.getpid(), task_kind='model_geometry', label=LAUNCH_LABEL, job_count=total, current_job_index=0, current_job_label=(JOBS[0].get('label') if JOBS else None), completed_jobs=[], failed_jobs=[], pending_jobs=[], started_at=_stamp(), ended_at=None, error=None, exit_code=None)",
            "    print(f'Starting {LAUNCH_LABEL} ({total} job(s))', flush=True)",
            "    print(f'Log file: {LOG_PATH}', flush=True)",
            "    with open(LOG_PATH, 'a', encoding='utf-8') as log_fh:",
            "        log_fh.write(f'\\n=== {LAUNCH_LABEL} started at {_stamp()} ===\\n')",
            "        log_fh.flush()",
            "        for idx, job in enumerate(JOBS):",
            "            label = str(job.get('label') or f'Job {idx + 1}')",
            "            argv = [str(part) for part in (job.get('argv') or [])]",
            "            print(f'[{idx + 1}/{total}] {label}', flush=True)",
            "            print(' '.join(argv), flush=True)",
            "            _merge(status='running', current_job_index=idx + 1, current_job_label=label, completed_jobs=completed, failed_jobs=failed, pending_jobs=[])",
            "            _progress(stage='running', stage_label='Running', job_index=idx + 1, job_total=total, current=idx + 1, total=total, current_label=label, completed=len(completed), failed=len(failed))",
            "            env = dict(os.environ)",
            "            env['PYTHONUNBUFFERED'] = '1'",
            "            env.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')",
            "            rc = subprocess.run(argv, cwd=str(PROJECT_ROOT), stdout=log_fh, stderr=log_fh, stdin=subprocess.DEVNULL, env=env).returncode",
            "            if rc != 0:",
            "                failed_job = dict(job)",
            "                failed_job['returncode'] = int(rc)",
            "                failed.append(failed_job)",
            "                _merge(status='failed', current_job_index=idx + 1, current_job_label=label, completed_jobs=completed, failed_jobs=failed, pending_jobs=[], ended_at=_stamp(), exit_code=int(rc), error=f'Job {idx + 1}/{total} failed with exit code {rc}.')",
            "                _progress(stage='failed', stage_label='Failed', job_index=idx + 1, job_total=total, current=idx + 1, total=total, current_label=label, completed=len(completed), failed=len(failed))",
            "                return int(rc)",
            "            completed.append(job)",
            "            log_fh.flush()",
            "    _merge(status='completed', current_job_index=total, current_job_label=(JOBS[-1].get('label') if JOBS else None), completed_jobs=completed, failed_jobs=failed, pending_jobs=[], ended_at=_stamp(), exit_code=0, error=None)",
            "    _progress(stage='completed', stage_label='Completed', job_index=total, job_total=total, current=total, total=total, current_label=(JOBS[-1].get('label') if JOBS else None), completed=len(completed), failed=len(failed))",
            "    print(f'Completed {LAUNCH_LABEL}', flush=True)",
            "    return 0",
            "if __name__ == '__main__': raise SystemExit(main())",
            "",
        ]
    )


def _launch_pending_queue(project_root: Path, slot_index: int) -> None:
    slots = _ensure_queue_slots()
    slot = slots[slot_index]
    state = _queue_slot_state(slot)
    jobs = list(state.get("pending_jobs") or [])
    if not jobs:
        raise RuntimeError("No queued jobs were found in this queue.")
    log_path = Path(slot["log_path"])
    progress_path = Path(slot["progress_path"])
    launcher_path = Path(slot["launcher_path"])
    log_path.write_text("", encoding="utf-8")
    progress_path.write_text("", encoding="utf-8")
    label = str(state.get("label") or f"{len(jobs)} model geometry job(s)")[:220]
    _queue_write_json(
        slot["state_path"],
        {
            **state,
            "status": "launching",
            "label": label,
            "cmd_display": " && ".join(subprocess.list2cmdline([str(part) for part in job.get("argv", [])]) for job in jobs),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "job_count": len(jobs),
            "current_job_index": 0,
            "current_job_label": str(jobs[0].get("label") or "Job 1") if jobs else None,
            "completed_jobs": [],
            "failed_jobs": [],
            "log_path": str(log_path),
            "progress_path": str(progress_path),
            "launcher_path": str(launcher_path),
        },
    )
    launcher_path.write_text(
        _queue_launcher_script_text(
            project_root=project_root,
            state_path=Path(slot["state_path"]),
            progress_path=progress_path,
            log_path=log_path,
            jobs=jobs,
            queue_label=slot["queue_label"],
            launch_label=label,
        ),
        encoding="utf-8",
    )
    if sys.platform == "win32":
        bat_path = Path(slot["bat_path"])
        bat_path.write_text(
            "\r\n".join(
                [
                    "@echo off",
                    f"cd /d \"{project_root}\"",
                    subprocess.list2cmdline([sys.executable, "-u", str(launcher_path)]),
                    "if errorlevel 1 (",
                    "echo.",
                    "echo Model geometry runner stopped before a clean finish.",
                    "pause",
                    ")",
                ]
            )
            + "\r\n",
            encoding="utf-8",
        )
        subprocess.Popen(["cmd", "/c", "start", f"Model Geometry {slot_index + 1}", str(bat_path)], cwd=str(project_root))
    else:
        with log_path.open("a", encoding="utf-8") as lf:
            subprocess.Popen(
                [sys.executable, "-u", str(launcher_path)],
                cwd=str(project_root),
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                close_fds=False,
                start_new_session=True,
            )


def _reset_queue(slot_index: int) -> None:
    slots = _ensure_queue_slots()
    slot = slots[slot_index]
    state = _queue_slot_state(slot)
    if str(state.get("status") or "").lower() in {"launching", "running"}:
        _queue_kill_pid(state.get("pid"))
    _queue_write_json(
        slot["state_path"],
        {
            "status": "idle",
            "queue_label": slot["queue_label"],
            "task_kind": "model_geometry",
            "label": "No job",
            "job_count": 0,
            "job_unit": "model runs",
            "metric_groups": [],
            "metric_keys": [],
            "metric_summary": None,
            "pending_jobs": [],
            "pending_count": 0,
            "completed_jobs": [],
            "failed_jobs": [],
            "current_job_index": 0,
            "current_job_label": None,
            "pid": None,
            "started_at": None,
            "ended_at": None,
            "exit_code": None,
            "error": None,
            "log_path": slot["log_path"],
            "progress_path": slot["progress_path"],
            "launcher_path": slot["launcher_path"],
        },
    )
    for path_key in ("progress_path", "log_path", "launcher_path", "bat_path"):
        try:
            Path(slot[path_key]).write_text("", encoding="utf-8")
        except Exception:
            pass


def _retry_failed_queue(slot_index: int) -> None:
    slots = _ensure_queue_slots()
    state = _queue_slot_state(slots[slot_index])
    failed = list(state.get("failed_jobs") or [])
    if not failed:
        raise RuntimeError("No failed jobs are available to rerun.")
    _queue_jobs_pending(slot_index, failed, label=f"Retry failed | {len(failed)} job(s)")


def _poll_model_geometry_queues() -> None:
    slots = _ensure_queue_slots()
    if any(str(_queue_slot_state(slot).get("status") or "").lower() in {"launching", "running"} for slot in slots):
        try:
            from streamlit_autorefresh import st_autorefresh

            st_autorefresh(interval=4000, key="models_geom_queue_autorefresh")
        except Exception:
            pass


def _render_queue_cards(project_root: Path) -> None:
    _poll_model_geometry_queues()
    st.markdown("### Queues")
    head_cols = st.columns([3, 1])
    with head_cols[0]:
        st.caption("Each queue holds learned-representation geometry jobs and launches in an external terminal.")
    with head_cols[1]:
        if st.button("Refresh", key="models_geom_queue_refresh", use_container_width=True):
            st.rerun()

    slots = _ensure_queue_slots()
    if "models_geom_queue_expanded_id" not in st.session_state:
        st.session_state["models_geom_queue_expanded_id"] = None
    expanded_id = st.session_state.get("models_geom_queue_expanded_id")
    queue_cols = st.columns(4)
    for idx, slot in enumerate(slots):
        with queue_cols[idx]:
            state = _queue_slot_state(slot)
            progress = _queue_read_json(slot.get("progress_path")) or state.get("progress") or {}
            status = str(state.get("status") or "idle").strip().lower()
            if status not in {"idle", "pending", "launching", "running", "completed", "completed_with_failures", "failed", "cancelled"}:
                status = "idle"
            bg, border, accent = _queue_status_color(status)
            progress_label, current, total, progress_text = _queue_progress_values(state, progress)
            progress_pct = _queue_pct(current, total) if status != "completed" else 100
            completed = len(state.get("completed_jobs") or [])
            failed = len(state.get("failed_jobs") or [])
            jobs_total = int(state.get("job_count") or len(state.get("pending_jobs") or []) or completed + failed or 0)
            unit_label = str(state.get("job_unit") or "jobs")
            metric_summary = str(state.get("metric_summary") or "").strip()
            metric_line = (
                f"<div style='font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;'>Metrics: {html.escape(metric_summary)}</div>"
                if metric_summary
                else ""
            )
            summary = str(state.get("label") or "No job")
            current_line = str(state.get("current_job_label") or progress.get("current_label") or progress_text or "No progress yet")
            st.markdown(
                (
                    f"<div style='background:{bg};border:1px solid {border};border-radius:10px;padding:12px 14px;margin-bottom:8px;position:relative;overflow:hidden;'>"
                    f"<div style='position:absolute;left:0;top:0;bottom:0;width:{progress_pct}%;background:{accent};opacity:0.18;'></div>"
                    "<div style='position:relative;z-index:1;'>"
                    "<div style='display:flex;justify-content:space-between;gap:8px;align-items:center;'>"
                    f"<div style='font-weight:700'>{html.escape(MODEL_GEOM_QUEUE_LABELS[idx])}</div>"
                    f"<div style='font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:{accent};background:rgba(0,0,0,0.24);padding:2px 8px;border-radius:999px;'>{html.escape(status.replace('_', ' ').title())}</div>"
                    "</div>"
                    f"<div style='margin-top:6px;font-size:0.82rem;color:rgba(255,255,255,0.92);'>{html.escape(summary)}</div>"
                    f"<div style='font-size:0.8rem;color:rgba(255,255,255,0.9);margin-top:4px;'>Model runs: {completed + failed}/{jobs_total or '-'}</div>"
                    f"{metric_line}"
                    f"<div style='font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;'>Current: {html.escape(current_line)}</div>"
                    f"{_queue_bar_html(progress_label, current, total, fill=accent, text=progress_text)}"
                    "</div></div>"
                ),
                unsafe_allow_html=True,
            )
            is_expanded = expanded_id == idx
            if st.button("Collapse" if is_expanded else "Expand", key=f"models_geom_queue_toggle_{idx}", use_container_width=True):
                st.session_state["models_geom_queue_expanded_id"] = None if is_expanded else idx
                st.rerun()
            if status == "pending" and state.get("pending_jobs"):
                if st.button("Play", key=f"models_geom_queue_play_{idx}", use_container_width=True, type="primary"):
                    _launch_pending_queue(project_root, idx)
                    st.rerun()
            elif status in {"launching", "running"} and state.get("pid"):
                if st.button("Pause", key=f"models_geom_queue_pause_{idx}", use_container_width=True, type="primary"):
                    _queue_kill_pid(state.get("pid"))
                    state.update(status="cancelled", ended_at=datetime.now().isoformat(timespec="seconds"), exit_code=-1, error="Cancelled from dashboard.")
                    _queue_write_json(slot["state_path"], state)
                    st.rerun()

    expanded_slot = slots[expanded_id] if isinstance(expanded_id, int) and 0 <= expanded_id < len(slots) else None
    if expanded_slot is None:
        return
    state = _queue_slot_state(expanded_slot)
    progress = _queue_read_json(expanded_slot.get("progress_path")) or state.get("progress") or {}
    status = str(state.get("status") or "idle").strip().lower()
    completed_rows = list(state.get("completed_jobs") or [])
    failed_rows = list(state.get("failed_jobs") or [])
    with st.container(border=True):
        top = st.columns([4, 1, 1, 1, 1])
        with top[0]:
            st.markdown(f"**{MODEL_GEOM_QUEUE_LABELS[expanded_id]}**")
            st.caption(str(state.get("label") or "No job"))
        with top[1]:
            st.caption(f"Status: {status.replace('_', ' ').title()}")
        with top[2]:
            if st.button("Collapse", key=f"models_geom_queue_collapse_{expanded_id}", use_container_width=True):
                st.session_state["models_geom_queue_expanded_id"] = None
                st.rerun()
        with top[3]:
            if status == "pending" and state.get("pending_jobs"):
                if st.button("Play", key=f"models_geom_queue_play_detail_{expanded_id}", use_container_width=True, type="primary"):
                    _launch_pending_queue(project_root, expanded_id)
                    st.rerun()
            elif status in {"failed", "completed_with_failures"} and failed_rows:
                if st.button("Rerun failed", key=f"models_geom_queue_retry_{expanded_id}", use_container_width=True, type="primary"):
                    _retry_failed_queue(expanded_id)
                    st.rerun()
            elif status in {"launching", "running"} and state.get("pid"):
                if st.button("Pause", key=f"models_geom_queue_pause_detail_{expanded_id}", use_container_width=True, type="primary"):
                    _queue_kill_pid(state.get("pid"))
                    state.update(status="cancelled", ended_at=datetime.now().isoformat(timespec="seconds"), exit_code=-1, error="Cancelled from dashboard.")
                    _queue_write_json(expanded_slot["state_path"], state)
                    st.rerun()
        with top[4]:
            if status != "idle":
                if st.button("Reset queue", key=f"models_geom_queue_reset_{expanded_id}", use_container_width=True):
                    _reset_queue(expanded_id)
                    st.rerun()

        tab_running, tab_completed = st.tabs(["Running jobs", "Completed runs"])
        with tab_running:
            info_cols = st.columns(2)
            with info_cols[0]:
                st.caption("Task: Learned representation geometry")
                if state.get("metric_summary"):
                    st.caption(f"Metrics: {state.get('metric_summary')}")
                st.caption(f"Stage: {state.get('stage_label') or progress.get('stage_label') or '-'}")
                st.caption(f"Started: {state.get('started_at') or '-'}")
                st.caption(f"PID: {state.get('pid') or '-'}")
            with info_cols[1]:
                st.caption(f"Log: {expanded_slot.get('log_path') or '-'}")
                st.caption(f"Progress: {expanded_slot.get('progress_path') or '-'}")
                st.caption(f"Launcher: {expanded_slot.get('launcher_path') or '-'}")
                if state.get("ended_at"):
                    st.caption(f"Ended: {state.get('ended_at')}")
                if state.get("exit_code") is not None:
                    st.caption(f"Exit code: {state.get('exit_code')}")
            if state.get("error"):
                st.error(str(state.get("error")))
            if state.get("cmd_display"):
                with st.expander("Command", expanded=False):
                    st.code(str(state["cmd_display"]), language="text")
            tail = _read_log_tail(str(expanded_slot.get("log_path") or ""), max_chars=5000)
            with st.expander("Log tail", expanded=status in {"failed", "cancelled"}):
                st.code(tail or "(log is empty so far)", language="text")
        with tab_completed:
            if not completed_rows and not failed_rows:
                st.caption("No completed or failed jobs yet.")
            if completed_rows:
                st.caption(f"Completed: {len(completed_rows)}")
                for i, job in enumerate(completed_rows, 1):
                    st.caption(f"{i}. {job.get('label') or f'Job {i}'}")
            if failed_rows:
                st.caption(f"Failed: {len(failed_rows)}")
                for i, job in enumerate(failed_rows, 1):
                    st.caption(f"{i}. {job.get('label') or f'Job {i}'}")


def _sidebar_single_pill(label: str, options: list[str], key: str, *, format_func=None) -> str:
    if not options:
        return ""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    if hasattr(st, "pills"):
        selected = st.pills(
            label,
            options=options,
            selection_mode="single",
            key=key,
            format_func=format_func,
        )
        if selected in options:
            return str(selected)
        return str(st.session_state.get(key) or options[0])
    return str(
        st.selectbox(
            label,
            options=options,
            index=options.index(st.session_state[key]),
            key=key,
            format_func=format_func,
        )
    )


def _sidebar_multi_pills(
    label: str,
    options: list[str],
    key: str,
    *,
    default: list[str] | None = None,
    format_func=None,
    allow_empty: bool = False,
    include_select_all: bool = False,
) -> list[str]:
    if not options:
        st.caption(f"{label}: no options available.")
        st.session_state[key] = []
        return []
    all_label = "Select all"
    display_options = [all_label, *options] if include_select_all else list(options)
    fallback_source = default if default is not None else options
    fallback = [opt for opt in fallback_source if opt in options]
    if not fallback and not allow_empty:
        fallback = list(options)
    if include_select_all and fallback and len(fallback) == len(options):
        fallback_display = [all_label]
    else:
        fallback_display = [opt for opt in fallback if opt in options]
    def _fmt(opt: Any) -> Any:
        if include_select_all and str(opt) == all_label:
            return all_label
        if format_func is None:
            return opt
        return format_func(opt)

    current = st.session_state.get(key)
    if include_select_all:
        if current == all_label:
            current = [all_label]
        if not isinstance(current, list) or any(item not in display_options for item in current):
            st.session_state[key] = list(fallback_display)
    elif not isinstance(current, list) or any(item not in options for item in current):
        st.session_state[key] = list(fallback)
    if hasattr(st, "pills"):
        selected = st.pills(
            label,
            options=display_options,
            selection_mode="multi",
            key=key,
            format_func=_fmt,
        )
        if isinstance(selected, list):
            if include_select_all and all_label in selected:
                return list(options)
            if selected or allow_empty:
                return [str(item) for item in selected]
        if allow_empty:
            return []
        if isinstance(selected, list) and selected:
            return [str(item) for item in selected]
        return [str(item) for item in (st.session_state.get(key) or fallback)]
    if include_select_all:
        select_all = st.checkbox(
            f"{label} - select all",
            value=bool(fallback) and len(fallback) == len(options),
            key=f"{key}__select_all",
        )
        if select_all:
            st.session_state[key] = list(options)
            return list(options)
    selected = st.multiselect(
        label,
        options=options,
        default=st.session_state.get(key) or fallback,
        key=key,
        format_func=_fmt,
    )
    if allow_empty:
        return [str(item) for item in selected]
    return [str(item) for item in (selected or fallback)]


def _cache_rows(project_root: Path, runs: list[Any]) -> list[dict[str, Any]]:
    rows = []
    for run in sorted(runs, key=_run_label):
        cached = sum(1 for seed in run.seeds if latent_metrics_json_path(project_root, run, seed))
        total = len(run.seeds or ())
        rows.append(
            {
                "Dataset": run.dataset,
                "Method": run.path_method,
                "Model": run.model,
                "Known": format_known_label(run.known_folder),
                "Hyperparameters": format_hparams_line(run.hparams_ordered),
                "Seeds cached": f"{cached}/{total}",
                "Run dir": str(run.base_dir),
            }
        )
    return rows


def _metric_label_map() -> dict[str, dict[str, str]]:
    try:
        from geometric import learned_metrics as ga
    except Exception:
        return {}
    return {
        "penultimate": {k: v for k, v in getattr(ga, "LATENT_SPACE_METRIC_ROWS", ())},
        "classifier": {k: v for k, v in getattr(ga, "CLASSIFIER_SCALAR_ROWS", ())},
        "circuit": {
            **{k: v for k, v in getattr(ga, "CLASSIFIER_SCALAR_ROWS", ())},
            "gated_pattern_count": "Gated pattern count",
            "weight_entropy": "Weight entropy",
        },
    }


def _metric_group_options() -> list[str]:
    try:
        from geometric import rerun as geometric_rerun

        section_metrics = getattr(geometric_rerun, "SECTION_METRICS", {})
    except Exception:
        section_metrics = {}
    grouped_keys = {key for spec in MODEL_GEOM_METRIC_GROUPS.values() for key in spec["keys"]}
    options: list[str] = []

    def add(option: str) -> None:
        if option and option not in options:
            options.append(option)

    for key in section_metrics.get("penultimate", []):
        key = str(key)
        if key in grouped_keys:
            if key.startswith("inter_centroid") or key in {"inter_centroid_distance", "min_centroid_distance"}:
                add("inter_centroid_geometry")
        else:
            add(key)
    for key in section_metrics.get("classifier", []):
        key = str(key)
        if key in grouped_keys:
            if key.startswith("prototype_"):
                add("prototype_geometry")
        else:
            add(key)
    for key in section_metrics.get("circuit", []):
        add(str(key))
    return options


def _expand_metric_groups(metric_groups: Iterable[str]) -> list[str]:
    out: list[str] = []
    for group in metric_groups or []:
        group = str(group).strip()
        keys = MODEL_GEOM_METRIC_GROUPS.get(group, {}).get("keys", (group,))
        for key in keys:
            key = str(key)
            if key and key not in out:
                out.append(key)
    return out


def _metric_spaces_for_keys(metric_keys: Iterable[str]) -> list[str]:
    keys = {str(k).strip() for k in metric_keys or [] if str(k).strip()}
    if not keys:
        return list(MODEL_GEOM_RUNNER_SPACES)
    try:
        from geometric import rerun as geometric_rerun

        section_metrics = getattr(geometric_rerun, "SECTION_METRICS", {})
    except Exception:
        section_metrics = {}
    out: list[str] = []
    for section in MODEL_GEOM_RUNNER_SPACES:
        section_set = {str(k) for k in section_metrics.get(section, [])}
        if keys & section_set:
            out.append(section)
    return out or list(MODEL_GEOM_RUNNER_SPACES)


def _metric_category(metric_key: str) -> str:
    key = str(metric_key)
    if key.startswith("prototype_") or key.startswith("weight_") or key == "condition_number" or key in {"gated_pattern_count", "weight_entropy"}:
        return "Circuit"
    if key in {
        "within_class_spread",
        "within_class_spread_macro",
        "within_class_spread_by_class",
    } or "intra" in key or "spread" in key or "density" in key or "intrinsic_dimension" in key:
        return "Intra-class"
    if (
        key.startswith("inter_centroid")
        or key in {"inter_centroid_distance", "min_centroid_distance", "separation_ratio"}
        or "neighborhood_purity" in key
        or "class_margin" in key
        or "purity_gain" in key
    ):
        return "Inter-class"
    if "isotropy" in key or "participation" in key or "jacobian" in key:
        return "Intra-class"
    return "Intra-class"


def _metric_display_label(metric_key: str, label_map: dict[str, dict[str, str]], spaces: list[str]) -> str:
    grouped = MODEL_GEOM_METRIC_GROUPS.get(str(metric_key))
    if grouped:
        return f"{_metric_category(str(metric_key))}: {grouped['label']}"
    labels = []
    for space in spaces:
        label = label_map.get(str(space), {}).get(str(metric_key))
        if label and label not in labels:
            labels.append(label)
    label = labels[0] if labels else str(metric_key)
    return f"{_metric_category(str(metric_key))}: {label}"


def _has_computed_value(section_payload: Any, metric_key: str) -> bool:
    if not isinstance(section_payload, dict) or metric_key not in section_payload:
        return False
    value = section_payload.get(metric_key)
    if value is None:
        return False
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list):
        return bool(value)
    return True


def _metric_coverage_rows(project_root: Path, runs: list[Any], spaces: list[str], selected_metrics: list[str]) -> list[dict[str, Any]]:
    try:
        from geometric import rerun as geometric_rerun

        section_metrics = getattr(geometric_rerun, "SECTION_METRICS", {})
    except Exception:
        section_metrics = {}
    label_map = _metric_label_map()
    selected_set = {str(m) for m in selected_metrics if str(m).strip()}
    total_runs = len(runs)
    total_seeds = sum(len(run.seeds or ()) for run in runs)
    model_hits_by_metric: dict[tuple[str, str], int] = {}
    seed_hits_by_metric: dict[tuple[str, str], int] = {}
    for run in runs:
        run_metric_hits: set[tuple[str, str]] = set()
        for seed in run.seeds or ():
            payload = _read_json(latent_metrics_json_path(project_root, run, seed))
            if not isinstance(payload, dict):
                continue
            for space in spaces:
                section_payload = payload.get(str(space))
                if not isinstance(section_payload, dict):
                    continue
                for metric_key, value in section_payload.items():
                    metric_key = str(metric_key)
                    if _has_computed_value(section_payload, metric_key):
                        key = (str(space), metric_key)
                        seed_hits_by_metric[key] = seed_hits_by_metric.get(key, 0) + 1
                        run_metric_hits.add(key)
        for key in run_metric_hits:
            model_hits_by_metric[key] = model_hits_by_metric.get(key, 0) + 1

    rows: list[dict[str, Any]] = []
    for space in spaces:
        metric_keys = [str(k) for k in section_metrics.get(str(space), [])]
        for metric_key in metric_keys:
            hit_key = (str(space), metric_key)
            model_hits = model_hits_by_metric.get(hit_key, 0)
            seed_hits = seed_hits_by_metric.get(hit_key, 0)
            pct = (100.0 * model_hits / total_runs) if total_runs else 0.0
            rows.append(
                {
                    "Space": MODEL_GEOM_SPACE_LABELS.get(str(space), str(space)),
                    "Category": _metric_category(metric_key),
                    "Metric": label_map.get(str(space), {}).get(metric_key, metric_key),
                    "Metric key": metric_key,
                    "Models with metric": f"{model_hits}/{total_runs}",
                    "Model coverage": f"{pct:.1f}%",
                    "Seeds with metric": f"{seed_hits}/{total_seeds}",
                    "Selected for next run": "Yes" if not selected_set or metric_key in selected_set else "No",
                }
            )
    return rows


def _dataset_tab_label(dataset: str) -> str:
    ds = str(dataset or "").strip()
    low = ds.lower()
    if "cifar" in low:
        return "CIFAR"
    if "mnist" in low:
        return "MNIST"
    return ds or "Dataset"


def render(project_root: Path) -> None:
    """Render a workspace-level runner for learned geometry and circuit metrics."""
    legacy_job = st.session_state.pop("models_geom_batch_job", None)
    if isinstance(legacy_job, dict) and _queue_pid_alive(legacy_job.get("pid")):
        _queue_kill_pid(legacy_job.get("pid"))

    st.subheader("Representation Geometry")
    st.caption(
        "Launch learned-representation geometry for every saved model run in the selected workspace. "
        "Metric selection is in the sidebar; this page shows batch progress and cache coverage."
    )

    bank_keys = [
        k for k in ("main_experiments", "hp_ablation", "negative_ablation", "positive_ablation") if k in WORKSPACE_CONFIGS
    ] or list(WORKSPACE_CONFIGS.keys())
    if not bank_keys:
        st.warning("No experiment workspaces are configured.")
        return

    launch_clicked = False
    queue_slot_idx = 0
    submitted_metric_groups: list[str] = []
    with st.sidebar:
        st.markdown("### Representation geometry")
        with st.form("models_geom_queue_config_form", clear_on_submit=False):
            if st.session_state.get("models_geom_queue_pick") not in MODEL_GEOM_QUEUE_LABELS:
                st.session_state["models_geom_queue_pick"] = MODEL_GEOM_QUEUE_LABELS[0]
            if hasattr(st, "pills"):
                st.pills(
                    "Queue",
                    options=list(MODEL_GEOM_QUEUE_LABELS),
                    selection_mode="single",
                    key="models_geom_queue_pick",
                )
                queue_label = st.session_state.get("models_geom_queue_pick", MODEL_GEOM_QUEUE_LABELS[0])
                if queue_label not in MODEL_GEOM_QUEUE_LABELS:
                    queue_label = MODEL_GEOM_QUEUE_LABELS[0]
            else:
                queue_label = st.radio(
                    "Queue",
                    options=list(MODEL_GEOM_QUEUE_LABELS),
                    horizontal=True,
                    key="models_geom_queue_pick",
                )
            queue_slot_idx = list(MODEL_GEOM_QUEUE_LABELS).index(queue_label)
            workspace_key = _sidebar_single_pill(
                "Workspace",
                bank_keys,
                "models_geom_workspace",
                format_func=lambda k: WORKSPACE_CONFIGS.get(k, {}).get("label", k),
            )
            active_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
            active_result_dir = normalize_result_dir(active_cfg.get("result_dir", ""))

            scoped_runs = [r for r in _cached_model_runs(str(project_root)) if normalize_result_dir(r.result_dir) == active_result_dir]

            metric_options = _metric_group_options()
            metric_label_map = _metric_label_map()
            submitted_metric_groups = _sidebar_multi_pills(
                "Metric keys",
                metric_options,
                "models_geom_metric_keys",
                default=[],
                format_func=lambda key: _metric_display_label(str(key), metric_label_map, list(MODEL_GEOM_RUNNER_SPACES)),
                allow_empty=True,
            )
            st.caption("Leave Metric keys empty to compute every penultimate and circuit metric. Select one or more entries to queue only those metrics.")
            st.caption(f"Will run for **{len(scoped_runs)}** saved model run(s) in this workspace. Each run processes all saved seeds.")
            launch_clicked = st.form_submit_button(
                "Queue geometry for all selected models",
                type="primary",
                use_container_width=True,
            )

    active_cfg = WORKSPACE_CONFIGS.get(st.session_state.get("models_geom_workspace", bank_keys[0]), {})
    active_result_dir = normalize_result_dir(active_cfg.get("result_dir", ""))
    scoped_runs = [r for r in _cached_model_runs(str(project_root)) if normalize_result_dir(r.result_dir) == active_result_dir]
    metric_groups = list(submitted_metric_groups) if launch_clicked else (st.session_state.get("models_geom_metric_keys") or [])
    metric_keys = _expand_metric_groups(metric_groups)
    spaces = _metric_spaces_for_keys(metric_keys)

    if launch_clicked:
        selected_group_count = len(metric_groups)
        selected_key_count = len(metric_keys)
        metric_summary = "all metrics" if selected_key_count <= 0 else f"{selected_group_count} selected metric(s), {selected_key_count} concrete key(s)"
        jobs = [
            {
                "label": _run_label(run),
                "run_dir": str(run.base_dir),
                "argv": _metric_cmd(project_root, run, list(spaces), list(metric_keys)),
            }
            for run in scoped_runs
        ]
        if not jobs:
            st.error("No saved model runs match the current workspace scope.")
        else:
            label = (
                f"Representation geometry | {WORKSPACE_CONFIGS.get(st.session_state.get('models_geom_workspace'), {}).get('label', st.session_state.get('models_geom_workspace'))} | "
                f"{len(jobs)} model run(s) | {metric_summary}"
            )
            try:
                _queue_jobs_pending(
                    queue_slot_idx,
                    jobs,
                    label=label,
                    meta={
                        "job_unit": "model runs",
                        "metric_groups": list(metric_groups),
                        "metric_keys": list(metric_keys),
                        "metric_summary": metric_summary,
                    },
                )
                st.session_state["models_geom_queue_expanded_id"] = int(queue_slot_idx)
                st.success(f"Queued {len(jobs)} model run(s) into {MODEL_GEOM_QUEUE_LABELS[queue_slot_idx]} for {metric_summary}.")
            except Exception as exc:
                st.error(str(exc))
            st.rerun()

    _render_queue_cards(project_root)

    st.markdown("### Metric Coverage")
    if scoped_runs:
        dataset_groups: dict[str, list[Any]] = {}
        for run in scoped_runs:
            dataset_groups.setdefault(str(run.dataset), []).append(run)
        dataset_keys = sorted(dataset_groups.keys())
        dataset_tabs = st.tabs([_dataset_tab_label(ds) for ds in dataset_keys])
        for idx, ds in enumerate(dataset_keys):
            with dataset_tabs[idx]:
                coverage_rows = _metric_coverage_rows(project_root, list(dataset_groups[ds]), list(MODEL_GEOM_RUNNER_SPACES), list(metric_keys))
                if coverage_rows:
                    st.caption(
                        f"Counts are scanned from actual cached `geometric_seed_*.json` files for **{ds}**. "
                        "A model is counted when at least one saved seed has a non-empty value for that metric."
                    )
                    st.dataframe(coverage_rows, use_container_width=True, hide_index=True)
                else:
                    st.info("No metric definitions are available for the selected representation spaces.")
    else:
        st.info("No saved model checkpoints match the current workspace scope.")
