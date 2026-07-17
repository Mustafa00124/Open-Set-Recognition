"""Streamlit composition root for the Home dashboard.

It supplies UI-only helpers to the sidebar and queue panels. Queue, sweep,
and configuration behavior is delegated to ``dashboard.services.home``; the
service bindings near the end of this module are the rendered panels' queue API.
"""
import os
import sys
import json
import copy
import importlib
import inspect
import random
import subprocess
import uuid

import psutil
import importlib.util
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DASHBOARD_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Graphviz binary (dot) from current conda env is discoverable.
_env_root = Path(sys.executable).resolve().parent.parent
_graphviz_bin = _env_root / "Library" / "bin"
if _graphviz_bin.exists():
    _path_items = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    if str(_graphviz_bin) not in _path_items:
        os.environ["PATH"] = str(_graphviz_bin) + os.pathsep + os.environ.get("PATH", "")

def _import_local_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

try:
    from dashboard import data
except ImportError:
    data = _import_local_module("dashboard_data_local", DASHBOARD_DIR / "data.py")
try:
    from dashboard import db as db_layer
except ImportError:
    db_layer = _import_local_module("dashboard_db_local", DASHBOARD_DIR / "db.py")
try:
    from dashboard import config_builder
except ImportError:
    config_builder = _import_local_module("dashboard_config_builder_local", DASHBOARD_DIR / "config_builder.py")
try:
    from dashboard.services.system import gpu as gpu_monitor
except ImportError:
    gpu_monitor = _import_local_module("dashboard_gpu_monitor_local", DASHBOARD_DIR / "services" / "system" / "gpu.py")
try:
    from dashboard.services.queues import time_estimation
except ImportError:
    time_estimation = _import_local_module("dashboard_time_estimation_local", DASHBOARD_DIR / "services" / "queues" / "time_estimation.py")
try:
    from dashboard import cloud_queues_local as cloud_ql
except ImportError:
    cloud_ql = _import_local_module("dashboard_cloud_queues_local", DASHBOARD_DIR / "cloud_queues_local.py")
try:
    from dashboard.lib.augmentation_preview_utils import clear_viz_bank_cache as _clear_viz_bank_cache
except ImportError:
    _aug_utils = _import_local_module("dashboard_aug_preview_utils_local", DASHBOARD_DIR / "lib" / "augmentation_preview_utils.py")
    _clear_viz_bank_cache = _aug_utils.clear_viz_bank_cache
try:
    from methods.negative_ablation import MNIST_NEGATIVE_ABLATION_METHODS
except ImportError:
    MNIST_NEGATIVE_ABLATION_METHODS = ["Basic", "n_mixup", "n_shuffle", "n_bnw", "n_mixup_shuffle", "n_mixup_bnw", "n_shuffle_bnw", "n_mixup_shuffle_bnw"]
try:
    from methods.positive_ablation import MNIST_POSITIVE_ABLATION_METHODS
except ImportError:
    MNIST_POSITIVE_ABLATION_METHODS = ["Basic", "p_legacy", "p_ra", "p_ra2", "p_ra3", "p_ra4", "p_ra5", "p_duplicate", "p_autocontrast", "p_equalize", "p_invert", "p_posterize", "p_solarize", "p_solarize_add", "p_color", "p_contrast", "p_brightness", "p_sharpness", "p_shear", "p_cutout", "p_rotate", "p_translate", "p_rotate_translate"]
try:
    from study.workspaces import WORKSPACE_CONFIGS, workspace_keys, workspace_for_result_dir
except ImportError:
    WORKSPACE_CONFIGS = {
        "main_experiments": {
            "label": "Main Experiments",
            "result_dir": "results/main_experiments/large",
            "result_scan_dir": "results/main_experiments",
            "available_methods": ["Basic", "Positive", "Negative", "Combined"],
            "default_methods": ["Basic", "Positive", "Negative"],
            "method_alias_to_ablation": {
                "Basic": "none", "Positive": "pos", "Negative": "openmix_bank", "Combined": "openmix_bank_ra",
                "MLS": "pos", "OpenMix": "openmix_og",
                "neg1": "neg1_shuffle",
                "neg": "neg_ra", "both": "both_ra",
            },
            "ablation_to_train_method": {"neg1_shuffle": "n_sh", "neg_ra": "n_ra", "both_ra": "b_ra"},
        },
        "hp_ablation": {
            "label": "HP Ablation",
            "result_dir": "results/hp_ablation/large",
            "result_scan_dir": "results/hp_ablation",
            "available_methods": ["Basic", "Positive", "Negative", "Combined"],
            "default_methods": ["Basic", "Positive", "Negative"],
            "method_alias_to_ablation": {
                "Basic": "none", "Positive": "pos", "Negative": "openmix_bank", "Combined": "openmix_bank_ra",
                "MLS": "pos", "OpenMix": "openmix_og",
                "neg": "neg_ra", "both": "both_ra",
            },
            "ablation_to_train_method": {"neg_ra": "n_ra", "both_ra": "b_ra"},
        },
        "negative_ablation": {
            "label": "Neg Ablation",
            "result_dir": "results/negative_ablation/large",
            "result_scan_dir": "results/negative_ablation",
            "available_methods": [
                "Basic",
                "n_cutout",
                "n_cutmix",
                "n_mixup",
                "n_shuffle",
                "n_pool4_co_cm",
                "n_pool4_co_mu",
                "n_pool4_co_sh",
                "n_pool4_cm_mu",
                "n_pool4_cm_sh",
                "n_pool4_mu_sh",
                "n_pool4_co_cm_mu",
                "n_pool4_co_cm_sh",
                "n_pool4_co_mu_sh",
                "n_pool4_cm_mu_sh",
                "n_pool4_co_cm_mu_sh",
            ],
            "default_methods": ["Basic", "n_shuffle"],
            "method_alias_to_ablation": {"Basic": "none"},
        },
    }

    def workspace_keys():
        return list(WORKSPACE_CONFIGS.keys())

    def workspace_for_result_dir(path):
        for key, cfg in WORKSPACE_CONFIGS.items():
            if cfg["result_dir"] == path:
                return key
        return "main_experiments"


try:
    from study.known_layouts import (
        DATASET_CLASS_NAMES,
        describe_grouped_known_token,
        get_grouped_known_layout,
        grouped_known_tokens_for_dataset,
        resolve_grouped_known_token,
    )
except ImportError:
    DATASET_CLASS_NAMES = {}
    describe_grouped_known_token = None
    get_grouped_known_layout = None
    grouped_known_tokens_for_dataset = None
    resolve_grouped_known_token = None

import streamlit as st

_HAS_ST_PILLS = getattr(st, "pills", None) is not None


from dashboard.pages.Home.state_controls import (
    _home_clamp_multi_pills,
    _home_clamp_multi_pills_float,
    _home_clamp_multi_pills_float_ordered,
    _home_clamp_multi_pills_ordered,
    _home_clamp_neg_modes,
)


try:
    import plotly.graph_objects as go
except ImportError:
    go = None

st.set_page_config(page_title="Home - OSR Dashboard", layout="wide", initial_sidebar_state="expanded")
st.session_state["_dashboard_last_page_id"] = "home"

# Dashboard layout: sidebar and main scroll independently; no double full-page scrollbar
DASHBOARD_LAYOUT_CSS = """
<style>
  /* Sidebar: fixed height, own vertical scroll */
  section[data-testid="stSidebar"] { height: 100vh; }
  section[data-testid="stSidebar"] > div { height: 100vh; overflow-y: auto; overflow-x: hidden; }
  /* Main content: fixed height, own vertical scroll. */
  section[data-testid="stMain"] {
    height: 100vh;
    overflow-y: auto;
    overflow-x: hidden;
  }
  div[data-testid="stMainBlockContainer"],
  section.main .block-container {
    overflow-x: hidden;
    padding-bottom: 2rem;
  }
  /* Prevent body from scrolling so only sidebar and main have scrollbars. */
  div[data-testid="stAppViewContainer"] { height: 100vh; overflow: hidden; }
</style>
"""
st.markdown(DASHBOARD_LAYOUT_CSS, unsafe_allow_html=True)


def _format_gb(n_bytes):
    try:
        return f"{float(n_bytes) / (1024 ** 3):.1f} GB"
    except Exception:
        return "unknown"


def _queue_runner_active():
    try:
        queues = list(data.load_queues() or [])
    except Exception:
        queues = []
    for q in queues:
        if str(q.get("status") or "").lower() == "running":
            return True
    return False


def start_queue_runner(queue_id):
    """Spawn a separate process to run this queue (so multiple queues can run in parallel)."""
    _clear_viz_bank_cache()
    runner_script = DASHBOARD_DIR / "runner.py"
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logs_dir = DASHBOARD_DIR / "queue_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if cloud_ql.is_cloud_queue_id(queue_id):
        q = cloud_ql.get_cloud_queue(queue_id) or {}
    else:
        q = data.get_queue(queue_id) or {}
    q_name = str(q.get("name") or queue_id)
    q_slug = "".join(ch if ch.isalnum() else "_" for ch in q_name).strip("_") or queue_id
    log_path = logs_dir / f"runner_{q_slug}.log"
    env["OSR_QUEUE_LOG_PATH"] = str(log_path)
    env["OSR_DELETE_SUCCESS_LOG"] = "1"

    # Pick interpreter in this order:
    # 1) OSR_RUNNER_PYTHON env var
    # 2) active virtualenv python (if VIRTUAL_ENV is set)
    # 3) current interpreter (sys.executable)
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
            "rem Exit 0 = queue finished all experiments (done). Non-zero = error, cancelled, or bad state â€” keep window open.",
            "if errorlevel 1 (",
            "echo.",
            "echo Runner stopped before a clean finish. See queue_logs for this queue.",
            "pause",
            ")",
        ]
        launcher_bat.write_text("\r\n".join(bat_lines) + "\r\n", encoding="utf-8")
        subprocess.Popen(
            ["cmd", "/c", "start", f"OSR Queue {queue_id[:8]}", str(launcher_bat)],
            cwd=str(DASHBOARD_DIR),
            env=env,
        )
    else:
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


def _queue_play_updates(q):
    """
    Build queue updates for Play. Pending queues can be crash-recovered with a
    saved current_index; preserve that so Play resumes instead of restarting.
    """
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


def _terminate_runner_process_tree(runner_pid):
    """Stop queue runner and any child processes (e.g. main.py). Best-effort if PID is stale."""
    if runner_pid is None:
        return
    try:
        proc = psutil.Process(int(runner_pid))
    except (psutil.NoSuchProcess, ValueError, TypeError):
        return
    targets = proc.children(recursive=True) + [proc]
    for p in targets:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(targets, timeout=10)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def reset_queue_to_idle(queue_id):
    """Kill runner + experiment subprocesses, remove sweeps from this queue, clear results/progress; status idle."""
    if cloud_ql.is_cloud_queue_id(queue_id):
        q = cloud_ql.get_cloud_queue(queue_id)
        if q:
            _terminate_runner_process_tree(q.get("runner_pid"))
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
        _terminate_runner_process_tree(q.get("runner_pid"))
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


from dashboard.pages.Home.constants import *
from dashboard.pages.Home.constants import _large_known_spec, _large_preset_id

def _known_preset_label(token):
    """Format grouped preset token for display, e.g. 5_known/variant1 -> 5KV1 (sidebar-style)."""
    if "/" not in str(token):
        return token
    cf, variant = str(token).split("/", 1)
    n = cf.replace("_known", "")
    vd = "1" if variant == "variant1" else "2"
    return f"{n}KV{vd}"


def _known_preset_sort_key(token):
    cf = str(token).split("/", 1)[0]
    return int(cf.replace("_known", ""))


def _known_class_row_tokens(grouped_tokens):
    """Split sidebar tokens: V1 1-9, V2 1-9, V1 big-count, V2 big-count (each list in numeric order)."""
    v1 = [t for t in grouped_tokens if str(t).endswith("/variant1")]
    v2 = [t for t in grouped_tokens if str(t).endswith("/variant2")]

    def nk(t):
        return _known_preset_sort_key(t)

    v1_19 = sorted([t for t in v1 if nk(t) <= 9], key=nk)
    v2_19 = sorted([t for t in v2 if nk(t) <= 9], key=nk)
    v1_big = sorted([t for t in v1 if nk(t) >= 50], key=nk)
    v2_big = sorted([t for t in v2 if nk(t) >= 50], key=nk)
    return v1_19, v2_19, v1_big, v2_big


def _clamp_known_row_selection(state_key, allowed_ordered):
    """Keep multi-select aligned with row options; empty selection allowed."""
    opts = list(allowed_ordered)
    if not opts:
        st.session_state[state_key] = []
        return
    opt_set = set(opts)
    cur = st.session_state.get(state_key)
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [x for x in cur if x in opt_set]
    st.session_state[state_key] = [x for x in opts if x in filtered]


def _sync_known_class_rows_from_main(main_list, row_defs):
    """
    row_defs: list of (pill_state_key, ordered_options)
    On first use, seed row keys from main_list; then clamp each row to its options.
    """
    main_set = set(main_list or [])
    for key, opts in row_defs:
        if not opts:
            st.session_state[key] = []
            continue
        if st.session_state.get(key) is None:
            st.session_state[key] = [t for t in opts if t in main_set]
        _clamp_known_row_selection(key, opts)


def _merge_known_class_rows_to_main(canonical_order, grouped_tokens_set, row_keys):
    """Combine row pill lists into config_known_classes_list (canonical order, deduped)."""
    merged = []
    for key in row_keys:
        merged.extend(st.session_state.get(key) or [])
    seen = set()
    out = []
    for t in canonical_order:
        if t not in grouped_tokens_set:
            continue
        if t in merged and t not in seen:
            out.append(t)
            seen.add(t)
    st.session_state["config_known_classes_list"] = out


def _html_esc(s):
    """Escape for use inside HTML text content."""
    if s is None:
        return ""
    s = str(s)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def read_progress(queue_id):
    p = DASHBOARD_DIR / f"current_progress_{queue_id}.json"
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _queue_progress_pct(q):
    total = len(q.get("experiments") or [])
    if total == 0:
        return 0
    done = len(q.get("completed", [])) + len(q.get("failed", []))
    return min(100, round(100 * done / total))


def _format_duration_sec(sec):
    """Human-readable duration from seconds (wall clock)."""
    if sec is None:
        return "â€”"
    try:
        s = float(sec)
    except (TypeError, ValueError):
        return "â€”"
    if s < 0:
        s = 0.0
    if s < 90:
        return f"{s:.1f}s"
    m, rs = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {rs}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


def _parse_iso_dt(ts):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        return None


def _queue_session_wall_seconds(q):
    """Wall time from queue started_at until ended_at, or now if still running."""
    start = _parse_iso_dt(q.get("started_at"))
    if start is None:
        return None
    status = (q.get("status") or "").strip()
    end_ts = q.get("ended_at")
    if status == "running" or not end_ts:
        end = datetime.now()
    else:
        end = _parse_iso_dt(end_ts) or datetime.now()
    return max(0.0, (end - start).total_seconds())


def _queue_status_color(status):
    """Return (bg_color, fill_color) for card background and progress bar. Status badge color optional."""
    colors = {
        "idle": ("#1a2a3d", "#2d3d5a", "#60a5fa"),      # blue neutral (empty queue)
        "running": ("#1a3d1a", "#2d5a2d", "#4ade80"),   # green (bg, fill, accent)
        "pending": ("#3d3500", "#5c4d00", "#facc15"),   # yellow/orange
        "done": ("#1a2a3d", "#2d3d5a", "#60a5fa"),     # blue/neutral
        "cancelled": ("#3d1a1a", "#5a2d2d", "#f87171"), # red tone
    }
    return colors.get(status, ("#2a2a2a", "#3d3d3d", "#94a3b8"))


def _pct(done, total):
    total = max(int(total or 0), 0)
    done = max(int(done or 0), 0)
    if total <= 0:
        return 0
    return max(0, min(100, round(100 * done / total)))


def _bar_html(label, done, total, fill="#4ade80", track="rgba(255,255,255,0.12)", text=None, height=8):
    pct = _pct(done, total)
    if text is None:
        text = f"{done}/{total}" if total else "-"
    return (
        f'<div style="margin-top:6px;">'
        f'<div style="display:flex;justify-content:space-between;gap:8px;font-size:0.72rem;color:rgba(255,255,255,0.85);">'
        f'<span>{_html_esc(label)}</span><span>{_html_esc(text)}</span></div>'
        f'<div style="margin-top:4px;height:{int(height)}px;background:{track};border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);">'
        f'<div style="height:100%;width:{pct}%;background:{fill};opacity:0.95;"></div>'
        f'</div></div>'
    )


def _derive_queue_monitor_state(queue, sweeps_by_id, progress=None):
    """Derive queue/sweep progress in one place for cards + expanded panel."""
    experiments = list(queue.get("experiments") or [])
    total = len(experiments)
    raw_idx = queue.get("current_index", 0) or 0
    try:
        current_index = int(raw_idx)
    except Exception:
        current_index = 0
    current_index = max(0, min(current_index, total))

    current_cfg = queue.get("current") or None
    if current_index < total and (queue.get("status") == "running" or current_cfg is not None):
        running_pos = current_index
    else:
        running_pos = None
    waiting_start = current_index + 1 if running_pos is not None else current_index

    completed_count = len(queue.get("completed") or [])
    failed_count = len(queue.get("failed") or [])
    done_count = min(total, completed_count + failed_count)

    sweeps = []
    exp_offset = 0
    for sid in queue.get("sweep_ids") or []:
        sweep = sweeps_by_id.get(sid) or data.get_sweep(sid)
        sname = (sweep.get("name") or sid) if sweep else sid
        sweep_exps = data.get_sweep_experiments(sid)
        count = len(sweep_exps)
        chunk = experiments[exp_offset: exp_offset + count]
        items = []
        done_in_sweep = 0
        waiting_in_sweep = 0
        running_item = None
        for local_idx, cfg in enumerate(chunk):
            qpos = exp_offset + local_idx
            state = "waiting"
            if qpos < current_index:
                state = "done"
                done_in_sweep += 1
            elif running_pos is not None and qpos == running_pos:
                state = "running"
                running_item = {"config": cfg, "sweep_id": sid, "exp_index": local_idx, "queue_pos": qpos}
            else:
                waiting_in_sweep += 1
            items.append({
                "config": cfg,
                "sweep_id": sid,
                "exp_index": local_idx,
                "queue_pos": qpos,
                "state": state,
            })
        exp_offset += count
        sweeps.append({
            "sweep_id": sid,
            "name": sname,
            "total": count,
            "done": done_in_sweep,
            "waiting": waiting_in_sweep,
            "remaining": max(0, count - done_in_sweep),
            "running_item": running_item,
            "items": items,
            "status": "running" if running_item else ("done" if count > 0 and done_in_sweep >= count else ("waiting" if waiting_in_sweep > 0 else "empty")),
        })

    focus_sweep = next((s for s in sweeps if s.get("running_item")), None)
    if focus_sweep is None:
        focus_sweep = next((s for s in sweeps if s.get("waiting", 0) > 0), None)

    for s in sweeps:
        ri = s.get("running_item")
        if ri and isinstance(ri.get("config"), dict) and ri["config"]:
            current_cfg = ri["config"]
            break

    epoch_now = 0
    epoch_total = 0
    if progress and current_cfg:
        try:
            epoch_now = int(progress.get("epoch", 0) or 0)
        except Exception:
            epoch_now = 0
        try:
            epoch_total = int(progress.get("total_epochs") or current_cfg.get("epochs_classifier") or 0)
        except Exception:
            epoch_total = 0
    elif current_cfg:
        try:
            epoch_total = int(current_cfg.get("epochs_classifier") or 0)
        except Exception:
            epoch_total = 0

    return {
        "total": total,
        "done_count": done_count,
        "failed_count": failed_count,
        "completed_count": completed_count,
        "running_pos": running_pos,
        "current_index": current_index,
        "waiting_start": waiting_start,
        "waiting_count": max(0, total - waiting_start),
        "current_cfg": current_cfg,
        "progress": progress,
        "epoch_now": max(0, epoch_now),
        "epoch_total": max(0, epoch_total),
        "sweeps": sweeps,
        "focus_sweep": focus_sweep,
    }


def _format_queue_hp_scalar(v):
    if v is None or v == "":
        return "?"
    try:
        x = float(v)
        if x == 0.0:
            return "0"
        if abs(x) < 1e-6 or abs(x) >= 1e5:
            return f"{x:.2e}"
        s = f"{x:.8f}".rstrip("0").rstrip(".")
        return s if s else "0"
    except (TypeError, ValueError):
        return str(v)


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_METHOD_TRAIN_TO_SIDEBAR_LABEL = None


def _method_train_to_sidebar_label_map():
    """Map CLI/train method id -> sidebar pill label (Basic, Positive, â€¦)."""
    global _METHOD_TRAIN_TO_SIDEBAR_LABEL
    if _METHOD_TRAIN_TO_SIDEBAR_LABEL is not None:
        return _METHOD_TRAIN_TO_SIDEBAR_LABEL
    out = {}
    # Main / HP first so shared train ids (e.g. n_sh) map to neg1, not raw n_sh.
    for ws_key in ("main_experiments", "hp_ablation", "negative_ablation", "positive_ablation"):
        cfg = WORKSPACE_CONFIGS.get(ws_key, {})
        alias_to_ablation = cfg.get("method_alias_to_ablation") or {}
        ablation_to_train = cfg.get("ablation_to_train_method") or {}
        for alias, ablation in alias_to_ablation.items():
            train = ablation_to_train.get(ablation, ablation)
            if train not in out:
                out[train] = alias
        for m in cfg.get("available_methods") or []:
            if m not in out:
                out[m] = m
    out.setdefault("openmix_bank", "Negative")
    out.setdefault("negative", "Negative")
    out.setdefault("openmix_bank_ra", "Combined")
    _METHOD_TRAIN_TO_SIDEBAR_LABEL = out
    return _METHOD_TRAIN_TO_SIDEBAR_LABEL


def _queue_method_sidebar_label(train_method):
    m = str(train_method or "").strip()
    if not m:
        return "?"
    return _method_train_to_sidebar_label_map().get(m, m)


def _queue_known_sidebar_label(c):
    """Known-class column: preset label (e.g. 5KV1) when layout matches, else short fallback."""
    if not c or not isinstance(c, dict):
        return "?"
    ds = str(c.get("dataset", "")).strip().lower()
    kc_raw = c.get("known_classes")
    if kc_raw is None or str(kc_raw).strip() == "":
        nk = c.get("num_known_classes")
        return f"{nk} cls" if nk is not None else "?"
    kc_str = str(kc_raw).strip()
    if "/" in kc_str and "_known" in kc_str:
        return _known_preset_label(kc_str)
    try:
        parts = [p.strip() for p in kc_str.replace(",", " ").split() if p.strip()]
        ints = [int(x) for x in parts]
    except ValueError:
        return kc_str if len(kc_str) <= 16 else kc_str[:13] + "â€¦"
    if not ints:
        return "?"
    if get_grouped_known_layout is not None:
        layout = get_grouped_known_layout(ds, ints)
        if layout:
            count_folder, variant = layout
            return _known_preset_label(f"{count_folder}/{variant}")
    ks = ",".join(str(x) for x in ints)
    return ks if len(ks) <= 14 else ks[:11] + "â€¦"


def _queue_uses_pool_terms(c):
    """Large experiment configs expose pool metadata instead of small-experiment known-class presets."""
    if not c or not isinstance(c, dict):
        return False
    ds = str(c.get("dataset", "")).strip().lower()
    if ds in {"cifar10-100", "mnist-emnist", "cifar10+cifar100", "tiny-imagenet", "imagenet"}:
        return True
    return any(
        (
            str(c.get("pool") or "").strip(),
            str(c.get("pool_version") or "").strip(),
            int(_safe_int(c.get("max_train_samples_per_known_class")) or 0) > 0,
        )
    )


def _queue_pool_sidebar_label(c):
    """Compact pool label for large experiments."""
    if not c or not isinstance(c, dict):
        return "?"
    pool = str(c.get("pool") or "").strip()
    if not pool:
        return "?"
    if pool.lower() == "full":
        return "A"
    if len(pool) == 1:
        return pool.upper()
    return pool


def _queue_pool_variant_sidebar_label(c):
    """Human-readable pool variant label matching the large-results page."""
    if not c or not isinstance(c, dict):
        return "?"
    version = str(c.get("pool_version") or "").strip()
    if version.lower() in {"v1000", "v500"}:
        return version
    max_per_class = int(_safe_int(c.get("max_train_samples_per_known_class")) or 0)
    if version == "2" or max_per_class > 0:
        return "Low sample"
    return "Standard"


def _compact_exp_line(c):
    """One-line summary for queues and history (no epochs â€” epoch progress is shown separately)."""
    if not c or not isinstance(c, dict):
        return "-"
    d_raw = c.get("dataset", "?")
    d = DATASET_DISPLAY_NAMES.get(str(d_raw).strip(), str(d_raw))
    method = _queue_method_sidebar_label(c.get("method"))
    model_raw = c.get("model", "?")
    model = MODEL_DISPLAY_NAMES.get(str(model_raw).strip(), str(model_raw))
    if _queue_uses_pool_terms(c):
        scope_bits = [f"Pool {_queue_pool_sidebar_label(c)}", f"Pool variant {_queue_pool_variant_sidebar_label(c)}"]
    else:
        scope_bits = [f"known {_queue_known_sidebar_label(c)}"]
    seed = c.get("init_seed", "?")
    wd_s = _format_queue_hp_scalar(c.get("weight_decay"))
    bs = c.get("batch_size", "?")
    lr_s = _format_queue_hp_scalar(c.get("cd_lr"))
    opt_raw = str(c.get("optimizer", "?")).strip().lower()
    mom = c.get("momentum")
    if opt_raw == "sgd" and mom is not None and str(mom).strip() != "":
        opt_disp = f"sgd_{_format_queue_hp_scalar(mom)}"
    else:
        opt_disp = str(c.get("optimizer", "?"))
    parts = [
        str(d),
        str(method),
        str(model),
        *scope_bits,
        f"seed {seed}",
        f"wd: {wd_s}",
        f"bs: {bs}",
        opt_disp,
        f"lr: {lr_s}",
    ]
    return " | ".join(parts)


QUEUE_LABELS = ["Queue A", "Queue B", "Queue C", "Queue D"]
CLOUD_QUEUE_LABELS = [f"Cloud Queue {i}" for i in range(1, 9)]
CLOUD_QUEUE_FILE = DASHBOARD_DIR / "cloud_queues.json"


def _queue_slot_q_tag(queue_dict):
    """Q1..Q4 from fixed queue names; otherwise a short id-based tag so sweep ids stay unique."""
    if not queue_dict:
        return "Q1"
    name = (queue_dict.get("name") or "").strip()
    try:
        idx = QUEUE_LABELS.index(name)
        return f"Q{idx + 1}"
    except ValueError:
        qid = str(queue_dict.get("id") or "x")
        return f"Q-{qid[:8]}"


def _next_sweep_index_for_q_tag(q_tag):
    """Use data-layer helper when available; fallback keeps UI working with stale module caches."""
    fn = getattr(data, "next_sweep_index_for_q_tag", None)
    if callable(fn):
        return int(fn(q_tag))
    import re as _re

    pat = _re.compile(rf"^sweep-(\d+)-{_re.escape(str(q_tag).strip())}$", _re.IGNORECASE)
    nmax = 0
    for s in data.load_sweeps() or []:
        m = pat.match(str((s or {}).get("id", "")))
        if m:
            nmax = max(nmax, int(m.group(1)))
    return nmax + 1


def _ensure_fixed_queues():
    """Ensure Queue A-D exist in DB and return them in fixed order."""
    RUNNER_START_GRACE_SECONDS = 20

    def _created_at_key(q):
        s = q.get("created_at")
        if not s:
            return datetime.min
        try:
            return datetime.fromisoformat(s)
        except Exception:
            return datetime.min

    def _pid_alive(pid):
        try:
            pid = int(pid)
        except Exception:
            return False
        if pid <= 0:
            return False
        if sys.platform == "win32":
            # os.kill(pid, 0) is unreliable here: the runner is spawned via `start`/new console,
            # and another process (Streamlit) often gets WinError 87 from kill(0), which falsely
            # triggers "stale runner" recovery and flips the queue to pending between experiments.
            import ctypes

            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, ctypes.c_ulong(pid))
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return False
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except OSError:
            return False
        except Exception:
            return False

    def _seconds_since_iso(ts):
        if not ts:
            return None
        try:
            return (datetime.now() - datetime.fromisoformat(ts)).total_seconds()
        except Exception:
            return None

    def _load_queues_safe():
        load_fn = getattr(data, "load_queues", None)
        if callable(load_fn):
            try:
                qs = load_fn() or []
                return [q for q in qs if isinstance(q, dict) and q.get("id")]
            except Exception:
                pass
        try:
            qs = db_layer.load_queues() or []
            return [q for q in qs if isinstance(q, dict) and q.get("id")]
        except Exception:
            return []

    def _add_queue_safe(queue_dict):
        add_fn = getattr(data, "add_queue", None)
        if callable(add_fn):
            try:
                add_fn(queue_dict)
                return
            except Exception:
                pass
        db_layer.add_queue(queue_dict)

    queues = _load_queues_safe()
    by_name = {}
    for q in queues:
        name = (q.get("name") or "").strip()
        if not name:
            continue
        old = by_name.get(name)
        if old is None or _created_at_key(q) >= _created_at_key(old):
            by_name[name] = q

    changed = False
    for label in QUEUE_LABELS:
        q = by_name.get(label)
        if not q:
            continue

        # Recovery: queue marked running but runner process is gone.
        if q.get("status") == "running" and not _pid_alive(q.get("runner_pid")):
            runner_pid = q.get("runner_pid")
            started_secs_ago = _seconds_since_iso(q.get("started_at"))
            # Allow a brief startup window for newly launched runners to register runner_pid.
            if not runner_pid and started_secs_ago is not None and started_secs_ago < RUNNER_START_GRACE_SECONDS:
                continue

            stale_progress = q.get("progress_file")
            if stale_progress:
                try:
                    p = Path(stale_progress)
                    if p.exists():
                        p.unlink()
                except Exception:
                    pass
            fallback_status = "pending" if (q.get("sweep_ids") or []) else "idle"
            data.update_queue(
                q["id"],
                status=fallback_status,
                runner_pid=None,
                cancel_requested=False,
                current=None,
                progress_file=None,
                ended_at=datetime.now().isoformat(),
            )
            changed = True
            continue

        if q and q.get("status") == "pending" and not (q.get("sweep_ids") or []):
            # Do not trust update_queue return shape; reload from DB afterwards.
            data.update_queue(q["id"], status="idle")
            changed = True

    for label in QUEUE_LABELS:
        if label not in by_name:
            _add_queue_safe(
                {
                    "id": str(uuid.uuid4())[:8],
                    "name": label,
                    "created_at": datetime.now().isoformat(),
                    "sweep_ids": [],
                    "status": "idle",
                }
            )
            changed = True

    if changed:
        queues = _load_queues_safe()
        by_name = {}
        for q in queues:
            name = (q.get("name") or "").strip()
            if name and name not in by_name:
                by_name[name] = q

    ordered = [by_name.get(label) for label in QUEUE_LABELS]
    return [q for q in ordered if isinstance(q, dict) and q.get("id")]


def _cloud_queue_label_to_tag(label):
    """Map 'Cloud Queue N' -> 'CQN' for sweep id tagging."""
    try:
        idx = CLOUD_QUEUE_LABELS.index(str(label).strip()) + 1
    except ValueError:
        idx = 1
    return f"CQ{idx}"


def _default_cloud_queues():
    now = datetime.now().isoformat()
    return [
        {
            "id": f"cloud-q{i}",
            "name": label,
            "created_at": now,
            "status": "idle",
            "sweep_ids": [],
            "current": None,
            "completed": [],
            "failed": [],
        }
        for i, label in enumerate(CLOUD_QUEUE_LABELS, start=1)
    ]


def _load_cloud_queues():
    if not CLOUD_QUEUE_FILE.exists():
        return []
    try:
        raw = json.loads(CLOUD_QUEUE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    return [q for q in raw if isinstance(q, dict) and q.get("id")]


def _save_cloud_queues(queues):
    try:
        CLOUD_QUEUE_FILE.write_text(json.dumps(list(queues), indent=2), encoding="utf-8")
    except Exception:
        pass


def _ensure_cloud_queues():
    """Ensure Cloud Queue 1-8 exist in simple JSON storage."""
    queues = _load_cloud_queues()
    by_name = {(q.get("name") or "").strip(): q for q in queues if (q.get("name") or "").strip()}
    changed = False
    for i, label in enumerate(CLOUD_QUEUE_LABELS, start=1):
        q = by_name.get(label)
        if q is None:
            by_name[label] = {
                "id": f"cloud-q{i}",
                "name": label,
                "created_at": datetime.now().isoformat(),
                "status": "idle",
                "sweep_ids": [],
                "current": None,
                "completed": [],
                "failed": [],
            }
            changed = True
    ordered = [by_name.get(label) for label in CLOUD_QUEUE_LABELS]
    ordered = [q for q in ordered if isinstance(q, dict) and q.get("id")]
    if len(ordered) != len(CLOUD_QUEUE_LABELS):
        ordered = _default_cloud_queues()
        changed = True
    if changed:
        _save_cloud_queues(ordered)
    return ordered

# --- Monitor & Configuration page ---
if "monitor_expanded_queue_id" not in st.session_state:
    st.session_state["monitor_expanded_queue_id"] = None

from dashboard.services.home import config_schema as home_config_schema
from dashboard.services.home import queue_state as home_queue_state
from dashboard.services.home import runner as home_runner
from dashboard.services.home import sweeps as home_sweeps

# Service-backed bindings. The legacy definitions above remain temporarily for
# compatibility while this page is being split, but the rendered Home modules
# consume these service implementations via globals().
resolve_workspace_methods = home_config_schema.resolve_workspace_methods
_queue_runner_active = home_runner.queue_runner_active
start_queue_runner = lambda queue_id: home_runner.start_queue_runner(queue_id, clear_preview_cache=_clear_viz_bank_cache)
_queue_play_updates = home_runner.queue_play_updates
_terminate_runner_process_tree = home_runner.terminate_runner_process_tree
reset_queue_to_idle = home_runner.reset_queue_to_idle
read_progress = home_runner.read_progress
_config_ready_for_runner = home_queue_state.config_ready_for_runner
collect_runnable_failed_configs = home_queue_state.collect_runnable_failed_configs
enqueue_rerun_failed_sweep = home_queue_state.enqueue_rerun_failed_sweep
_queue_progress_pct = home_queue_state.queue_progress_pct
_queue_session_wall_seconds = home_queue_state.queue_session_wall_seconds
_queue_status_color = home_queue_state.queue_status_color
_derive_queue_monitor_state = home_queue_state.derive_queue_monitor_state
_format_queue_hp_scalar = home_queue_state.format_queue_hp_scalar
_queue_method_sidebar_label = home_queue_state.queue_method_sidebar_label
_queue_known_sidebar_label = home_queue_state.queue_known_sidebar_label
_queue_uses_pool_terms = home_queue_state.queue_uses_pool_terms
_queue_pool_sidebar_label = home_queue_state.queue_pool_sidebar_label
_queue_pool_variant_sidebar_label = home_queue_state.queue_pool_variant_sidebar_label
_compact_exp_line = home_queue_state.compact_exp_line
QUEUE_LABELS = home_queue_state.QUEUE_LABELS
CLOUD_QUEUE_LABELS = home_queue_state.CLOUD_QUEUE_LABELS
CLOUD_QUEUE_FILE = home_queue_state.CLOUD_QUEUE_FILE
_queue_slot_q_tag = home_queue_state.queue_slot_q_tag
_next_sweep_index_for_q_tag = home_queue_state.next_sweep_index_for_q_tag
_ensure_fixed_queues = home_queue_state.ensure_fixed_queues
_cloud_queue_label_to_tag = home_queue_state.cloud_queue_label_to_tag
_default_cloud_queues = home_queue_state.default_cloud_queues
_load_cloud_queues = home_queue_state.load_cloud_queues
_save_cloud_queues = home_queue_state.save_cloud_queues
_ensure_cloud_queues = home_queue_state.ensure_cloud_queues
_save_sweep_to_queue = lambda queue_id, sweep_name, params, experiments, sweep_kind="Sweep", **kwargs: (
    lambda result: (result[0], result[1])
)(home_sweeps.save_sweep_to_queue(queue_id, sweep_name, params, experiments, sweep_kind, **kwargs))

st.title("OSR Experiment Dashboard")
st.caption("**Experiment** -> **Sweep** (one config -> many experiments) -> **Queue** (ordered sweeps, sequential). Multiple **queues** run in parallel.")

from dashboard.pages.Home import queues_panel, sidebar

sidebar.render(globals())
queues_panel.render(globals())

