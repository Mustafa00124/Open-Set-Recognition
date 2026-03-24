"""
OSR Experiment Dashboard - Experiment -> Sweep -> Queue hierarchy.
Experiment = one main.py run. Sweep = collection of experiments from one config. Queue = ordered sweeps (sequential). Multiple queues run in parallel.
"""
import os
import sys
import json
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

DASHBOARD_DIR = Path(__file__).resolve().parent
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
    from dashboard import gpu_monitor
except ImportError:
    gpu_monitor = _import_local_module("dashboard_gpu_monitor_local", DASHBOARD_DIR / "gpu_monitor.py")
try:
    from experiments.workspaces import WORKSPACE_CONFIGS, workspace_keys, workspace_for_result_dir
except ImportError:
    WORKSPACE_CONFIGS = {
        "main_experiments": {
            "label": "Main",
            "result_dir": "results/main_experiments",
            "available_methods": ["none", "pos", "neg", "both"],
            "default_methods": ["none", "pos", "neg", "both"],
            "method_alias_to_ablation": {"neg": "neg_ra", "both": "both_ra"},
            "ablation_to_train_method": {"neg_ra": "n_ra", "both_ra": "b_ra"},
        },
        "hp_ablation": {
            "label": "HP Ablation",
            "result_dir": "results/hp_ablation",
            "available_methods": ["none", "pos", "neg", "both"],
            "default_methods": ["none", "pos", "neg", "both"],
            "method_alias_to_ablation": {"neg": "neg_ra", "both": "both_ra"},
            "ablation_to_train_method": {"neg_ra": "n_ra", "both_ra": "b_ra"},
        },
        "negative_ablation": {
            "label": "Neg Ablation",
            "result_dir": "results/negative_ablation",
            "available_methods": ["n_sh"],
            "default_methods": ["n_sh"],
        },
        "ssl_ablation": {
            "label": "SSL Ablation",
            "result_dir": "results/ssl_ablation",
            "available_methods": ["none", "pos"],
            "default_methods": ["none"],
        },
    }

    def workspace_keys():
        return list(WORKSPACE_CONFIGS.keys())

    def workspace_for_result_dir(path):
        for key, cfg in WORKSPACE_CONFIGS.items():
            if cfg["result_dir"] == path:
                return key
        return "main_experiments"


def resolve_workspace_methods(workspace_key, selected_methods):
    """Translate workspace UI method aliases into executable training methods."""
    methods = list(selected_methods or [])
    workspace_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    alias_to_ablation = workspace_cfg.get("method_alias_to_ablation", {})
    ablation_to_train = workspace_cfg.get("ablation_to_train_method", {})
    resolved = []
    for m in methods:
        ablation_name = alias_to_ablation.get(m, m)
        resolved.append(ablation_to_train.get(ablation_name, ablation_name))
    return resolved


def _collect_sweep_inputs(
    selected_workspace,
    methods_state_key,
    grid_size_list_str,
    neg_integration_list_str,
    contrastive_lambda_list_str,
    contrastive_margin_list_str,
    ssl_method,
    ssl_epochs,
    ssl_lr,
    ssl_weight_decay,
    ssl_temperature,
    ssl_mask_ratio,
    ssl_mask_block_size,
    ssl_freeze_backbone,
    config_save_results,
    config_save_classifier,
    save_sample_images,
    config_result_dir,
    device,
    datadir,
):
    """Read the current sidebar selections into a plain dict."""
    dataset_list = list(st.session_state.get("config_selected_datasets", []))
    selected_method_list = list(st.session_state.get(methods_state_key, []))
    method_list = resolve_workspace_methods(selected_workspace, selected_method_list)
    init_seed_list = list(st.session_state.get("config_seed_list", [2]))
    known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
    epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", [20])]
    batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
    cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
    model_list = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
    optimizer_list = list(st.session_state.get("config_optimizer_selected", ["adam"]))
    momentum_list = list(st.session_state.get("config_momentum_selected", [0.1])) if "sgd" in optimizer_list else [0.1]
    grid_size_list = config_builder.parse_int_list(grid_size_list_str)
    neg_integration_list = config_builder.parse_str_list(neg_integration_list_str)
    contrastive_lambda_list = config_builder.parse_float_list(contrastive_lambda_list_str)
    contrastive_margin_list = config_builder.parse_float_list(contrastive_margin_list_str)
    compute_bls_evt = st.session_state.get("config_compute_bls_evt", True)
    return {
        "workspace": selected_workspace,
        "selected_method_list": selected_method_list,
        "method_list": method_list,
        "dataset_list": dataset_list,
        "init_seed_list": init_seed_list,
        "known_classes_list_str": known_classes_list_str,
        "epochs_classifier_list": epochs_classifier_list,
        "batchsize_list": batchsize_list,
        "cd_lr_list": cd_lr_list,
        "model_list": model_list,
        "optimizer_list": optimizer_list,
        "momentum_list": momentum_list,
        "grid_size_list": grid_size_list,
        "neg_integration_list": neg_integration_list,
        "contrastive_lambda_list": contrastive_lambda_list,
        "contrastive_margin_list": contrastive_margin_list,
        "ssl_method": ssl_method,
        "ssl_epochs": int(ssl_epochs),
        "ssl_lr": float(ssl_lr),
        "ssl_weight_decay": float(ssl_weight_decay),
        "ssl_temperature": float(ssl_temperature),
        "ssl_mask_ratio": float(ssl_mask_ratio),
        "ssl_mask_block_size": int(ssl_mask_block_size),
        "ssl_freeze_backbone": bool(ssl_freeze_backbone),
        "compute_bls_evt": bool(compute_bls_evt),
        "device": device,
        "datadir": datadir,
        "save_results": bool(config_save_results),
        "save_classifier": bool(config_save_classifier if config_save_results else False),
        "save_sample_images": bool(save_sample_images),
        "result_dir": config_result_dir,
    }


def _build_sweep_params(inputs, sweep_mode="full", hp_sample_size=None, hp_sample_seed=0):
    params = {
        "workspace": inputs["workspace"],
        "sweep_mode": sweep_mode,
        "hp_sample_size": int(hp_sample_size) if hp_sample_size is not None else None,
        "hp_sample_seed": int(hp_sample_seed),
        "selected_method_list": inputs["selected_method_list"],
        "method_list": inputs["method_list"],
        "dataset_list": inputs["dataset_list"],
        "known_classes_list_str": inputs["known_classes_list_str"],
        "init_seed_list_str": " ".join(str(s) for s in inputs["init_seed_list"]),
        "epochs_classifier_list_str": " ".join(str(e) for e in inputs["epochs_classifier_list"]),
        "batchsize_list_str": " ".join(str(x) for x in inputs["batchsize_list"]),
        "cd_lr_list_str": " ".join(str(x) for x in inputs["cd_lr_list"]),
        "model_list_str": " ".join(inputs["model_list"]),
        "optimizer_list_str": " ".join(inputs["optimizer_list"]),
        "momentum_list_str": " ".join(str(x) for x in inputs["momentum_list"]),
        "grid_size_list_str": " ".join(str(x) for x in inputs["grid_size_list"]),
        "neg_integration_list_str": " ".join(inputs["neg_integration_list"]),
        "contrastive_lambda_list_str": " ".join(str(x) for x in inputs["contrastive_lambda_list"]),
        "contrastive_margin_list_str": " ".join(str(x) for x in inputs["contrastive_margin_list"]),
        "ssl_method": inputs["ssl_method"],
        "ssl_epochs": inputs["ssl_epochs"],
        "ssl_lr": inputs["ssl_lr"],
        "ssl_weight_decay": inputs["ssl_weight_decay"],
        "ssl_temperature": inputs["ssl_temperature"],
        "ssl_mask_ratio": inputs["ssl_mask_ratio"],
        "ssl_mask_block_size": inputs["ssl_mask_block_size"],
        "ssl_freeze_backbone": inputs["ssl_freeze_backbone"],
        "device": inputs["device"],
        "datadir": inputs["datadir"],
        "save_results": inputs["save_results"],
        "save_classifier": inputs["save_classifier"],
        "result_dir": inputs["result_dir"],
        "save_sample_images": inputs["save_sample_images"],
        "compute_bls_evt": inputs["compute_bls_evt"],
    }
    return params


def _save_sweep_to_queue(queue_id, sweep_name, params, experiments, sweep_kind="Sweep"):
    target_queue = data.get_queue(queue_id)
    if not target_queue:
        return False, "Could not resolve the target queue for this sweep."
    q_tag = _queue_slot_q_tag(target_queue)
    n = _next_sweep_index_for_q_tag(q_tag)
    sweep_id = f"sweep-{n}-{q_tag}"
    name = (sweep_name or "").strip() or f"{sweep_kind} {n} - {q_tag}"
    sweep = {"id": sweep_id, "name": name, "created_at": datetime.now().isoformat(), "params": params}
    sweeps = data.load_sweeps()
    sweeps.append(sweep)
    data.save_sweeps(sweeps)
    new_sweep_ids = list(target_queue.get("sweep_ids") or []) + [sweep_id]
    updates = {"sweep_ids": new_sweep_ids}
    if target_queue.get("status") == "idle":
        updates["status"] = "pending"
    data.update_queue(queue_id, **updates)
    return True, f"**Sweep created:** {name} ({len(experiments)} experiments)."
try:
    from experiments.known_layouts import (
        DATASET_CLASS_NAMES,
        describe_grouped_known_token,
        grouped_known_tokens_for_dataset,
        resolve_grouped_known_token,
    )
except ImportError:
    DATASET_CLASS_NAMES = {}
    describe_grouped_known_token = None
    grouped_known_tokens_for_dataset = None
    resolve_grouped_known_token = None

import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

st.set_page_config(page_title="Home - OSR Dashboard", layout="wide", initial_sidebar_state="expanded")

# Dashboard layout: sidebar and main scroll independently; no double full-page scrollbar
DASHBOARD_LAYOUT_CSS = """
<style>
  /* Sidebar: fixed height, own vertical scroll */
  section[data-testid="stSidebar"] { height: 100vh; }
  section[data-testid="stSidebar"] > div { height: 100vh; overflow-y: auto; overflow-x: hidden; }
  /* Main content: fixed height, own vertical scroll */
  section.main .block-container { max-height: calc(100vh - 4rem); overflow-y: auto; overflow-x: hidden; padding-bottom: 2rem; }
  /* Prevent body from scrolling so only sidebar and main have scrollbars */
  div[data-testid="stAppViewContainer"] { height: 100vh; overflow: hidden; }
</style>
"""
st.markdown(DASHBOARD_LAYOUT_CSS, unsafe_allow_html=True)


def start_queue_runner(queue_id):
    """Spawn a separate process to run this queue (so multiple queues can run in parallel)."""
    runner_script = DASHBOARD_DIR / "runner.py"
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logs_dir = DASHBOARD_DIR / "queue_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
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
            "rem Exit 0 = queue finished all experiments (done). Non-zero = error, cancelled, or bad state — keep window open.",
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


# Options
AVAILABLE_DATASETS = ["mnist", "fashion-mnist", "cifar10", "cifar100", "svhn", "tiny-imagenet"]

# Fixed-width labels for balanced pill buttons (dataset key -> display label)
DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "fashion-mnist": "FMNIST",
    "cifar10": "CIF10",
    "cifar100": "CIF100",
    "svhn": "SVHN",
    "tiny-imagenet": "TinyIm",
}

# Short labels for model pills (model key -> display label)
MODEL_DISPLAY_NAMES = {
    "SimpleCNN": "SCNN",
    "SimpleCNN2": "SCNN2",
    "SimpleCNN3": "SCNN3",
    "SimpleCNN4": "SCNN4",
    "SimpleCNN5": "SCNN5",
    "LeNet5": "LeNet5",
    "AlexNetStyleCNN": "AlexNet",
    "LargeCNN": "LCNN",
    "VGG16BN": "VGG16",
    "ResNet18Custom": "RNet18",
}
# All models/datasets for Data Visualization (always show every option, not just sidebar selection)
ALL_VIZ_MODELS = list(MODEL_DISPLAY_NAMES.keys())
ALL_VIZ_DATASETS = list(AVAILABLE_DATASETS)


def _known_preset_label(token):
    """Format grouped preset token for display, e.g. 1_known/variant1 -> 1K-V1."""
    if "/" not in str(token):
        return token
    cf, variant = str(token).split("/", 1)
    n = cf.replace("_known", "")
    v = "V1" if variant == "variant1" else "V2"
    return f"{n}K-{v}"


def _known_class_config_path():
    return PROJECT_ROOT / "experiments" / "known_class_config.json"


def _load_known_class_config():
    path = _known_class_config_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError, TypeError):
        return {}


def _save_known_class_config(data):
    path = _known_class_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def _refresh_grouped_known_layouts_runtime():
    """Reload known layouts after config save so new presets appear immediately."""
    global describe_grouped_known_token, grouped_known_tokens_for_dataset, resolve_grouped_known_token, DATASET_CLASS_NAMES
    try:
        kl = importlib.import_module("experiments.known_layouts")
        kl = importlib.reload(kl)
        if hasattr(kl, "_load_grouped_known_layouts"):
            kl.GROUPED_KNOWN_LAYOUTS = kl._load_grouped_known_layouts()
        describe_grouped_known_token = getattr(kl, "describe_grouped_known_token", describe_grouped_known_token)
        grouped_known_tokens_for_dataset = getattr(kl, "grouped_known_tokens_for_dataset", grouped_known_tokens_for_dataset)
        resolve_grouped_known_token = getattr(kl, "resolve_grouped_known_token", resolve_grouped_known_token)
        DATASET_CLASS_NAMES = getattr(kl, "DATASET_CLASS_NAMES", DATASET_CLASS_NAMES)
    except Exception:
        pass


def _num_classes_for_dataset(ds_name):
    if ds_name in ("mnist", "fashion-mnist", "cifar10", "svhn"):
        return 10
    if ds_name == "cifar100":
        return 100
    if ds_name == "tiny-imagenet":
        return 200
    return 10


def _load_similarity_scores_for_preset(dataset, selected_classes):
    dataset_dir = PROJECT_ROOT / "results" / "class_similarity" / dataset
    if not dataset_dir.exists():
        return None, "No similarity outputs found. Run similarity study first."
    if len(selected_classes) < 2:
        return None, "Select at least 2 classes to compute preset similarity."

    def _upper_mean(matrix, indices):
        vals = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                vals.append(float(matrix[indices[i]][indices[j]]))
        return (sum(vals) / len(vals)) if vals else None

    rows = []
    for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir() and p.name != "cross_model"):
        p = model_dir / "aggregate" / "confusion_similarity_mean.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            matrix = data.get("matrix")
            if not isinstance(matrix, list):
                continue
            m = _upper_mean(matrix, selected_classes)
            if m is None:
                continue
            rows.append(
                {
                    "model": model_dir.name,
                    "avg_intra_class_similarity": float(m),
                    "diversity_score": float(1.0 - m),
                }
            )
        except Exception:
            continue
    if not rows:
        return None, "Similarity files found, but aggregate matrices are missing."
    rows = sorted(rows, key=lambda x: x["avg_intra_class_similarity"])
    return rows, None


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
    running_pos = current_index if (current_cfg is not None and current_index < total) else None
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


def _compact_exp_line(c):
    """One-line summary of an experiment config."""
    d = c.get("dataset", "?")
    m = c.get("method", "?")
    s = c.get("init_seed", "?")
    k = c.get("num_known_classes", "?")
    e = c.get("epochs_classifier", "?")
    return f"{d} | {m} | seed {s} | known {k} | {e} ep"


QUEUE_LABELS = ["Queue A", "Queue B", "Queue C", "Queue D"]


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

# --- Monitor & Configuration page ---
if "monitor_expanded_queue_id" not in st.session_state:
    st.session_state["monitor_expanded_queue_id"] = None

st.title("OSR Experiment Dashboard")
st.caption("**Experiment** -> **Sweep** (one config -> many experiments) -> **Queue** (ordered sweeps, sequential). Multiple **queues** run in parallel.")

# ---- Configuration in sidebar (previously the Configuration tab) ----
with st.sidebar:
    st.markdown("### Configuration")
    st.caption("Create sweeps and assign them to queues. Monitoring is on the main area.")

    # Pill selections live in session_state (buttons can't be inside form and toggle correctly)
    if "config_selected_datasets" not in st.session_state:
        st.session_state["config_selected_datasets"] = ["mnist"]
    if "config_workspace" not in st.session_state:
        st.session_state["config_workspace"] = "main_experiments"
    if "config_seed_list" not in st.session_state:
        st.session_state["config_seed_list"] = [2]
    if "config_known_classes_list" not in st.session_state:
        st.session_state["config_known_classes_list"] = ["5_known/variant1"]
    if "config_epochs_list" not in st.session_state:
        st.session_state["config_epochs_list"] = [20]

    ws_keys = workspace_keys()
    current_ws = st.session_state["config_workspace"] if st.session_state["config_workspace"] in ws_keys else ws_keys[0]
    st.caption("Workspace")
    ws_cols = st.columns(len(ws_keys))
    for i, ws_key in enumerate(ws_keys):
        label = WORKSPACE_CONFIGS[ws_key]["label"]
        btn_label = label
        if ws_cols[i].button(btn_label, key=f"config_ws_btn_{ws_key}", type="primary" if ws_key == current_ws else "secondary"):
            if ws_key != current_ws:
                st.session_state["config_workspace"] = ws_key
                st.rerun()
    selected_workspace = st.session_state["config_workspace"]
    workspace_cfg = WORKSPACE_CONFIGS[selected_workspace]
    available_methods = workspace_cfg["available_methods"]
    methods_state_key = f"config_selected_methods_{selected_workspace}"
    if methods_state_key not in st.session_state:
        st.session_state[methods_state_key] = list(workspace_cfg.get("default_methods") or [])

    # Top row: short name | Save toggle | Queue (single-select)
    config_slots = _ensure_fixed_queues()
    config_slots = (config_slots + [None] * 4)[:4]
    queue_options = [QUEUE_LABELS[i] for i in range(4) if config_slots[i] is not None]
    queue_option_to_id = {QUEUE_LABELS[i]: config_slots[i]["id"] for i in range(4) if config_slots[i] is not None}

    name_col, save_col, queue_col = st.columns([1, 1, 2])
    with name_col:
        sweep_name = st.text_input(
            "Sweep name",
            value="",
            placeholder="Blank → Sweep 1 - Q1, Sweep 2 - Q1, … (per queue) or type a custom name",
            key="config_sweep_name",
            max_chars=80,
        )
    with save_col:
        config_save_results = st.checkbox("Save results", value=True, key="config_save_results")
        config_save_classifier = st.checkbox("Save classifier", value=True, key="config_save_classifier", help="When saving results, also save model weights.")
    with queue_col:
        if queue_options:
            add_to_queue_sel = st.radio("Queue", options=queue_options, index=0, key="config_add_to_queue", horizontal=True, label_visibility="visible")
        else:
            add_to_queue_sel = None
            st.caption("Queue bootstrap in progress. Reload if this persists.")
    config_result_dir = workspace_cfg["result_dir"]

    st.subheader("Primary settings")
    st.caption("Click pills to select; selected are filled. These become part of the sweep.")

    # Seed pills: fixed 1..6 plus rand (10..100). Rand generates a new value on reselect.
    if "config_seed_fixed_selected" not in st.session_state:
        existing = st.session_state.get("config_seed_list", [2])
        st.session_state["config_seed_fixed_selected"] = [
            int(x) for x in existing if str(x).isdigit() and int(x) in [1, 2, 3, 4, 5, 6]
        ]
    if "config_seed_rand_selected" not in st.session_state:
        st.session_state["config_seed_rand_selected"] = False
    if "config_seed_rand_value" not in st.session_state:
        st.session_state["config_seed_rand_value"] = None

    st.write("**Seed**")
    seed_pill_cols = st.columns(7)
    fixed_seed_selected = set(st.session_state.get("config_seed_fixed_selected", []))
    for idx, seed_value in enumerate([1, 2, 3, 4, 5, 6]):
        with seed_pill_cols[idx]:
            is_selected = seed_value in fixed_seed_selected
            if st.button(str(seed_value), key=f"pill_seed_{seed_value}", type="primary" if is_selected else "secondary"):
                if is_selected:
                    fixed_seed_selected.discard(seed_value)
                else:
                    fixed_seed_selected.add(seed_value)
                st.session_state["config_seed_fixed_selected"] = sorted(fixed_seed_selected)
                st.rerun()

    with seed_pill_cols[6]:
        rand_selected = bool(st.session_state.get("config_seed_rand_selected", False))
        rand_value = st.session_state.get("config_seed_rand_value")
        rand_label = str(rand_value) if (rand_selected and rand_value is not None) else "rand"
        if st.button(rand_label, key="pill_seed_rand", type="primary" if rand_selected else "secondary"):
            if rand_selected:
                st.session_state["config_seed_rand_selected"] = False
                st.session_state["config_seed_rand_value"] = None
            else:
                st.session_state["config_seed_rand_selected"] = True
                st.session_state["config_seed_rand_value"] = random.randint(10, 100)
            st.rerun()

    seed_list = list(st.session_state.get("config_seed_fixed_selected", []))
    if st.session_state.get("config_seed_rand_selected") and st.session_state.get("config_seed_rand_value") is not None:
        seed_list.append(int(st.session_state["config_seed_rand_value"]))
    st.session_state["config_seed_list"] = seed_list
    selected_seed_text = ", ".join(str(s) for s in seed_list) if seed_list else "none"
    st.caption(f"Selected: {selected_seed_text}")

    # Dataset pills (abbreviated labels for balanced width; full name in tooltip)
    st.write("**Dataset**")
    ds_cols = st.columns(len(AVAILABLE_DATASETS))
    for idx, d in enumerate(AVAILABLE_DATASETS):
        with ds_cols[idx]:
            label = DATASET_DISPLAY_NAMES.get(d, d).strip()
            selected = d in st.session_state["config_selected_datasets"]
            if st.button(label, key=f"pill_ds_{d}", type="primary" if selected else "secondary", help=d):
                sel = list(st.session_state["config_selected_datasets"])
                if d in sel:
                    sel.remove(d)
                else:
                    sel.append(d)
                st.session_state["config_selected_datasets"] = sel
                st.rerun()
    _ds_sel = st.session_state["config_selected_datasets"]
    st.caption(f"Selected: {', '.join(DATASET_DISPLAY_NAMES.get(d, d).strip() for d in _ds_sel) or 'none'}")

    # Known classes: grouped presets only (editable from Preset Editor page)
    st.write("**Known classes**")
    kc_list = st.session_state["config_known_classes_list"]
    selected_datasets_for_known = list(st.session_state.get("config_selected_datasets", [])) or ["mnist"]
    grouped_tokens_set = set()
    if grouped_known_tokens_for_dataset is not None:
        for ds_name in selected_datasets_for_known:
            for token in grouped_known_tokens_for_dataset(ds_name):
                grouped_tokens_set.add(token)
    # Canonical order: 1K-V1..9K-V1 then 1K-V2..9K-V2 (so V1 row, then V2 row)
    canonical_order = [f"{k}_known/variant1" for k in range(1, 10)] + [f"{k}_known/variant2" for k in range(1, 10)]
    grouped_tokens = [t for t in canonical_order if t in grouped_tokens_set]
    # Keep only grouped preset tokens in session (drop legacy custom values like "5")
    if grouped_tokens and kc_list:
        valid = [x for x in kc_list if x in grouped_tokens_set]
        if valid != kc_list:
            st.session_state["config_known_classes_list"] = valid
            st.rerun()
        kc_list = st.session_state["config_known_classes_list"]
    if grouped_tokens:
        st.caption("Select preset(s). Use Preset Editor page to modify class mappings.")
        v1_tokens = [t for t in grouped_tokens if t.endswith("/variant1")]
        v2_tokens = [t for t in grouped_tokens if t.endswith("/variant2")]
        for row_label, tokens_in_row in [("V1", v1_tokens), ("V2", v2_tokens)]:
            if not tokens_in_row:
                continue
            cols = st.columns(len(tokens_in_row))
            for idx, token in enumerate(tokens_in_row):
                with cols[idx]:
                    label = _known_preset_label(token)
                    is_selected = token in kc_list
                    if st.button(label, key=f"pill_known_grouped_{token}", type="primary" if is_selected else "secondary"):
                        sel = list(kc_list)
                        if token in sel:
                            sel.remove(token)
                        else:
                            sel.append(token)
                        st.session_state["config_known_classes_list"] = sel
                        st.rerun()
        st.caption(f"Selected: {', '.join(_known_preset_label(t) for t in kc_list) or 'none'}")
        if describe_grouped_known_token is not None and kc_list:
            for token in kc_list:
                preview_parts = []
                for ds_name in selected_datasets_for_known:
                    desc = describe_grouped_known_token(ds_name, token)
                    if desc:
                        preview_parts.append(f"{ds_name}: {{{desc}}}")
                if preview_parts:
                    st.caption(f"{_known_preset_label(token)} → {' | '.join(preview_parts)}")

    # Method pills (wrapped in 4 columns so long names fit)
    st.write("**Method**")
    n_method_cols = 4
    method_cols = st.columns(n_method_cols)
    for idx, m in enumerate(available_methods):
        with method_cols[idx % n_method_cols]:
            selected = m in st.session_state[methods_state_key]
            if st.button(m, key=f"pill_method_{m}", type="primary" if selected else "secondary"):
                sel = list(st.session_state[methods_state_key])
                if m in sel:
                    sel.remove(m)
                else:
                    sel.append(m)
                st.session_state[methods_state_key] = sel
                st.rerun()
    st.caption(f"Selected: {', '.join(st.session_state[methods_state_key]) or 'none'}")

    # Model (architecture) pills - from models.py
    AVAILABLE_MODELS = [
        "SimpleCNN", "SimpleCNN2", "SimpleCNN3", "SimpleCNN4", "SimpleCNN5",
        "LeNet5", "AlexNetStyleCNN", "LargeCNN", "VGG16BN", "ResNet18Custom",
    ]
    if "config_model_selected" not in st.session_state:
        st.session_state["config_model_selected"] = ["SimpleCNN2"]
    st.write("**Model**")
    n_model_cols = 4
    model_cols = st.columns(n_model_cols)
    model_selected = set(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
    for idx, m in enumerate(AVAILABLE_MODELS):
        with model_cols[idx % n_model_cols]:
            label = MODEL_DISPLAY_NAMES.get(m, m)
            is_selected = m in model_selected
            if st.button(label, key=f"pill_model_{m}", type="primary" if is_selected else "secondary", help=m):
                sel = list(model_selected)
                if m in sel:
                    sel.remove(m)
                else:
                    sel.append(m)
                if not sel:
                    sel = ["SimpleCNN2"]
                st.session_state["config_model_selected"] = sel
                st.rerun()
    _mod_sel = st.session_state.get("config_model_selected", ["SimpleCNN2"])
    st.caption(f"Selected: {', '.join(MODEL_DISPLAY_NAMES.get(m, m) for m in _mod_sel) or 'none'}")

    # Epochs: quick pills (20, 100) + optional custom entry
    if "config_epochs_fixed_selected" not in st.session_state:
        existing_epochs = [int(x) for x in st.session_state.get("config_epochs_list", [20])]
        st.session_state["config_epochs_fixed_selected"] = [e for e in existing_epochs if e in [1, 20, 100]]
    if "config_epochs_custom_enabled" not in st.session_state:
        st.session_state["config_epochs_custom_enabled"] = any(int(x) not in [1, 20, 100] for x in st.session_state.get("config_epochs_list", [20]))
    if "config_epochs_custom_values" not in st.session_state:
        st.session_state["config_epochs_custom_values"] = [int(x) for x in st.session_state.get("config_epochs_list", [20]) if int(x) not in [1, 20, 100]]

    st.write("**Epochs**")
    ep_pill_cols = st.columns(4)
    fixed_epochs_selected = set(st.session_state.get("config_epochs_fixed_selected", []))
    for idx, ep in enumerate([1, 20, 100]):
        with ep_pill_cols[idx]:
            is_selected = ep in fixed_epochs_selected
            if st.button(str(ep), key=f"pill_epochs_{ep}", type="primary" if is_selected else "secondary"):
                if is_selected:
                    fixed_epochs_selected.discard(ep)
                else:
                    fixed_epochs_selected.add(ep)
                st.session_state["config_epochs_fixed_selected"] = sorted(fixed_epochs_selected)
                st.rerun()

    with ep_pill_cols[3]:
        custom_enabled = bool(st.session_state.get("config_epochs_custom_enabled", False))
        if st.button("custom", key="pill_epochs_custom", type="primary" if custom_enabled else "secondary"):
            st.session_state["config_epochs_custom_enabled"] = not custom_enabled
            if custom_enabled:
                st.session_state["config_epochs_custom_values"] = []
            st.rerun()

    if st.session_state.get("config_epochs_custom_enabled", False):
        custom_epochs = st.session_state.get("config_epochs_custom_values", [])
        custom_widths = [1, 2, 1] + [1] * len(custom_epochs) if custom_epochs else [1, 2, 1]
        custom_cols = st.columns(custom_widths)
        with custom_cols[0]:
            st.write("Custom")
        with custom_cols[1]:
            new_epochs = st.number_input("Epochs value", min_value=1, value=20, key="epochs_new", label_visibility="collapsed")
        with custom_cols[2]:
            add_ep_btn = st.button("Add", key="add_epochs")
        if add_ep_btn:
            if int(new_epochs) not in custom_epochs:
                st.session_state["config_epochs_custom_values"] = custom_epochs + [int(new_epochs)]
            st.rerun()
        for i, e in enumerate(custom_epochs):
            with custom_cols[3 + i]:
                if st.button(f"x {e}", key=f"rem_epochs_{i}", type="primary"):
                    st.session_state["config_epochs_custom_values"] = [x for j, x in enumerate(custom_epochs) if j != i]
                    st.rerun()

    epochs_list = list(st.session_state.get("config_epochs_fixed_selected", []))
    if st.session_state.get("config_epochs_custom_enabled", False):
        epochs_list.extend(st.session_state.get("config_epochs_custom_values", []))
    # De-duplicate while preserving order
    seen_epochs = set()
    ordered_epochs = []
    for e in epochs_list:
        e = int(e)
        if e not in seen_epochs:
            seen_epochs.add(e)
            ordered_epochs.append(e)
    st.session_state["config_epochs_list"] = ordered_epochs
    selected_epochs_text = ", ".join(str(e) for e in ordered_epochs) if ordered_epochs else "none"
    st.caption(f"Selected: {selected_epochs_text}")

    # Learning rate: 0.1, 0.01, 0.001, 0.0001 + custom (like epochs)
    LR_FIXED_OPTIONS = [0.1, 0.01, 0.001, 0.0001]
    if "config_lr_fixed_selected" not in st.session_state:
        existing_lr = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
        st.session_state["config_lr_fixed_selected"] = [x for x in existing_lr if x in LR_FIXED_OPTIONS]
    if "config_lr_custom_enabled" not in st.session_state:
        existing_lr = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
        st.session_state["config_lr_custom_enabled"] = any(x not in LR_FIXED_OPTIONS for x in existing_lr)
    if "config_lr_custom_values" not in st.session_state:
        existing_lr = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
        st.session_state["config_lr_custom_values"] = [x for x in existing_lr if x not in LR_FIXED_OPTIONS]
    if "config_lr_list" not in st.session_state:
        st.session_state["config_lr_list"] = [0.001]

    st.write("**Learning rate**")
    lr_pill_cols = st.columns(5)
    lr_fixed_selected = set(st.session_state.get("config_lr_fixed_selected", []))
    for idx, lr in enumerate(LR_FIXED_OPTIONS):
        with lr_pill_cols[idx]:
            is_selected = lr in lr_fixed_selected
            label = str(lr) if lr >= 0.01 else f"{lr:.4f}"
            if st.button(label, key=f"pill_lr_{lr}", type="primary" if is_selected else "secondary"):
                if is_selected:
                    lr_fixed_selected.discard(lr)
                else:
                    lr_fixed_selected.add(lr)
                st.session_state["config_lr_fixed_selected"] = sorted(lr_fixed_selected)
                st.rerun()
    with lr_pill_cols[4]:
        lr_custom_enabled = bool(st.session_state.get("config_lr_custom_enabled", False))
        if st.button("custom", key="pill_lr_custom", type="primary" if lr_custom_enabled else "secondary"):
            st.session_state["config_lr_custom_enabled"] = not lr_custom_enabled
            if lr_custom_enabled:
                st.session_state["config_lr_custom_values"] = []
            st.rerun()

    if st.session_state.get("config_lr_custom_enabled", False):
        custom_lr = st.session_state.get("config_lr_custom_values", [])
        lr_custom_widths = [1, 2, 1] + [1] * len(custom_lr) if custom_lr else [1, 2, 1]
        lr_custom_cols = st.columns(lr_custom_widths)
        with lr_custom_cols[0]:
            st.write("Custom")
        with lr_custom_cols[1]:
            new_lr = st.number_input("LR value", min_value=1e-6, value=5e-4, step=1e-5, format="%.2e", key="lr_new", label_visibility="collapsed")
        with lr_custom_cols[2]:
            add_lr_btn = st.button("Add", key="add_lr")
        if add_lr_btn and new_lr not in custom_lr:
            st.session_state["config_lr_custom_values"] = custom_lr + [float(new_lr)]
            st.rerun()
        for i, lr_val in enumerate(custom_lr):
            with lr_custom_cols[3 + i]:
                if st.button(f"x {lr_val:.2e}", key=f"rem_lr_{i}", type="primary"):
                    st.session_state["config_lr_custom_values"] = [x for j, x in enumerate(custom_lr) if j != i]
                    st.rerun()

    lr_list = list(st.session_state.get("config_lr_fixed_selected", []))
    if st.session_state.get("config_lr_custom_enabled", False):
        lr_list.extend(st.session_state.get("config_lr_custom_values", []))
    seen_lr = set()
    ordered_lr = []
    for x in lr_list:
        x = float(x)
        if x not in seen_lr:
            seen_lr.add(x)
            ordered_lr.append(x)
    st.session_state["config_lr_list"] = ordered_lr
    lr_caption = ", ".join(f"{x:.4f}" if x < 0.01 else str(x) for x in ordered_lr) if ordered_lr else "none"
    st.caption(f"Selected: {lr_caption}")

    # Optimizer: sgd, adam, adamw. Momentum pills are only relevant for sgd.
    if "config_optimizer_selected" not in st.session_state:
        st.session_state["config_optimizer_selected"] = ["adam"]
    if "config_momentum_selected" not in st.session_state:
        st.session_state["config_momentum_selected"] = [0.1]

    st.write("**Optimizer**")
    opt_cols = st.columns(3)
    optimizer_selected = set(st.session_state.get("config_optimizer_selected", ["adam"]))
    for idx, opt in enumerate(["sgd", "adam", "adamw"]):
        with opt_cols[idx]:
            is_selected = opt in optimizer_selected
            if st.button(opt, key=f"pill_optimizer_{opt}", type="primary" if is_selected else "secondary"):
                if is_selected:
                    optimizer_selected.discard(opt)
                else:
                    optimizer_selected.add(opt)
                if not optimizer_selected:
                    optimizer_selected.add("adam")
                st.session_state["config_optimizer_selected"] = sorted(optimizer_selected)
                st.rerun()
    st.caption(f"Selected: {', '.join(st.session_state.get('config_optimizer_selected', ['adam'])) or 'none'}")

    if "sgd" in st.session_state.get("config_optimizer_selected", []):
        st.write("**Momentum** (for SGD)")
        MOMENTUM_OPTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        mom_cols = st.columns(len(MOMENTUM_OPTIONS))
        momentum_selected = set(st.session_state.get("config_momentum_selected", [0.1]))
        for idx, mom in enumerate(MOMENTUM_OPTIONS):
            with mom_cols[idx]:
                is_selected = mom in momentum_selected
                if st.button(str(mom), key=f"pill_momentum_{mom}", type="primary" if is_selected else "secondary"):
                    if is_selected:
                        momentum_selected.discard(mom)
                    else:
                        momentum_selected.add(mom)
                    st.session_state["config_momentum_selected"] = sorted(momentum_selected) if momentum_selected else [0.1]
                    st.rerun()
        st.caption(f"Selected: {', '.join(str(m) for m in st.session_state.get('config_momentum_selected', [0.1]))}")

    # Batch size: pills 16, 32, 64, 128, 256
    if "config_batch_size_selected" not in st.session_state:
        st.session_state["config_batch_size_selected"] = [64]
    BATCH_SIZE_OPTIONS = [16, 32, 64, 128, 256]
    st.write("**Batch size**")
    bs_cols = st.columns(len(BATCH_SIZE_OPTIONS))
    batch_size_selected = set(st.session_state.get("config_batch_size_selected", [64]))
    for idx, bs in enumerate(BATCH_SIZE_OPTIONS):
        with bs_cols[idx]:
            is_selected = bs in batch_size_selected
            if st.button(str(bs), key=f"pill_batch_size_{bs}", type="primary" if is_selected else "secondary"):
                if is_selected:
                    batch_size_selected.discard(bs)
                else:
                    batch_size_selected.add(bs)
                if not batch_size_selected:
                    batch_size_selected.add(64)
                st.session_state["config_batch_size_selected"] = sorted(batch_size_selected)
                st.rerun()
    st.caption(f"Selected: {', '.join(str(x) for x in st.session_state.get('config_batch_size_selected', [64]))}")

    # Negative-ablation specific controls (outside Advanced settings).
    neg_integration_list_str = "kplus1"
    contrastive_lambda_list_str = "0.2"
    contrastive_margin_list_str = "0.0"
    if selected_workspace == "negative_ablation":
        st.write("**Negative integration**")
        neg_modes = ["kplus1", "k", "kk", "contrastive"]
        if "config_neg_integration_selected" not in st.session_state:
            defaults = list(workspace_cfg.get("default_neg_integration", ["kplus1"]))
            st.session_state["config_neg_integration_selected"] = [m for m in defaults if m in neg_modes] or ["kplus1"]

        neg_cols = st.columns(len(neg_modes))
        selected_neg_modes = set(st.session_state.get("config_neg_integration_selected", []))
        for idx, mode in enumerate(neg_modes):
            with neg_cols[idx]:
                is_selected = mode in selected_neg_modes
                if st.button(
                    mode,
                    key=f"pill_neg_mode_{mode}",
                    type="primary" if is_selected else "secondary",
                ):
                    if is_selected:
                        selected_neg_modes.discard(mode)
                    else:
                        selected_neg_modes.add(mode)
                    if not selected_neg_modes:
                        selected_neg_modes.add("kplus1")
                    st.session_state["config_neg_integration_selected"] = [m for m in neg_modes if m in selected_neg_modes]
                    st.rerun()
        selected_neg_modes = st.session_state.get("config_neg_integration_selected", ["kplus1"])
        neg_integration_list_str = " ".join(selected_neg_modes)
        st.caption(f"Selected: {', '.join(selected_neg_modes)}")
        if "contrastive" in selected_neg_modes:
            contrastive_cols = st.columns(2)
            with contrastive_cols[0]:
                contrastive_lambda_list_str = st.text_input(
                    "Contrastive lambda list",
                    value="0.2",
                    help="Used only when contrastive is selected.",
                    key="config_contrastive_lambda_list",
                )
            with contrastive_cols[1]:
                contrastive_margin_list_str = st.text_input(
                    "Contrastive margin list",
                    value="0.0",
                    help="Used only when contrastive is selected.",
                    key="config_contrastive_margin_list",
                )
        # BLS / EVT unknown detection (computed for all integration types when enabled)
        st.write("**Unknown detection**")
        st.checkbox(
            "Compute BLS & EVT",
            value=True,
            key="config_compute_bls_evt",
            help="Compute BLS and EVT unknown accuracy for all integration types (k, kk, k+1, contrastive).",
        )
        st.caption("BLS and EVT use max-logit thresholds from training data. Shown in Results under Unknown acc → BLS / EVT.")

    with st.expander("Advanced settings (grid/device/SSL)", expanded=False):
        grid_size_list_str = st.text_input("Grid size list (space-separated)", value="2")
        device = st.text_input("Device", value="cuda:0")
        datadir = st.text_input("Data directory", value=str(PROJECT_ROOT / "data"))
        save_sample_images = st.checkbox("Save sample images", value=False)
        if selected_workspace == "ssl_ablation":
            ssl_method = st.selectbox(
                "SSL pretraining method",
                options=["none", "jigsaw", "masked_prediction", "contrastive"],
                index=0,
                help="If not 'none', SSL pretraining runs before supervised OSR training.",
            )
            ssl_epochs = st.number_input("SSL epochs", min_value=1, value=10, step=1)
            ssl_lr = st.number_input("SSL learning rate", min_value=1e-6, value=1e-3, step=1e-4, format="%.6f")
            ssl_weight_decay = st.number_input("SSL weight decay", min_value=0.0, value=1e-5, step=1e-5, format="%.6f")
            ssl_temperature = st.number_input("SSL contrastive temperature", min_value=0.01, value=0.2, step=0.01)
            ssl_mask_ratio = st.number_input("SSL mask ratio", min_value=0.05, max_value=0.95, value=0.4, step=0.05)
            ssl_mask_block_size = st.number_input("SSL mask block size", min_value=1, value=4, step=1)
            ssl_freeze_backbone = st.checkbox("Freeze backbone after SSL pretraining", value=False)
        else:
            ssl_method = "none"
            ssl_epochs = 10
            ssl_lr = 1e-3
            ssl_weight_decay = 1e-5
            ssl_temperature = 0.2
            ssl_mask_ratio = 0.4
            ssl_mask_block_size = 4
            ssl_freeze_backbone = False

    with st.form("config_form"):
        # Live estimate: total experiments generated by current selections.
        total_experiments = None
        total_epochs_sweep = None
        try:
            _dataset_list = st.session_state.get("config_selected_datasets", [])
            _selected_method_list = st.session_state.get(methods_state_key, [])
            _method_list = resolve_workspace_methods(selected_workspace, _selected_method_list)
            _init_seed_list = list(st.session_state.get("config_seed_list", [2]))
            _known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
            _epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", [20])]
            _batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
            _cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
            _model_list = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
            _optimizer_list = list(st.session_state.get("config_optimizer_selected", ["adam"]))
            _momentum_list = list(st.session_state.get("config_momentum_selected", [0.1])) if "sgd" in _optimizer_list else [0.1]
            _grid_size_list = config_builder.parse_int_list(grid_size_list_str)
            _neg_integration_list = config_builder.parse_str_list(neg_integration_list_str)
            _contrastive_lambda_list = config_builder.parse_float_list(contrastive_lambda_list_str)
            _contrastive_margin_list = config_builder.parse_float_list(contrastive_margin_list_str)
            _compute_bls_evt = st.session_state.get("config_compute_bls_evt", True)
            _optional_cfg_kwargs = {
                "neg_integration_list": _neg_integration_list,
                "contrastive_lambda_list": _contrastive_lambda_list,
                "contrastive_margin_list": _contrastive_margin_list,
                "compute_bls_evt": _compute_bls_evt,
                "ssl_method": ssl_method,
                "ssl_epochs": int(ssl_epochs),
                "ssl_lr": float(ssl_lr),
                "ssl_weight_decay": float(ssl_weight_decay),
                "ssl_temperature": float(ssl_temperature),
                "ssl_mask_ratio": float(ssl_mask_ratio),
                "ssl_mask_block_size": int(ssl_mask_block_size),
                "ssl_freeze_backbone": bool(ssl_freeze_backbone),
            }
            _supported_kwargs = set(inspect.signature(config_builder.build_configs).parameters.keys())
            _filtered_optional_kwargs = {k: v for k, v in _optional_cfg_kwargs.items() if k in _supported_kwargs}
            _configs_preview = config_builder.build_configs(
                _method_list, _dataset_list, _known_classes_list_str,
                _init_seed_list, _batchsize_list, _cd_lr_list, _epochs_classifier_list,
                _model_list, _optimizer_list, _momentum_list, _grid_size_list,
                device, datadir, config_save_results, config_save_classifier if config_save_results else False, config_result_dir, save_sample_images,
                **_filtered_optional_kwargs,
            )
            total_experiments = len(_configs_preview)
            total_epochs_sweep = sum(int(c.get("epochs_classifier", 0) or 0) for c in _configs_preview)
        except Exception:
            total_experiments = None
            total_epochs_sweep = None
        cnt_col, ep_col = st.columns(2)
        with cnt_col:
            if total_experiments is None:
                st.caption("Total experiments: —")
            else:
                st.caption(f"Total experiments: **{total_experiments}**")
        with ep_col:
            if total_epochs_sweep is None:
                st.caption("Total epochs: —")
            else:
                st.caption(f"Total epochs: **{total_epochs_sweep}**")
        submitted = st.form_submit_button("Create Full Sweep")

    if submitted:
        dataset_list = st.session_state.get("config_selected_datasets", [])
        selected_method_list = st.session_state.get(methods_state_key, [])
        method_list = resolve_workspace_methods(selected_workspace, selected_method_list)
        if not selected_method_list:
            st.error("Select at least one method (click the method pills above).")
        elif not dataset_list:
            st.error("Select at least one dataset (click the dataset pills above).")
        elif not st.session_state.get("config_seed_list"):
            st.error("Select at least one seed pill.")
        elif not st.session_state.get("config_known_classes_list"):
            st.error("Select at least one known-class preset (click the pills above).")
        elif not st.session_state.get("config_epochs_list"):
            st.error("Add at least one epochs value (number + Add).")
        elif not queue_options or not add_to_queue_sel:
            st.error("Queues A/B/C/D are not ready yet. Please reload the app.")
        elif not st.session_state.get("config_model_selected"):
            st.error("Select at least one model (click the model pills above).")
        elif not st.session_state.get("config_lr_list"):
            st.error("Select at least one learning rate (click the learning rate pills above).")
        elif not st.session_state.get("config_optimizer_selected"):
            st.error("Select at least one optimizer (sgd, adam, or adamw).")
        else:
            try:
                init_seed_list = list(st.session_state.get("config_seed_list", [2]))
                known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
                epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", [20])]
                batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
                batchsize_list_str = " ".join(str(x) for x in batchsize_list)
                cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
                model_list_parsed = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
                optimizer_list = list(st.session_state.get("config_optimizer_selected", ["adam"]))
                momentum_list = list(st.session_state.get("config_momentum_selected", [0.1])) if "sgd" in st.session_state.get("config_optimizer_selected", []) else [0.1]
                grid_size_list = config_builder.parse_int_list(grid_size_list_str)
                model_list_str = " ".join(model_list_parsed)
                cd_lr_list_str = " ".join(str(x) for x in cd_lr_list)
                optimizer_list_str = " ".join(optimizer_list)
                momentum_list_str = " ".join(str(m) for m in momentum_list)
                neg_integration_list = config_builder.parse_str_list(neg_integration_list_str)
                contrastive_lambda_list = config_builder.parse_float_list(contrastive_lambda_list_str)
                contrastive_margin_list = config_builder.parse_float_list(contrastive_margin_list_str)
            except Exception as e:
                st.error(f"Invalid list values: {e}")
            else:
                compute_bls_evt = st.session_state.get("config_compute_bls_evt", True)
                optional_cfg_kwargs = {
                    "neg_integration_list": neg_integration_list,
                    "contrastive_lambda_list": contrastive_lambda_list,
                    "contrastive_margin_list": contrastive_margin_list,
                    "compute_bls_evt": compute_bls_evt,
                    "ssl_method": ssl_method,
                    "ssl_epochs": int(ssl_epochs),
                    "ssl_lr": float(ssl_lr),
                    "ssl_weight_decay": float(ssl_weight_decay),
                    "ssl_temperature": float(ssl_temperature),
                    "ssl_mask_ratio": float(ssl_mask_ratio),
                    "ssl_mask_block_size": int(ssl_mask_block_size),
                    "ssl_freeze_backbone": bool(ssl_freeze_backbone),
                }
                supported_kwargs = set(inspect.signature(config_builder.build_configs).parameters.keys())
                filtered_optional_kwargs = {k: v for k, v in optional_cfg_kwargs.items() if k in supported_kwargs}
                experiments = config_builder.build_configs(
                    method_list, dataset_list, known_classes_list_str,
                    init_seed_list, batchsize_list, cd_lr_list, epochs_classifier_list,
                    model_list_parsed, optimizer_list, momentum_list, grid_size_list,
                    device, datadir, config_save_results, config_save_classifier if config_save_results else False, config_result_dir, save_sample_images,
                    **filtered_optional_kwargs,
                )
                if not experiments:
                    st.warning("No experiments generated.")
                else:
                    selected_queue_id = queue_option_to_id.get(add_to_queue_sel)
                    if not selected_queue_id and queue_options:
                        selected_queue_id = queue_option_to_id.get(queue_options[0])
                    target_queue = data.get_queue(selected_queue_id) if selected_queue_id else None
                    if not target_queue:
                        st.error("Could not resolve the target queue for this sweep.")
                    else:
                        q_tag = _queue_slot_q_tag(target_queue)
                        n = _next_sweep_index_for_q_tag(q_tag)
                        sweep_id = f"sweep-{n}-{q_tag}"
                        name = (sweep_name or "").strip() or f"Sweep {n} - {q_tag}"
                        params = {
                            "workspace": selected_workspace,
                            "selected_method_list": selected_method_list,
                            "method_list": method_list, "dataset_list": dataset_list, "known_classes_list_str": known_classes_list_str,
                            "init_seed_list_str": " ".join(str(s) for s in init_seed_list), "epochs_classifier_list_str": " ".join(str(e) for e in epochs_classifier_list),
                            "batchsize_list_str": batchsize_list_str, "cd_lr_list_str": cd_lr_list_str, "model_list_str": model_list_str,
                            "optimizer_list_str": optimizer_list_str, "momentum_list_str": momentum_list_str, "grid_size_list_str": grid_size_list_str,
                            "neg_integration_list_str": neg_integration_list_str,
                            "contrastive_lambda_list_str": contrastive_lambda_list_str,
                            "contrastive_margin_list_str": contrastive_margin_list_str,
                            "ssl_method": ssl_method,
                            "ssl_epochs": int(ssl_epochs),
                            "ssl_lr": float(ssl_lr),
                            "ssl_weight_decay": float(ssl_weight_decay),
                            "ssl_temperature": float(ssl_temperature),
                            "ssl_mask_ratio": float(ssl_mask_ratio),
                            "ssl_mask_block_size": int(ssl_mask_block_size),
                            "ssl_freeze_backbone": bool(ssl_freeze_backbone),
                            "device": device, "datadir": datadir, "save_results": config_save_results, "save_classifier": config_save_classifier if config_save_results else False,
                            "result_dir": config_result_dir, "save_sample_images": save_sample_images,
                            "compute_bls_evt": compute_bls_evt,
                        }
                        sweep = {"id": sweep_id, "name": name, "created_at": datetime.now().isoformat(), "params": params}
                        sweeps = data.load_sweeps()
                        sweeps.append(sweep)
                        data.save_sweeps(sweeps)
                        qu = target_queue
                        new_sweep_ids = list(qu.get("sweep_ids") or []) + [sweep_id]
                        updates = {"sweep_ids": new_sweep_ids}
                        if qu.get("status") == "idle":
                            updates["status"] = "pending"
                        data.update_queue(selected_queue_id, **updates)
                        added_to = add_to_queue_sel
                        st.success(f"**Sweep created:** {name} ({len(experiments)} experiments). Added to **{added_to}**. See **Queues** on the main area.")

    if selected_workspace == "hp_ablation":
        st.markdown("---")
        with st.container(border=True):
            st.subheader("Create Randomized Sweep")
            _hp_models = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
            _hp_batch_sizes = list(st.session_state.get("config_batch_size_selected", [64]))
            _hp_lrs = [float(x) for x in st.session_state.get("config_lr_list", [0.001])]
            _hp_opts = list(st.session_state.get("config_optimizer_selected", ["adam"]))
            _hp_moms = list(st.session_state.get("config_momentum_selected", [0.1])) if "sgd" in _hp_opts else [0.1]
            hp_candidate_total = max(1, len(_hp_models) * len(_hp_batch_sizes) * len(_hp_lrs) * len(_hp_opts) * len(_hp_moms))
            hp_sample_size = st.number_input(
                "Sampled HP configs",
                min_value=1,
                max_value=hp_candidate_total,
                value=min(12, hp_candidate_total),
                step=1,
                key="config_hp_sample_size",
                help="Balanced subset sampled from model / lr / optimizer / batch-size combinations. The same pool is reused across every fixed dataset / seed / method / known-class combination.",
            )
            hp_sample_seed = st.number_input(
                "Sampling seed",
                min_value=0,
                value=42,
                step=1,
                key="config_hp_sample_seed",
                help="Controls which HP pool is sampled.",
            )
            st.caption(f"HP candidates: **{hp_candidate_total}** | sampled HP configs: **{int(hp_sample_size)}**")

            with st.form("config_form_randomized"):
                total_experiments = None
                total_epochs_sweep = None
                try:
                    sweep_inputs = _collect_sweep_inputs(
                        selected_workspace,
                        methods_state_key,
                        grid_size_list_str,
                        neg_integration_list_str,
                        contrastive_lambda_list_str,
                        contrastive_margin_list_str,
                        ssl_method,
                        ssl_epochs,
                        ssl_lr,
                        ssl_weight_decay,
                        ssl_temperature,
                        ssl_mask_ratio,
                        ssl_mask_block_size,
                        ssl_freeze_backbone,
                        config_save_results,
                        config_save_classifier,
                        save_sample_images,
                        config_result_dir,
                        device,
                        datadir,
                    )
                    _optional_cfg_kwargs = {
                        "neg_integration_list": sweep_inputs["neg_integration_list"],
                        "contrastive_lambda_list": sweep_inputs["contrastive_lambda_list"],
                        "contrastive_margin_list": sweep_inputs["contrastive_margin_list"],
                        "compute_bls_evt": sweep_inputs["compute_bls_evt"],
                        "ssl_method": sweep_inputs["ssl_method"],
                        "ssl_epochs": sweep_inputs["ssl_epochs"],
                        "ssl_lr": sweep_inputs["ssl_lr"],
                        "ssl_weight_decay": sweep_inputs["ssl_weight_decay"],
                        "ssl_temperature": sweep_inputs["ssl_temperature"],
                        "ssl_mask_ratio": sweep_inputs["ssl_mask_ratio"],
                        "ssl_mask_block_size": sweep_inputs["ssl_mask_block_size"],
                        "ssl_freeze_backbone": sweep_inputs["ssl_freeze_backbone"],
                    }
                    _supported_kwargs = set(inspect.signature(config_builder.build_randomized_configs).parameters.keys())
                    _filtered_optional_kwargs = {k: v for k, v in _optional_cfg_kwargs.items() if k in _supported_kwargs}
                    _configs_preview = config_builder.build_randomized_configs(
                        sweep_inputs["method_list"],
                        sweep_inputs["dataset_list"],
                        sweep_inputs["known_classes_list_str"],
                        sweep_inputs["init_seed_list"],
                        sweep_inputs["batchsize_list"],
                        sweep_inputs["cd_lr_list"],
                        sweep_inputs["epochs_classifier_list"],
                        sweep_inputs["model_list"],
                        sweep_inputs["optimizer_list"],
                        sweep_inputs["momentum_list"],
                        sweep_inputs["grid_size_list"],
                        sweep_inputs["device"],
                        sweep_inputs["datadir"],
                        sweep_inputs["save_results"],
                        sweep_inputs["save_classifier"],
                        sweep_inputs["result_dir"],
                        sweep_inputs["save_sample_images"],
                        hp_sample_size=int(hp_sample_size),
                        hp_sample_seed=int(hp_sample_seed),
                        **_filtered_optional_kwargs,
                    )
                    total_experiments = len(_configs_preview)
                    total_epochs_sweep = sum(int(c.get("epochs_classifier", 0) or 0) for c in _configs_preview)
                except Exception:
                    total_experiments = None
                    total_epochs_sweep = None
                cnt_col, ep_col = st.columns(2)
                with cnt_col:
                    st.caption("Total experiments: -" if total_experiments is None else f"Total experiments: **{total_experiments}**")
                with ep_col:
                    st.caption("Total epochs: -" if total_epochs_sweep is None else f"Total epochs: **{total_epochs_sweep}**")
                submitted_random = st.form_submit_button("Create Randomized Sweep")

            if submitted_random:
                sweep_inputs = _collect_sweep_inputs(
                    selected_workspace,
                    methods_state_key,
                    grid_size_list_str,
                    neg_integration_list_str,
                    contrastive_lambda_list_str,
                    contrastive_margin_list_str,
                    ssl_method,
                    ssl_epochs,
                    ssl_lr,
                    ssl_weight_decay,
                    ssl_temperature,
                    ssl_mask_ratio,
                    ssl_mask_block_size,
                    ssl_freeze_backbone,
                    config_save_results,
                    config_save_classifier,
                    save_sample_images,
                    config_result_dir,
                    device,
                    datadir,
                )
                if not sweep_inputs["selected_method_list"]:
                    st.error("Select at least one method (click the method pills above).")
                elif not sweep_inputs["dataset_list"]:
                    st.error("Select at least one dataset (click the dataset pills above).")
                elif not sweep_inputs["init_seed_list"]:
                    st.error("Select at least one seed pill.")
                elif not st.session_state.get("config_known_classes_list"):
                    st.error("Select at least one known-class preset (click the pills above).")
                elif not sweep_inputs["epochs_classifier_list"]:
                    st.error("Add at least one epochs value (number + Add).")
                elif not queue_options or not add_to_queue_sel:
                    st.error("Queues A/B/C/D are not ready yet. Please reload the app.")
                elif not sweep_inputs["model_list"]:
                    st.error("Select at least one model (click the model pills above).")
                elif not sweep_inputs["cd_lr_list"]:
                    st.error("Select at least one learning rate (click the learning rate pills above).")
                elif not sweep_inputs["optimizer_list"]:
                    st.error("Select at least one optimizer (sgd, adam, or adamw).")
                else:
                    try:
                        _optional_cfg_kwargs = {
                            "neg_integration_list": sweep_inputs["neg_integration_list"],
                            "contrastive_lambda_list": sweep_inputs["contrastive_lambda_list"],
                            "contrastive_margin_list": sweep_inputs["contrastive_margin_list"],
                            "compute_bls_evt": sweep_inputs["compute_bls_evt"],
                            "ssl_method": sweep_inputs["ssl_method"],
                            "ssl_epochs": sweep_inputs["ssl_epochs"],
                            "ssl_lr": sweep_inputs["ssl_lr"],
                            "ssl_weight_decay": sweep_inputs["ssl_weight_decay"],
                            "ssl_temperature": sweep_inputs["ssl_temperature"],
                            "ssl_mask_ratio": sweep_inputs["ssl_mask_ratio"],
                            "ssl_mask_block_size": sweep_inputs["ssl_mask_block_size"],
                            "ssl_freeze_backbone": sweep_inputs["ssl_freeze_backbone"],
                        }
                        _supported_kwargs = set(inspect.signature(config_builder.build_randomized_configs).parameters.keys())
                        _filtered_optional_kwargs = {k: v for k, v in _optional_cfg_kwargs.items() if k in _supported_kwargs}
                        experiments = config_builder.build_randomized_configs(
                            sweep_inputs["method_list"],
                            sweep_inputs["dataset_list"],
                            sweep_inputs["known_classes_list_str"],
                            sweep_inputs["init_seed_list"],
                            sweep_inputs["batchsize_list"],
                            sweep_inputs["cd_lr_list"],
                            sweep_inputs["epochs_classifier_list"],
                            sweep_inputs["model_list"],
                            sweep_inputs["optimizer_list"],
                            sweep_inputs["momentum_list"],
                            sweep_inputs["grid_size_list"],
                            sweep_inputs["device"],
                            sweep_inputs["datadir"],
                            sweep_inputs["save_results"],
                            sweep_inputs["save_classifier"],
                            sweep_inputs["result_dir"],
                            sweep_inputs["save_sample_images"],
                            hp_sample_size=int(hp_sample_size),
                            hp_sample_seed=int(hp_sample_seed),
                            **_filtered_optional_kwargs,
                        )
                    except Exception as e:
                        st.error(f"Could not build randomized sweep: {e}")
                    else:
                        if not experiments:
                            st.warning("No experiments generated.")
                        else:
                            selected_queue_id = queue_option_to_id.get(add_to_queue_sel)
                            if not selected_queue_id and queue_options:
                                selected_queue_id = queue_option_to_id.get(queue_options[0])
                            ok, msg = _save_sweep_to_queue(
                                selected_queue_id,
                                sweep_name,
                                _build_sweep_params(
                                    sweep_inputs,
                                    sweep_mode="randomized",
                                    hp_sample_size=int(hp_sample_size),
                                    hp_sample_seed=int(hp_sample_seed),
                                ),
                                experiments,
                                sweep_kind="Randomized Sweep",
                            )
                            if ok:
                                st.success(f"{msg}. Added to **{add_to_queue_sel}**. See **Queues** on the main area.")
                            else:
                                st.error(msg)

# ---- Monitor in main content (previously the Monitor tab) ----
st.markdown("---")
# Rerun ~every 60s so queue/experiment progress bars and running state stay current (runner updates DB on disk).
try:
    from streamlit_autorefresh import st_autorefresh

    st_autorefresh(interval=60 * 1000, key="dashboard_queues_autorefresh")
except Exception:
    pass
_qh, _qr = st.columns([5, 1])
with _qh:
    st.subheader("Queues")
with _qr:
    if st.button("Refresh", key="queues_manual_refresh", help="Reload queue progress and status from disk"):
        st.rerun()

queues = _ensure_fixed_queues()
queues = [q for q in queues if isinstance(q, dict)]
sweeps_by_id = {s["id"]: s for s in data.load_sweeps()}
expanded_id = st.session_state.get("monitor_expanded_queue_id")
slots = (queues + [None] * 4)[:4]

cols = st.columns(4)
for idx in range(4):
    q = slots[idx]
    label = QUEUE_LABELS[idx]
    with cols[idx]:
        if q is None:
            bg_color, fill_color = "#2a2a2a", "#3d3d3d"
            st.markdown(
                f'<div style="border-radius:8px;border:1px solid rgba(255,255,255,0.15);padding:12px 14px;background:{bg_color};margin-bottom:8px;"><div style="font-weight:600;">{label}</div><div style="font-size:0.8rem;color:rgba(255,255,255,0.85);">NO QUEUE</div></div>',
                unsafe_allow_html=True,
            )
        else:
            status = q.get("status", "pending")
            card_progress = read_progress(q["id"]) if status == "running" else None
            vm = _derive_queue_monitor_state(q, sweeps_by_id, progress=card_progress)
            total = vm["total"]
            done = vm["done_count"]
            pct = _queue_progress_pct(q)
            bg_color, fill_color, accent = _queue_status_color(status)
            current = q.get("current") or {}
            curr_line = f"{current.get('dataset', '?')} | {current.get('method', '?')} | seed {current.get('init_seed', '?')}" if current else "-"
            n_sweeps = len(q.get("sweep_ids") or [])
            is_exp = expanded_id == q["id"]
            focus_sweep = vm.get("focus_sweep")
            if focus_sweep:
                sweep_fill = "#4ade80" if focus_sweep.get("running_item") else ("#facc15" if focus_sweep.get("waiting", 0) > 0 else "#60a5fa")
                sweep_bar = _bar_html(
                    f"{focus_sweep.get('name', 'Sweep')} remaining",
                    focus_sweep.get("done", 0),
                    focus_sweep.get("total", 0),
                    fill=sweep_fill,
                    text=f"{focus_sweep.get('remaining', 0)} left",
                    height=7,
                )
            else:
                sweep_bar = _bar_html("Sweep remaining", 0, 0, fill="#94a3b8", text="-", height=7)
            queue_bar = _bar_html("Queue progress", done, total, fill=accent, text=f"{done}/{total}" if total else "-", height=7)
            epoch_bar = ""
            if vm.get("current_cfg") and vm.get("epoch_total", 0) > 0:
                epoch_bar = _bar_html(
                    "Epoch progress",
                    vm.get("epoch_now", 0),
                    vm.get("epoch_total", 0),
                    fill="#22d3ee",
                    text=f"{vm.get('epoch_now', 0)}/{vm.get('epoch_total', 0)}",
                    height=7,
                )
            st.markdown(
                f'<div style="border-radius:10px;border:1px solid rgba(255,255,255,0.2);padding:14px 16px;background:{bg_color};margin-bottom:10px;position:relative;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.2);">'
                f'<div style="position:absolute;left:0;top:0;bottom:0;width:{pct}%;background:{fill_color};opacity:0.55;"></div>'
                f'<div style="position:relative;z-index:1;">'
                f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">'
                f'<span style="font-weight:700;font-size:1rem;">{label}</span>'
                f'<span style="font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:{accent};background:rgba(0,0,0,0.3);padding:2px 8px;border-radius:6px;">{status}</span>'
                f'</div>'
                f'<div style="font-size:0.8rem;color:rgba(255,255,255,0.9);">Sweeps: {n_sweeps} | {done}/{total or "-"} exp</div>'
                f'<div style="font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;">Current: {curr_line}</div>'
                f'{queue_bar}'
                f'{sweep_bar}'
                f'{epoch_bar}'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            btn_label = "Collapse" if is_exp else "Expand"
            if st.button(btn_label, key=f"monitor_toggle_{q['id']}", use_container_width=True):
                if is_exp:
                    st.session_state["monitor_expanded_queue_id"] = None
                else:
                    st.session_state["monitor_expanded_queue_id"] = q["id"]
                st.rerun()
            # Play / Pause on the card so you can start without expanding
            has_sweeps = len(q.get("sweep_ids") or []) > 0
            if status == "running":
                if st.button("Pause", key=f"monitor_pause_card_{q['id']}", use_container_width=True, type="primary"):
                    data.update_queue(q["id"], cancel_requested=True)
                    st.rerun()
            elif has_sweeps:
                if st.button("Play", key=f"monitor_play_card_{q['id']}", use_container_width=True, type="primary"):
                    data.update_queue(q["id"], status="running", started_at=datetime.now().isoformat(), current_index=0, current=None, completed=[], failed=[], cancel_requested=False)
                    start_queue_runner(q["id"])
                    st.rerun()
            else:
                st.caption("Add sweeps in Configuration first (sidebar).")

# Full-width expanded panel: distinct details box (Waiting | Running | Completed | Failed) when a queue is expanded
expanded_queue = next((x for x in queues if isinstance(x, dict) and x.get("id") == expanded_id), None) if expanded_id else None
if expanded_queue is not None:
    q = expanded_queue
    experiments = q.get("experiments") or []
    progress = read_progress(q["id"])
    vm = _derive_queue_monitor_state(q, sweeps_by_id, progress=progress)
    current_cfg = vm.get("current_cfg") or {}
    failed_list = q.get("failed") or []
    queue_name = q.get("name") or q["id"]
    running_count = 1 if current_cfg else 0
    _, _, exp_accent = _queue_status_color(q.get("status", "pending"))
    visible_sweeps = [s for s in vm.get("sweeps", []) if s.get("running_item") or s.get("waiting", 0) > 0]
    focus_sweep = vm.get("focus_sweep")

    details = st.container(border=True)
    with details:
        st.markdown(
            f"**Queue {queue_name}**  \n"
            f"{vm.get('waiting_count', 0)} waiting | {running_count} running | {vm.get('done_count', 0)} done | {len(failed_list)} failed"
        )

        tab_running, tab_completed = st.tabs(["Running experiments", "Completed runs"])

        with tab_running:
            run_col, reset_col = st.columns([1, 1])
            with run_col:
                if q.get("status") == "running":
                    if st.button("Pause", key=f"monitor_stop_{q['id']}", type="primary"):
                        data.update_queue(q["id"], cancel_requested=True)
                        st.rerun()
                elif len(q.get("sweep_ids") or []) > 0:
                    if st.button("Play", key=f"monitor_start_{q['id']}", type="primary"):
                        data.update_queue(q["id"], status="running", started_at=datetime.now().isoformat(), current_index=0, current=None, completed=[], failed=[], cancel_requested=False)
                        start_queue_runner(q["id"])
                        st.rerun()
                else:
                    st.caption("Add sweeps in the sidebar to enable Play.")
            with reset_col:
                if st.button("Reset queue", key=f"monitor_reset_queue_{q['id']}", help="Stop runner, remove all sweeps from this queue, clear results and progress; queue becomes idle."):
                    reset_queue_to_idle(q["id"])
                    st.rerun()

            if q.get("status") == "pending" and len(experiments) == 0:
                st.caption("No experiments. Configure a sweep in the sidebar, then press Play to run.")

            st.markdown(
                _bar_html(
                    "Queue progress",
                    vm.get("done_count", 0),
                    vm.get("total", 0),
                    fill=exp_accent,
                    text=f"{vm.get('done_count', 0)}/{vm.get('total', 0)}" if vm.get("total", 0) else "-",
                    height=10,
                ),
                unsafe_allow_html=True,
            )
            if focus_sweep:
                st.markdown(
                    _bar_html(
                        f"{focus_sweep.get('name', 'Sweep')} experiments left",
                        focus_sweep.get("done", 0),
                        focus_sweep.get("total", 0),
                        fill="#4ade80" if focus_sweep.get("running_item") else "#facc15",
                        text=f"{focus_sweep.get('remaining', 0)} left",
                        height=10,
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("**Running now**")
            if current_cfg and vm.get("epoch_total", 0) > 0:
                st.caption(_compact_exp_line(current_cfg))
                st.markdown(
                    _bar_html(
                        "Epoch progress",
                        vm.get("epoch_now", 0),
                        vm.get("epoch_total", 0),
                        fill="#22d3ee",
                        text=f"{vm.get('epoch_now', 0)}/{vm.get('epoch_total', 0)}",
                        height=10,
                    ),
                    unsafe_allow_html=True,
                )
                if progress is not None and progress.get("loss") is not None:
                    st.caption(f"Loss: {progress.get('loss', 0):.4f}")
            else:
                st.caption("No active experiment running.")

            st.markdown("**Sweeps in this queue**")
            if not visible_sweeps:
                st.caption("No sweeps waiting or running. Add sweeps from the sidebar, or nothing is left to run.")
            for sweep_vm in visible_sweeps:
                sid = sweep_vm["sweep_id"]
                sname = sweep_vm["name"]
                running_here = sweep_vm.get("running_item") is not None
                badge = "RUNNING" if running_here else "WAITING"
                badge_color = "#4ade80" if running_here else "#facc15"
                title = f"{sname} | {badge} | {sweep_vm.get('remaining', 0)} left / {sweep_vm.get('total', 0)}"
                with st.expander(title, expanded=running_here):
                    st.markdown(
                        _bar_html(
                            "Experiments left in sweep",
                            sweep_vm.get("done", 0),
                            sweep_vm.get("total", 0),
                            fill=badge_color,
                            text=f"{sweep_vm.get('remaining', 0)} left",
                            height=9,
                        ),
                        unsafe_allow_html=True,
                    )
                    can_remove = (not running_here) and (sweep_vm.get("done", 0) == 0)
                    if can_remove and st.button("Remove sweep", key=f"monitor_remove_sweep_{q['id']}_{sid}"):
                        new_sweep_ids = [s for s in q.get("sweep_ids") or [] if s != sid]
                        updates = {"sweep_ids": new_sweep_ids}
                        if not new_sweep_ids and q.get("status") != "running":
                            updates["status"] = "idle"
                        data.update_queue(q["id"], **updates)
                        st.rerun()
                    running_item = sweep_vm.get("running_item")
                    if running_item:
                        st.caption(f"RUN: {_compact_exp_line(running_item['config'])}")
                    waiting_items = [it for it in sweep_vm.get("items", []) if it.get("state") == "waiting"]
                    for item in waiting_items[:40]:
                        st.caption(f"WAIT: {_compact_exp_line(item['config'])}")
                    if len(waiting_items) > 40:
                        st.caption(f"... +{len(waiting_items) - 40} more")

        with tab_completed:
            if st.button("Clear history", key=f"monitor_clear_history_{q['id']}"):
                data.update_queue(q["id"], completed=[], failed=[])
                st.rerun()
            st.caption(
                "Every experiment from every sweep on this queue (success or failed), in order, until you **Clear history** or **Reset queue**."
            )
            timeline = list(reversed(data.get_queue_experiment_timeline(q["id"])))
            if not timeline:
                st.info("No completed runs recorded yet for this queue.")
            else:
                for row in timeline:
                    ok = row.get("status") == "completed"
                    label = "Completed" if ok else "Failed"
                    icon = "✓" if ok else "✗"
                    sweep_name = sweeps_by_id.get(row.get("sweep_id"), {}).get("name", row.get("sweep_id", "?"))
                    line = _compact_exp_line(row.get("config") or {})
                    ts = (row.get("finished_at") or "")[:19]
                    st.markdown(
                        f"{icon} **{label}** · `{sweep_name}` · {line}  \n"
                        f"<span style='opacity:0.75;font-size:0.85rem'>{ts}</span>",
                        unsafe_allow_html=True,
                    )
                    if not ok and (row.get("log_snippet") or "").strip():
                        with st.expander("Log snippet", expanded=False):
                            st.code((row.get("log_snippet") or "")[-1200:])

# GPU pie chart below the 4 boxes (nvidia-ml-py: total + per-queue consumption + utilization)
st.markdown("---")
gpu_col1, gpu_col2 = st.columns([3, 1])
with gpu_col1:
    st.subheader("GPU memory & utilization")
with gpu_col2:
    if st.button("Refresh GPU", key="gpu_refresh_btn"):
        st.rerun()
running_queues = [q for q in queues if isinstance(q, dict) and q.get("status") == "running"]
usage = gpu_monitor.get_queue_gpu_usage(running_queues) if running_queues else gpu_monitor.get_queue_gpu_usage([])
if usage is None or not usage.get("available"):
    st.info("GPU monitoring unavailable (install `nvidia-ml-py` and ensure NVIDIA drivers are available).")
else:
    try:
        import plotly.graph_objects as go
        devices = usage.get("devices") or []
        # --- Utilization bar chart (GPU compute % and memory %) ---
        has_util = any(d.get("gpu_util_pct") is not None or d.get("mem_util_pct") is not None for d in devices)
        if has_util and devices:
            gpu_labels = [f"GPU {i}" for i in range(len(devices))]
            gpu_utils = [d.get("gpu_util_pct") if d.get("gpu_util_pct") is not None else 0 for d in devices]
            mem_utils = [d.get("mem_util_pct") if d.get("mem_util_pct") is not None else 0 for d in devices]
            fig_util = go.Figure()
            fig_util.add_trace(go.Bar(name="GPU compute %", x=gpu_labels, y=gpu_utils, marker_color="#4a9eff"))
            fig_util.add_trace(go.Bar(name="Memory bandwidth %", x=gpu_labels, y=mem_utils, marker_color="#ff9e4a"))
            fig_util.update_layout(
                title="GPU utilization (%)",
                barmode="group",
                yaxis=dict(title="%", range=[0, 105]),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0e0", size=12),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=50, b=40),
                height=220,
            )
            st.plotly_chart(fig_util, use_container_width=True)
        elif usage.get("gpu_util_pct") is not None or usage.get("mem_util_pct") is not None:
            # Single summary bar when no per-device breakdown
            fig_util = go.Figure()
            if usage.get("gpu_util_pct") is not None:
                fig_util.add_trace(go.Bar(name="GPU compute %", x=["GPU"], y=[usage["gpu_util_pct"]], marker_color="#4a9eff"))
            if usage.get("mem_util_pct") is not None:
                fig_util.add_trace(go.Bar(name="Memory %", x=["GPU"], y=[round(usage["mem_util_pct"], 1)], marker_color="#ff9e4a"))
            fig_util.update_layout(
                title="GPU utilization (%)",
                barmode="group",
                yaxis=dict(title="%", range=[0, 105]),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0e0", size=12),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=50, b=40),
                height=220,
            )
            st.plotly_chart(fig_util, use_container_width=True)
        else:
            # When driver doesn't report utilization (common on Windows), show VRAM usage % from memory stats
            total_mb = usage.get("total_mb") or 0
            used_mb = usage.get("used_mb", 0)
            vram_pct = (100.0 * used_mb / total_mb) if total_mb > 0 else None
            if vram_pct is not None:
                fig_util = go.Figure()
                fig_util.add_trace(go.Bar(name="Memory usage (VRAM) %", x=["GPU"], y=[round(vram_pct, 1)], marker_color="#ff9e4a"))
                fig_util.update_layout(
                    title="GPU memory usage (%) - compute utilization not reported by driver",
                    yaxis=dict(title="%", range=[0, 105]),
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e0e0e0", size=12),
                    margin=dict(t=50, b=40),
                    height=180,
                )
                st.plotly_chart(fig_util, use_container_width=True)
                st.caption("Driver does not report GPU compute utilization on this system (normal on Windows). VRAM usage above.")
            else:
                st.caption("No GPU memory stats available.")
        # Fixed colors: Free=grey, Queue A/B/C/D=distinct, Other=distinct. Order and colors so legend is consistent.
        GPU_COLORS = {
            "Free": "#4a4a52",
            "Queue A": "#2d5a2d",
            "Queue B": "#5c4d00",
            "Queue C": "#2d3d5a",
            "Queue D": "#5a2d2d",
            "Other": "#7a5a6b",
        }
        labels = []
        values = []
        colors_list = []
        # 1. Free (grey)
        labels.append(f"Free ({usage['free_mb']} MB)")
        values.append(usage["free_mb"])
        colors_list.append(GPU_COLORS["Free"])
        # 2. Queue A, B, C, D in order (only if they have usage)
        slot_queues = queues[:4]
        for i, label in enumerate(QUEUE_LABELS):
            qid = slot_queues[i].get("id") if i < len(slot_queues) and slot_queues[i] else None
            mb = 0
            if qid:
                for x in usage.get("by_queue", []):
                    if x.get("queue_id") == qid:
                        mb = x.get("mb", 0)
                        break
            labels.append(f"{label} ({mb} MB)")
            values.append(mb)
            colors_list.append(GPU_COLORS[label])
        # 3. Other / Unattributed
        other_mb = usage.get("other_mb", 0) or 0
        other_label = "Other"
        if usage.get("process_attribution_available") is False:
            other_label = "Unattributed"
        labels.append(f"{other_label} ({other_mb} MB)")
        values.append(other_mb)
        colors_list.append(GPU_COLORS["Other"])
        if sum(values) > 0:
            fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4, marker_colors=colors_list, showlegend=True, legendgrouptitle_text="")])
            fig.update_layout(
                title="GPU memory (total + per queue)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0e0", size=12),
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No GPU usage from queues yet.")
        if usage.get("attribution_note"):
            st.warning(usage.get("attribution_note"))
        st.caption("Auto-refresh every 30 s. Use **Refresh GPU** to update now.")
    except Exception as e:
        st.caption(f"Pie chart unavailable: {e}")


# ---- Visualize sidebar options: models, dataset, negative augmentations ----
def _dashboard_model_for_viz(model_display_name, channels, size, out_dim=10):
    """Build a model instance for visualization (torchinfo/torchview). model_display_name = sidebar name."""
    MODEL_TO_MAIN = {
        "LeNet5": "lenet", "AlexNetStyleCNN": "alex", "LargeCNN": "largecnn",
        "VGG16BN": "vgg16", "ResNet18Custom": "resnet18",
    }
    key = MODEL_TO_MAIN.get(model_display_name, model_display_name)
    try:
        from main import build_model
        class _Args:
            pass
        args = _Args()
        args.model = key
        return build_model(args, channels, size, out_dim)
    except Exception as e:
        st.warning(f"Could not build model: {e}")
        return None


def _channels_size_for_dataset(dataset):
    if dataset in ("svhn", "cifar10", "cifar100"):
        return 3, 32
    if dataset in ("mnist", "fashion-mnist"):
        return 3, 28
    if dataset == "tiny-imagenet":
        return 3, 32
    return 3, 32


st.markdown("---")
st.subheader("Data Visualization")
st.caption("Explore all datasets, models, and presets. Options here are independent of sidebar configuration.")

viz_tabs = st.tabs(["Model summary (torchinfo)", "Dataset stats & preset (known/unknown)", "Augmentation preview"])

with viz_tabs[0]:
    st.caption("Architecture summary and parameter count for any **model** and **dataset**.")
    dataset_for_model = st.selectbox(
        "Dataset (for input size)",
        options=ALL_VIZ_DATASETS,
        key="viz_model_dataset",
    )
    model_to_show = st.selectbox("Model to summarize", options=ALL_VIZ_MODELS, key="viz_model_select")
    channels, size = _channels_size_for_dataset(dataset_for_model)
    try:
        model = _dashboard_model_for_viz(model_to_show, channels, size, out_dim=10)
        if model is not None:
            try:
                import torchinfo
                summary_str = str(torchinfo.summary(
                    model,
                    input_size=(1, channels, size, size),
                    verbose=0,
                    col_names=("input_size", "output_size", "num_params", "kernel_size", "mult_adds"),
                ))
                st.text(summary_str)
            except ImportError:
                total_params = sum(p.numel() for p in model.parameters())
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                st.markdown(f"**Parameters:** total {total_params:,}, trainable {trainable:,}. Install `torchinfo` for full summary.")
            try:
                import shutil
                import tempfile
                graph_dir = Path(tempfile.gettempdir())
                graph_path = graph_dir / "osr_dashboard_model_graph.png"
                graph_rendered = False
                graph_error = None

                # Preferred path: torchview graph export.
                try:
                    import torchview
                    torchview.draw_graph(
                        model, input_size=(1, channels, size, size),
                        expand_nested=True, depth=3,
                        save_graph=True, filename="osr_dashboard_model_graph", directory=str(graph_dir),
                    )
                    if graph_path.exists():
                        with st.expander("Architecture graph", expanded=False):
                            st.image(str(graph_path), width=900)
                        graph_rendered = True
                except Exception as e:
                    graph_error = e

                # Fallback path: torchviz + graphviz.
                if not graph_rendered:
                    try:
                        from torchviz import make_dot
                        dummy = torch.zeros((1, channels, size, size), dtype=torch.float32)
                        out = model(dummy)
                        dot = make_dot(out, params=dict(model.named_parameters()))
                        dot.format = "png"
                        dot.render(filename="osr_dashboard_model_graph", directory=str(graph_dir), cleanup=True)
                        if graph_path.exists():
                            with st.expander("Architecture graph", expanded=False):
                                st.image(str(graph_path), width=900)
                            graph_rendered = True
                    except Exception as e:
                        graph_error = graph_error or e

                if not graph_rendered:
                    dot_path = shutil.which("dot")
                    st.caption(
                        "Graph view unavailable in this Streamlit runtime. "
                        "Install `torchview` or `torchviz`, and ensure Graphviz `dot` is on PATH."
                    )
                    st.caption(f"Python: `{sys.executable}`")
                    st.caption(f"Graphviz dot: `{dot_path or 'not found on PATH'}`")
                    if graph_error is not None:
                        st.caption(f"Graph error: `{type(graph_error).__name__}: {graph_error}`")
            except Exception as e:
                st.caption(f"Graph view failed: {e}")
    except Exception as e:
        st.error(str(e))

with viz_tabs[1]:
    st.caption("Dataset preset editor + known/unknown sample visualization.")
    ds_viz = st.selectbox("Dataset", options=ALL_VIZ_DATASETS, key="viz_ds_select")
    num_classes_total = 200 if ds_viz == "tiny-imagenet" else (100 if ds_viz == "cifar100" else 10)
    preset_options = list(grouped_known_tokens_for_dataset(ds_viz)) if grouped_known_tokens_for_dataset is not None else []
    preset_options = preset_options or [f"{min(5, num_classes_total)}_known/variant1"]
    preset_options = sorted(preset_options, key=lambda t: (int(str(t).split("_", 1)[0]), str(t)))
    st.write("**Preset**")
    preset_cols = st.columns(9)
    preset_key = f"viz_selected_preset_{ds_viz}"
    if preset_key not in st.session_state:
        st.session_state[preset_key] = preset_options[0]
    for idx, token in enumerate(preset_options):
        selected = st.session_state[preset_key] == token
        with preset_cols[idx % 9]:
            if st.button(_known_preset_label(token), key=f"viz_preset_pill_{ds_viz}_{token}", type="primary" if selected else "secondary"):
                st.session_state[preset_key] = token
                st.rerun()
    known_str = st.session_state.get(preset_key, preset_options[0])

    cfg_data = _load_known_class_config()
    count_folder, variant = str(known_str).split("/", 1) if "/" in str(known_str) else (f"{min(5, num_classes_total)}_known", "variant1")
    expected_k = int(str(count_folder).split("_", 1)[0])
    current = list(cfg_data.get(ds_viz, {}).get(count_folder, {}).get(variant, []))
    if not current and resolve_grouped_known_token and "/" in str(known_str):
        resolved = resolve_grouped_known_token(ds_viz, known_str)
        current = list(resolved) if resolved else list(range(min(5, num_classes_total)))
    current = sorted(int(x) for x in current)

    cls_key = f"viz_selected_classes_{ds_viz}_{known_str}"
    active_key = f"{ds_viz}:{known_str}"
    if st.session_state.get("viz_preset_editor_active") != active_key:
        st.session_state["viz_preset_editor_active"] = active_key
        st.session_state[cls_key] = list(current)
    if cls_key not in st.session_state:
        st.session_state[cls_key] = list(current)

    class_names = DATASET_CLASS_NAMES.get(ds_viz, {})
    st.write(f"**Classes for {_known_preset_label(known_str)}**")
    st.caption(f"Select exactly {expected_k}. When full, deselect one to pick another.")
    class_cols = st.columns(5 if num_classes_total <= 20 else 8)
    selected_classes = sorted(int(x) for x in st.session_state.get(cls_key, []))
    for idx, c in enumerate(range(num_classes_total)):
        is_selected = c in selected_classes
        disabled = (not is_selected) and (len(selected_classes) >= expected_k)
        label = f"{c}:{class_names.get(c, str(c))}"
        with class_cols[idx % len(class_cols)]:
            if st.button(label, key=f"viz_classpill_{ds_viz}_{known_str}_{c}", type="primary" if is_selected else "secondary", disabled=disabled):
                curr = list(st.session_state.get(cls_key, []))
                if c in curr:
                    curr.remove(c)
                elif len(curr) < expected_k:
                    curr.append(c)
                st.session_state[cls_key] = sorted(set(int(x) for x in curr))
                st.rerun()
    known_classes = sorted(int(x) for x in st.session_state.get(cls_key, []))
    if len(known_classes) != expected_k:
        st.warning(f"{_known_preset_label(known_str)} requires {expected_k} classes; selected {len(known_classes)}.")

    save_col, del_col = st.columns(2)
    with save_col:
        if st.button("Save preset mapping", key=f"viz_save_preset_{ds_viz}_{known_str}", type="primary", disabled=(len(known_classes) != expected_k)):
            cfg_data.setdefault(ds_viz, {}).setdefault(count_folder, {})[variant] = known_classes
            _save_known_class_config(cfg_data)
            _refresh_grouped_known_layouts_runtime()
            st.success(f"Saved {ds_viz} {known_str}.")
            st.rerun()
    with del_col:
        can_delete = variant in cfg_data.get(ds_viz, {}).get(count_folder, {})
        if st.button("Delete preset mapping", key=f"viz_delete_preset_{ds_viz}_{known_str}", disabled=not can_delete):
            try:
                del cfg_data[ds_viz][count_folder][variant]
                if not cfg_data[ds_viz][count_folder]:
                    del cfg_data[ds_viz][count_folder]
                if not cfg_data[ds_viz]:
                    del cfg_data[ds_viz]
            except Exception:
                pass
            _save_known_class_config(cfg_data)
            _refresh_grouped_known_layouts_runtime()
            st.success(f"Deleted {ds_viz} {known_str}.")
            st.rerun()

    with st.expander("Similarity (run + table)", expanded=False):
        sim_rows, sim_err = _load_similarity_scores_for_preset(ds_viz, known_classes)
        if sim_rows:
            st.dataframe(sim_rows, use_container_width=True, hide_index=True)
        else:
            st.info(sim_err or "No similarity scores available.")

        st.caption("Run test_similarity.py for this dataset and refresh scores.")
        model_default = "SimpleCNN2 SimpleCNN3 SimpleCNN4 SimpleCNN5 lenet alex largecnn vgg16 resnet18"
        models_str = st.text_input("Models", value=model_default, key=f"viz_sim_models_{ds_viz}")
        seeds_str = st.text_input("Seeds", value="1 2 3", key=f"viz_sim_seeds_{ds_viz}")
        device_sim = st.text_input("Device", value="cuda:0", key=f"viz_sim_device_{ds_viz}")
        epochs_override = st.text_input("Epochs override (optional)", value="", key=f"viz_sim_epochs_{ds_viz}")
        if st.button("Run similarity", key=f"viz_run_similarity_{ds_viz}", type="primary"):
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "test_similarity.py"),
                "--datasets", ds_viz,
                "--models", models_str,
                "--seeds", seeds_str,
                "--datadir", str(PROJECT_ROOT / "data"),
                "--result_dir", str(PROJECT_ROOT / "results" / "class_similarity"),
                "--device", device_sim,
            ]
            if str(epochs_override).strip():
                cmd.extend(["--epochs", str(int(epochs_override))])
            progress = st.progress(0, text="Starting similarity study...")
            out_box = st.empty()
            start = time.time()
            est_total = max(60, 30 * max(1, len(models_str.split())) * max(1, len(seeds_str.split())))
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            lines = []
            while proc.poll() is None:
                elapsed = time.time() - start
                progress.progress(int(min(0.97, elapsed / float(est_total)) * 100), text=f"Running... {int(elapsed)}s elapsed")
                line = proc.stdout.readline() if proc.stdout else ""
                if line:
                    lines.append(line.rstrip())
                    lines = lines[-20:]
                    out_box.code("\n".join(lines))
                time.sleep(0.1)
            if proc.stdout:
                rem = proc.stdout.read()
                if rem:
                    lines.extend(rem.splitlines())
                    out_box.code("\n".join(lines[-30:]))
            if int(proc.returncode or 0) == 0:
                progress.progress(100, text="Similarity study complete")
                st.success("Similarity study finished.")
                st.rerun()
            else:
                progress.progress(100, text="Similarity study failed")
                st.error(f"Similarity study failed with exit code {proc.returncode}.")

    unknown_classes = [c for c in range(num_classes_total) if c not in known_classes]
    # Class names if available
    try:
        from experiments.known_layouts import describe_known_classes as _desc_known
        known_labels_desc = _desc_known(ds_viz, known_classes)
        unknown_labels_desc = _desc_known(ds_viz, unknown_classes) if unknown_classes else "(none)"
    except Exception:
        known_labels_desc = ", ".join(str(c) for c in known_classes)
        unknown_labels_desc = ", ".join(str(c) for c in unknown_classes)
    st.markdown("**Labels in this preset**")
    col_kn, col_un = st.columns(2)
    with col_kn:
        st.markdown(f"**Known** ({len(known_classes)}): {known_labels_desc}")
    with col_un:
        st.markdown(f"**Unknown** ({len(unknown_classes)}): {unknown_labels_desc}")
    datadir = str(PROJECT_ROOT / "data")
    norm_info = {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
        "mnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "fashion-mnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "svhn": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    }
    mean, std = norm_info.get(ds_viz, ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    mean_np = np.array(mean).reshape(1, 3, 1, 1)
    std_np = np.array(std).reshape(1, 3, 1, 1)
    n_sample = st.number_input("Sample images per group", min_value=1, max_value=20, value=8, key="viz_n_sample")
    try:
        from dataloader import get_osr_centralized_loaders
        train_loader, test_loader, _ = get_osr_centralized_loaders(
            ds_viz, datadir, known_classes=known_classes,
            train_bs=64, test_bs=256, drop_last=False, positive_aug=None, args=None,
        )
        train_ds = train_loader.dataset
        test_ds = test_loader.dataset
        known_set = set(known_classes)
        # Collect indices by known/unknown from test set (has all classes)
        if hasattr(test_ds, "target") or hasattr(test_ds, "targets"):
            targets = np.asarray(getattr(test_ds, "target", getattr(test_ds, "targets", [])))
            idx_known = np.where(np.isin(targets, list(known_set)))[0]
            idx_unknown = np.where(~np.isin(targets, list(known_set)))[0]
            np.random.seed(42)
            chosen_known = np.random.choice(idx_known, size=min(n_sample, len(idx_known)), replace=False) if len(idx_known) else []
            chosen_unknown = np.random.choice(idx_unknown, size=min(n_sample, len(idx_unknown)), replace=False) if len(idx_unknown) else []
            def _tensor_to_display(dataset, idx_list):
                out = []
                for i in idx_list:
                    img_t, lbl = dataset[i]
                    if isinstance(img_t, torch.Tensor):
                        x = img_t.unsqueeze(0).numpy() * std_np + mean_np
                        x = np.clip(x, 0, 1).squeeze(0).transpose(1, 2, 0)
                    else:
                        x = np.asarray(img_t)
                        if x.ndim == 2:
                            x = np.stack([x] * 3, axis=-1)
                    out.append((x, int(lbl)))
                return out
            imgs_known = _tensor_to_display(test_ds, chosen_known)
            imgs_unknown = _tensor_to_display(test_ds, chosen_unknown)
            st.markdown("**Sample images — known classes**")
            cols_per_row = 4
            for start in range(0, len(imgs_known), cols_per_row):
                row = st.columns(cols_per_row)
                for j, col in enumerate(row):
                    if start + j < len(imgs_known):
                        arr, lbl = imgs_known[start + j]
                        col.image(arr, caption=f"Class {lbl}", use_container_width=True)
            st.markdown("**Sample images — unknown classes**")
            for start in range(0, len(imgs_unknown), cols_per_row):
                row = st.columns(cols_per_row)
                for j, col in enumerate(row):
                    if start + j < len(imgs_unknown):
                        arr, lbl = imgs_unknown[start + j]
                        col.image(arr, caption=f"Class {lbl}", use_container_width=True)
            if len(idx_unknown) == 0:
                st.caption("No unknown classes in this preset (e.g. 9_known).")
        else:
            st.info("Test dataset has no target attribute.")
    except Exception as e:
        st.error(f"Could not load dataset: {e}")
        import traceback
        st.code(traceback.format_exc())

def _aug_norm_info():
    return {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
        "mnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "fashion-mnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "svhn": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "tiny-imagenet": ((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
    }


def _aug_to_display(tensor_batch, dataset_key):
    mean, std = _aug_norm_info().get(dataset_key, ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    mean_t = torch.tensor(mean, dtype=tensor_batch.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor_batch.dtype).view(1, 3, 1, 1)
    x = tensor_batch.unsqueeze(0) if tensor_batch.dim() == 3 else tensor_batch
    x = x * std_t.to(x.device) + mean_t.to(x.device)
    x = torch.clamp(x, 0, 1)
    return x.squeeze(0).permute(1, 2, 0).numpy()


with viz_tabs[2]:
    st.caption("**Augmentation** preview: positive (RandAugment), negative, or both on the same batch.")
    n_aug_show = st.number_input("Number of images", min_value=1, max_value=10, value=4, key="viz_n_aug")
    ds_aug = st.selectbox("Dataset", options=ALL_VIZ_DATASETS, key="viz_aug_ds")
    aug_subtabs = st.tabs(["Negative", "Positive (RandAugment)", "Both"])
    datadir = str(PROJECT_ROOT / "data")
    image_size = 28 if ds_aug in ("mnist", "fashion-mnist") else 32
    try:
        from dataloader import get_osr_centralized_loaders
    except Exception:
        get_osr_centralized_loaders = None
    if get_osr_centralized_loaders is None:
        st.error("Could not import dataloader.")
    else:
        known_classes = list(range(5))
        train_loader_no_aug, _, _ = get_osr_centralized_loaders(
            ds_aug, datadir, known_classes=known_classes,
            train_bs=n_aug_show, test_bs=256, drop_last=False, positive_aug=None, args=None,
        )
        batch = next(iter(train_loader_no_aug))
        X_no_aug, y_batch = batch[0], batch[1]
        X_no_aug = X_no_aug[:n_aug_show]
        if X_no_aug.dim() == 3:
            X_no_aug = X_no_aug.unsqueeze(0).expand(n_aug_show, -1, -1, -1)[:n_aug_show]

        with aug_subtabs[0]:
            st.caption("Negative augmentation only: before/after on a batch (no positive aug).")
            NEG_AUG_OPTIONS = [
                ("cutpaste", "CutPaste (cut)"),
                ("rot", "Rotate (rot)"),
                ("blur", "Blur"),
                ("shuffle", "Shuffle (grid)"),
                ("smoothshuffle", "Smooth shuffle"),
                ("paint", "Paint"),
            ]
            neg_aug_sel = st.selectbox(
                "Negative augmentation",
                options=[x[0] for x in NEG_AUG_OPTIONS],
                format_func=lambda x: next(n for k, n in NEG_AUG_OPTIONS if k == x),
                key="viz_neg_aug",
            )
            try:
                try:
                    from augmentations.negative_augmentations import cut, rot, blur, paint
                    from augmentations.negative_augmentations import generate_shuffled_tensors, smooth_patch_edges
                    from augmentations.negative_augmentations import generate_permutations
                except ImportError:
                    from negative_augmentations import cut, rot, blur, paint
                    from negative_augmentations import generate_shuffled_tensors, smooth_patch_edges
                    from negative_augmentations import generate_permutations
                grid_size = 2
                perm_path = PROJECT_ROOT / "permutations.pt"
                if neg_aug_sel in ("shuffle", "smoothshuffle") and not perm_path.exists():
                    generate_permutations(grid_size=grid_size, num_permutations=100, save_path=str(perm_path))
                augmented = []
                for i in range(X_no_aug.size(0)):
                    x = X_no_aug[i : i + 1]
                    if neg_aug_sel == "cutpaste":
                        out = cut(x)
                    elif neg_aug_sel == "rot":
                        out = rot(x)
                    elif neg_aug_sel == "blur":
                        out = blur(x)
                    elif neg_aug_sel == "shuffle":
                        out, _ = generate_shuffled_tensors(x, grid_size=grid_size, path=str(perm_path))
                    elif neg_aug_sel == "smoothshuffle":
                        out, _ = generate_shuffled_tensors(x, grid_size=grid_size, path=str(perm_path))
                        out = smooth_patch_edges(out, grid_size=grid_size, blur_kernel_size=5)
                    elif neg_aug_sel == "paint":
                        out = paint(x)
                    else:
                        out = x
                    augmented.append(out.squeeze(0))
                X_neg = torch.stack(augmented)
                st.markdown("**Before → After (negative only)**")
                for i in range(X_no_aug.size(0)):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(_aug_to_display(X_no_aug[i], ds_aug), caption=f"Original {i+1}", use_container_width=True)
                    with c2:
                        st.image(_aug_to_display(X_neg[i], ds_aug), caption=f"{neg_aug_sel} {i+1}", use_container_width=True)
            except Exception as e:
                st.error(f"Negative augmentation failed: {e}")

        with aug_subtabs[1]:
            st.caption("Positive augmentation (RandAugment): same transform used in the dataloader when positive_aug=rand-augment. Applied on raw images for visualization.")
            try:
                from PIL import Image
                try:
                    from augmentations.positive_augmentations import get_transform
                except ImportError:
                    from positive_augmentations import get_transform
                from dataloader import (
                    CIFAR10_truncated, CIFAR100_truncated, MNIST_truncated, FashionMNIST_truncated,
                    SVHN_custom, load_cifar10_data, load_cifar100_data, load_mnist_data,
                    load_fashion_mnist_data, load_svhn_data,
                )
                from torch.utils.data import DataLoader
                import numpy as _np
                class _Args:
                    dataset = None
                _args = _Args()
                _args.dataset = ds_aug
                transform_train, transform_test = get_transform("rand-augment", image_size=image_size, args=_args, dataset=ds_aug)
                if transform_train is None or transform_test is None:
                    st.warning("RandAugment transform not available.")
                else:
                    if ds_aug == "cifar10":
                        X_train, y_train, _, _, _, _ = load_cifar10_data(datadir)
                    elif ds_aug == "cifar100":
                        X_train, y_train, _, _ = load_cifar100_data(datadir)
                    elif ds_aug == "mnist":
                        X_train, y_train, _, _ = load_mnist_data(datadir)
                    elif ds_aug == "fashion-mnist":
                        X_train, y_train, _, _, _, _ = load_fashion_mnist_data(datadir)
                    elif ds_aug == "svhn":
                        X_train, y_train, _, _ = load_svhn_data(datadir)
                    else:
                        X_train, y_train = _np.array([]), _np.array([])
                    y_train = _np.asarray(y_train)
                    known_set = set(known_classes)
                    train_idxs = _np.where(_np.isin(y_train, list(known_set)))[0][:n_aug_show]
                    if len(train_idxs) == 0:
                        st.warning("No training indices for known classes.")
                    else:
                        if ds_aug == "cifar10":
                            raw_ds = CIFAR10_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                        elif ds_aug == "cifar100":
                            raw_ds = CIFAR100_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                        elif ds_aug == "mnist":
                            raw_ds = MNIST_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                        elif ds_aug == "fashion-mnist":
                            raw_ds = FashionMNIST_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                        elif ds_aug == "svhn":
                            raw_ds = SVHN_custom(datadir, dataidxs=train_idxs, train=True, transform=None)
                        else:
                            raw_ds = None
                        if raw_ds is not None:
                            before_list, after_list = [], []
                            for idx in range(min(n_aug_show, len(raw_ds))):
                                img, _ = raw_ds[idx]
                                if isinstance(img, _np.ndarray):
                                    img = Image.fromarray(img.astype("uint8"), mode="L" if img.ndim == 2 else "RGB")
                                elif hasattr(img, "numpy"):
                                    img = Image.fromarray(img.numpy().astype("uint8"), mode="L")
                                elif not isinstance(img, Image.Image):
                                    img = Image.fromarray(_np.asarray(img))
                                before_list.append(transform_test(img))
                                after_list.append(transform_train(img))
                            X_before = torch.stack(before_list)
                            X_after = torch.stack(after_list)
                            st.markdown("**Before (no aug) → After (RandAugment)**")
                            for i in range(len(before_list)):
                                c1, c2 = st.columns(2)
                                with c1:
                                    st.image(_aug_to_display(X_before[i], ds_aug), caption=f"Original {i+1}", use_container_width=True)
                                with c2:
                                    st.image(_aug_to_display(X_after[i], ds_aug), caption=f"RandAug {i+1}", use_container_width=True)
                        else:
                            st.info("Raw dataset not supported for this dataset in preview.")
            except Exception as e:
                st.error(f"Positive (RandAugment) preview failed: {e}")
                import traceback
                st.code(traceback.format_exc())

        with aug_subtabs[2]:
            st.caption("Both: Original → RandAugment → RandAugment + negative. Shows positive then negative on the same sample.")
            NEG_AUG_OPTIONS_BOTH = [
                ("cutpaste", "CutPaste"), ("rot", "Rotate"), ("blur", "Blur"),
                ("shuffle", "Shuffle"), ("smoothshuffle", "Smooth shuffle"), ("paint", "Paint"),
            ]
            neg_both_sel = st.selectbox(
                "Negative to apply on top of RandAugment",
                options=[x[0] for x in NEG_AUG_OPTIONS_BOTH],
                format_func=lambda x: next(n for k, n in NEG_AUG_OPTIONS_BOTH if k == x),
                key="viz_neg_both",
            )
            try:
                from PIL import Image
                try:
                    from augmentations.positive_augmentations import get_transform
                    from augmentations.negative_augmentations import cut, rot, blur, paint
                    from augmentations.negative_augmentations import generate_shuffled_tensors, smooth_patch_edges
                    from augmentations.negative_augmentations import generate_permutations
                except ImportError:
                    from positive_augmentations import get_transform
                    from negative_augmentations import cut, rot, blur, paint
                    from negative_augmentations import generate_shuffled_tensors, smooth_patch_edges
                    from negative_augmentations import generate_permutations
                class _Args:
                    dataset = None
                _args = _Args()
                _args.dataset = ds_aug
                transform_train, transform_test = get_transform("rand-augment", image_size=image_size, args=_args, dataset=ds_aug)
                if transform_train is None:
                    st.warning("RandAugment not available; showing negative only.")
                    X_orig, X_pos = X_no_aug, X_no_aug
                else:
                    import numpy as _np
                    from dataloader import (
                        CIFAR10_truncated, CIFAR100_truncated, MNIST_truncated, FashionMNIST_truncated,
                        SVHN_custom, load_cifar10_data, load_cifar100_data, load_mnist_data,
                        load_fashion_mnist_data, load_svhn_data,
                    )
                    raw_ds = None
                    if ds_aug == "cifar10":
                        _, y_train, _, _, _, _ = load_cifar10_data(datadir)
                        train_idxs = _np.where(_np.isin(_np.asarray(y_train), list(known_classes)))[0][:n_aug_show]
                        raw_ds = CIFAR10_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                    elif ds_aug == "cifar100":
                        _, y_train, _, _ = load_cifar100_data(datadir)
                        train_idxs = _np.where(_np.isin(_np.asarray(y_train), list(known_classes)))[0][:n_aug_show]
                        raw_ds = CIFAR100_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                    elif ds_aug == "mnist":
                        _, y_train, _, _ = load_mnist_data(datadir)
                        train_idxs = _np.where(_np.isin(_np.asarray(y_train), list(known_classes)))[0][:n_aug_show]
                        raw_ds = MNIST_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                    elif ds_aug == "fashion-mnist":
                        _, y_train, _, _, _, _ = load_fashion_mnist_data(datadir)
                        train_idxs = _np.where(_np.isin(_np.asarray(y_train), list(known_classes)))[0][:n_aug_show]
                        raw_ds = FashionMNIST_truncated(datadir, dataidxs=train_idxs, train=True, transform=None, download=False)
                    elif ds_aug == "svhn":
                        _, y_train, _, _ = load_svhn_data(datadir)
                        train_idxs = _np.where(_np.isin(_np.asarray(y_train), list(known_classes)))[0][:n_aug_show]
                        raw_ds = SVHN_custom(datadir, dataidxs=train_idxs, train=True, transform=None)
                    if raw_ds is not None:
                        X_orig_list, X_pos_list = [], []
                        for idx in range(min(n_aug_show, len(raw_ds))):
                            img, _ = raw_ds[idx]
                            if isinstance(img, _np.ndarray):
                                img = Image.fromarray(img.astype("uint8"), mode="L" if img.ndim == 2 else "RGB")
                            elif hasattr(img, "numpy"):
                                img = Image.fromarray(img.numpy().astype("uint8"), mode="L")
                            if not isinstance(img, Image.Image):
                                img = Image.fromarray(_np.asarray(img))
                            X_orig_list.append(transform_test(img))
                            X_pos_list.append(transform_train(img))
                        X_orig = torch.stack(X_orig_list)
                        X_pos = torch.stack(X_pos_list)
                    else:
                        X_orig = X_no_aug
                        X_pos = X_no_aug
                perm_path = PROJECT_ROOT / "permutations.pt"
                if neg_both_sel in ("shuffle", "smoothshuffle") and not perm_path.exists():
                    generate_permutations(grid_size=2, num_permutations=100, save_path=str(perm_path))
                X_neg_list = []
                for i in range(X_pos.size(0)):
                    x = X_pos[i : i + 1]
                    if neg_both_sel == "cutpaste":
                        out = cut(x)
                    elif neg_both_sel == "rot":
                        out = rot(x)
                    elif neg_both_sel == "blur":
                        out = blur(x)
                    elif neg_both_sel == "shuffle":
                        out, _ = generate_shuffled_tensors(x, grid_size=2, path=str(perm_path))
                    elif neg_both_sel == "smoothshuffle":
                        out, _ = generate_shuffled_tensors(x, grid_size=2, path=str(perm_path))
                        out = smooth_patch_edges(out, grid_size=2, blur_kernel_size=5)
                    elif neg_both_sel == "paint":
                        out = paint(x)
                    else:
                        out = x
                    X_neg_list.append(out.squeeze(0))
                X_neg_both = torch.stack(X_neg_list)
                st.markdown("**Original → RandAugment → RandAugment + " + neg_both_sel + "**")
                for i in range(X_orig.size(0)):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.image(_aug_to_display(X_orig[i], ds_aug), caption=f"Original {i+1}", use_container_width=True)
                    with c2:
                        st.image(_aug_to_display(X_pos[i], ds_aug), caption=f"RandAug {i+1}", use_container_width=True)
                    with c3:
                        st.image(_aug_to_display(X_neg_both[i], ds_aug), caption=f"+ {neg_both_sel} {i+1}", use_container_width=True)
            except Exception as e:
                st.error(f"Both augmentation failed: {e}")
                import traceback
                st.code(traceback.format_exc())
