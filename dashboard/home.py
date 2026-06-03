"""
OSR Experiment Dashboard - Experiment -> Sweep -> Queue hierarchy.
Experiment = one main.py run. Sweep = collection of experiments from one config. Queue = ordered sweeps (sequential). Multiple queues run in parallel.
"""
import os
import sys
import json
import copy
import gc
import importlib
import inspect
import random
import re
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
    from dashboard import time_estimation
except ImportError:
    time_estimation = _import_local_module("dashboard_time_estimation_local", DASHBOARD_DIR / "time_estimation.py")
try:
    from dashboard import cloud_queues_local as cloud_ql
except ImportError:
    cloud_ql = _import_local_module("dashboard_cloud_queues_local", DASHBOARD_DIR / "cloud_queues_local.py")
try:
    from experiments.workspaces import WORKSPACE_CONFIGS, workspace_keys, workspace_for_result_dir
except ImportError:
    WORKSPACE_CONFIGS = {
        "main_experiments": {
            "label": "Main Experiments",
            "result_dir": "results/main_experiments/small",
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
            "result_dir": "results/hp_ablation/small",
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
            "result_dir": "results/negative_ablation/small",
            "result_scan_dir": "results/negative_ablation",
            "available_methods": [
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
            "default_methods": ["n_shuffle"],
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
    dropout_list_str,
    label_smoothing_list_str,
    sampling_mode_list_str,
    use_batchnorm_list_str,
):
    """Read the current sidebar selections into a plain dict."""
    dataset_list = list(st.session_state.get("config_selected_datasets", []))
    selected_method_list = list(st.session_state.get(methods_state_key, []))
    method_list = resolve_workspace_methods(selected_workspace, selected_method_list)
    init_seed_list = list(st.session_state.get("config_seed_list", [2]))
    known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
    epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
    batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
    cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
    weight_decay_list = [float(x) for x in st.session_state.get("config_weight_decay_list", [0.0])]
    dropout_list = [float(x) for x in st.session_state.get("config_dropout_list", [0.0])]
    label_smoothing_list = [float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0])]
    sampling_mode_list = [str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"])]
    use_batchnorm_list = [int(x) for x in st.session_state.get("config_use_batchnorm_list", [1])]
    model_list = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
    optimizer_list = list(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
    momentum_list = list(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM)) if "sgd" in optimizer_list else list(MAIN_DEFAULT_MOMENTUM)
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
        "weight_decay_list": weight_decay_list,
        "dropout_list": dropout_list,
        "label_smoothing_list": label_smoothing_list,
        "sampling_mode_list": sampling_mode_list,
        "use_batchnorm_list": use_batchnorm_list,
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
        "dropout_list_str": dropout_list_str,
        "label_smoothing_list_str": label_smoothing_list_str,
        "sampling_mode_list_str": sampling_mode_list_str,
        "use_batchnorm_list_str": use_batchnorm_list_str,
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
        "weight_decay_list_str": " ".join(str(x) for x in inputs["weight_decay_list"]),
        "dropout_list_str": " ".join(str(x) for x in inputs["dropout_list"]),
        "label_smoothing_list_str": " ".join(str(x) for x in inputs["label_smoothing_list"]),
        "sampling_mode_list_str": " ".join(str(x) for x in inputs["sampling_mode_list"]),
        "use_batchnorm_list_str": " ".join(str(int(x)) for x in inputs["use_batchnorm_list"]),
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


def _save_sweep_to_queue(
    queue_id,
    sweep_name,
    params,
    experiments,
    sweep_kind="Sweep",
    *,
    replace_queue_sweeps=False,
    clear_queue_results=False,
):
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
    if replace_queue_sweeps:
        new_sweep_ids = [sweep_id]
    else:
        new_sweep_ids = list(target_queue.get("sweep_ids") or []) + [sweep_id]
    updates = {"sweep_ids": new_sweep_ids}
    if clear_queue_results:
        updates["completed"] = []
        updates["failed"] = []
    if replace_queue_sweeps:
        updates["current_index"] = 0
        updates["current"] = None
        updates["runner_pid"] = None
        updates["progress_file"] = None
        updates["cancel_requested"] = False
        updates["ended_at"] = None
        updates["started_at"] = None
    st = target_queue.get("status")
    if new_sweep_ids and st in ("idle", "done", "cancelled"):
        updates["status"] = "pending"
    elif not replace_queue_sweeps and st == "idle":
        updates["status"] = "pending"
    data.update_queue(queue_id, **updates)
    return True, f"**Sweep created:** {name} ({len(experiments)} experiments)."


_RERUN_FAILED_REQUIRED_KEYS = (
    "init_seed",
    "dataset",
    "known_classes",
    "method",
    "batch_size",
    "cd_lr",
    "epochs_classifier",
    "model",
    "optimizer",
    "momentum",
    "grid_size",
    "device",
    "datadir",
)


def _config_ready_for_runner(cfg):
    if not cfg or not isinstance(cfg, dict):
        return False
    return all(k in cfg and cfg[k] is not None and cfg[k] != "" for k in _RERUN_FAILED_REQUIRED_KEYS)


def collect_runnable_failed_configs(queue_id):
    """Chronological runnable configs from failed queue_results (deep copies). Also returns count of skipped rows."""
    timeline = data.get_queue_experiment_timeline(queue_id)
    out = []
    skipped = 0
    for row in timeline:
        if row.get("status") != "failed":
            continue
        cfg = row.get("config") or {}
        if not _config_ready_for_runner(cfg):
            skipped += 1
            continue
        out.append(copy.deepcopy(cfg))
    return out, skipped


def enqueue_rerun_failed_sweep(queue_id):
    configs, skipped = collect_runnable_failed_configs(queue_id)
    if not configs:
        if skipped:
            return (
                False,
                "No restorable failed configs (original sweep may have been removed or edited). "
                "Recreate the sweep from Configuration or fix **queue_results** in the database.",
            )
        return False, "No failed experiments on this queue."
    params = {"sweep_mode": "explicit", "explicit_experiments": configs}
    sweep_name = f"Rerun failed ({len(configs)})"
    ok, msg = _save_sweep_to_queue(
        queue_id,
        sweep_name,
        params,
        configs,
        sweep_kind="Rerun failed",
        replace_queue_sweeps=True,
        clear_queue_results=True,
    )
    if ok:
        msg = (
            msg
            + " This queue now contains **only** this retry sweep (previous sweeps were removed from the queue; they remain in the global sweep list). "
            + "Completed/failed history for this queue was cleared so progress matches the retry."
        )
    if ok and skipped:
        msg = msg + f" ({skipped} failed row(s) had incomplete config and were skipped.)"
    return ok, msg


try:
    from experiments.known_layouts import (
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


def _home_clamp_multi_pills(state_key, options, default_if_empty):
    """Align session list with option set; empty selection â†’ default (same idea as Results & Analytics st.pills)."""
    opts = list(options)
    if not opts:
        return
    opt_set = set(opts)
    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [o for o in cur if o in opt_set]
    if not filtered:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
    else:
        st.session_state[state_key] = filtered


def _home_clamp_multi_pills_ordered(state_key, options, default_if_empty):
    """Same as _home_clamp_multi_pills but order follows `options` (for stable sweep ordering)."""
    _home_clamp_multi_pills(state_key, options, default_if_empty)
    opts = list(options)
    if not opts:
        return
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return
    opt_set = set(cur)
    ordered = [o for o in opts if o in opt_set]
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


def _home_clamp_multi_pills_float(state_key, options, default_if_empty):
    """Clamp list to float presets (LR, weight decay, momentum) with stable float matching."""
    opts = list(options)
    if not opts:
        return

    def nearest(v):
        fv = float(v)
        for o in opts:
            fo = float(o)
            if abs(fo - fv) <= 1e-9 * max(1.0, abs(fo)):
                return o
        return None

    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = []
    for x in cur:
        n = nearest(x)
        if n is not None and n not in filtered:
            filtered.append(n)
    if not filtered:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
    else:
        st.session_state[state_key] = filtered


def _home_clamp_multi_pills_float_ordered(state_key, options, default_if_empty):
    """Float clamp + order follows `options`."""
    _home_clamp_multi_pills_float(state_key, options, default_if_empty)
    opts = list(options)
    if not opts:
        return
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return

    def nearest(v):
        fv = float(v)
        for o in opts:
            fo = float(o)
            if abs(fo - fv) <= 1e-9 * max(1.0, abs(fo)):
                return o
        return None

    ordered = []
    for o in opts:
        if any(nearest(x) == o for x in cur):
            ordered.append(o)
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


def _home_clamp_neg_modes(state_key, neg_modes, default_if_empty):
    """Neg-integration presets: valid modes only, order follows neg_modes."""
    _home_clamp_multi_pills(state_key, neg_modes, default_if_empty)
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return
    opt_set = set(cur)
    ordered = [m for m in neg_modes if m in opt_set]
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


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
  /* Main content: fixed height, own vertical scroll */
  section.main .block-container { max-height: calc(100vh - 4rem); overflow-y: auto; overflow-x: hidden; padding-bottom: 2rem; }
  /* Prevent body from scrolling so only sidebar and main have scrollbars */
  div[data-testid="stAppViewContainer"] { height: 100vh; overflow: hidden; }
</style>
"""
st.markdown(DASHBOARD_LAYOUT_CSS, unsafe_allow_html=True)


_VIZ_BANK_CACHE_KEYS = (
    "viz_openmix_bank_tensor",
    "viz_openmix_bank_tensor_path",
)


def _clear_viz_bank_cache(st_session_state=None):
    """Release large OpenMix preview tensors held by the dashboard process."""
    ss = st.session_state if st_session_state is None else st_session_state
    cleared = False
    for key in _VIZ_BANK_CACHE_KEYS:
        if key in ss:
            ss.pop(key, None)
            cleared = True
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return cleared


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


# Options
DATASET_SCALE_OPTIONS = ("small", "large")
SMALL_DATASETS = ["mnist", "fashion-mnist", "svhn", "cifar10"]
LARGE_DATASETS = ["cifar10-100", "tiny-imagenet"]
HP_LARGE_DATASETS = ["cifar10-100", "cifar10+cifar100", "tiny-imagenet"]
AVAILABLE_DATASETS = SMALL_DATASETS + LARGE_DATASETS
MAIN_DEFAULT_EPOCHS = [100]
MAIN_DEFAULT_LR = [0.05]
MAIN_DEFAULT_OPTIMIZER = ["sgd"]
MAIN_DEFAULT_MOMENTUM = [0.9]

LARGE_VARIANT_OPTIONS = ("1", "2", "3", "4")
LARGE_VARIANT_LABELS = {
    "1": "1 (4800/class)",
    "2": "2 (2000/class)",
    "3": "3 (800/class)",
    "4": "4 (100/class)",
}
LARGE_POOL_DEFS = {
    "cifar10-100": {
        "a": {"label": "A", "token": "pool_a", "summary": "airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck"},
        "b": {"label": "B", "token": "pool_b", "summary": "bird, cat, deer, dog, frog, horse"},
        "c": {"label": "C", "token": "pool_c", "summary": "airplane, automobile, ship, truck"},
        "d": {"label": "D", "token": "pool_d", "summary": "automobile, dog, truck"},
        "e": {"label": "E", "token": "pool_e", "summary": "airplane, automobile, dog"},
        "f": {"label": "F", "token": "pool_f", "summary": "cat, dog, truck"},
        "g": {"label": "G", "token": "pool_g", "summary": "deer, horse, truck"},
        "h": {"label": "H", "token": "pool_h", "summary": "cat, dog"},
        "i": {"label": "I", "token": "pool_i", "summary": "deer, horse"},
        "j": {"label": "J", "token": "pool_j", "summary": "dog, airplane"},
        "k": {"label": "K", "token": "pool_k", "summary": "frog, ship"},
        "l": {"label": "L", "token": "pool_l", "summary": "automobile, truck"},
        "m": {"label": "M", "token": "pool_m", "summary": "automobile, airplane"},
    },
    "cifar10+cifar100": {
        "x": {"label": "X", "token": "x", "summary": "CIFAR-10 all classes + 10 fixed CIFAR-100 classes"},
        "y": {"label": "Y", "token": "y", "summary": "CIFAR-10 all classes + 50 fixed CIFAR-100 classes"},
    },
    "tiny-imagenet": {
        "a": {"label": "A", "token": "a", "summary": "random 20 classes"},
        "b": {"label": "B", "token": "b", "summary": "random 20 classes"},
        "c": {"label": "C", "token": "c", "summary": "random 20 classes"},
        "d": {"label": "D", "token": "d", "summary": "random 20 classes"},
        "e": {"label": "E", "token": "e", "summary": "random 20 classes"},
        "f": {"label": "F", "token": "f", "summary": "random 20 classes"},
    },
}


def _large_preset_id(dataset, pool_key, variant):
    if dataset == "cifar10-100":
        prefix = "c10"
    elif dataset == "cifar10+cifar100":
        prefix = "c10c100"
    else:
        prefix = "tiny"
    return f"{prefix}_{pool_key}_{variant}"


def _large_known_spec(dataset, pool_key, variant):
    pool_def = LARGE_POOL_DEFS[dataset][pool_key]
    if dataset == "cifar10-100":
        return f"preset:c10p100_{pool_def['token']}_v{variant}"
    if dataset == "cifar10+cifar100":
        return f"preset:hp_c10c100_pool_{pool_def['token']}"
    return f"preset:tiny_random_{pool_def['token']}_v{variant}"


LARGE_EXPERIMENT_PRESETS = {
    _large_preset_id(dataset, pool_key, variant): {
        "label": pool_def["label"] if dataset == "cifar10+cifar100" else f"{pool_def['label']}{variant}",
        "pool_label": pool_def["label"],
        "variant": variant,
        "dataset": dataset,
        "known_spec": _large_known_spec(dataset, pool_key, variant),
        "summary": pool_def["summary"],
    }
    for dataset, pools in LARGE_POOL_DEFS.items()
    for pool_key, pool_def in pools.items()
    for variant in (("1",) if dataset == "cifar10+cifar100" else LARGE_VARIANT_OPTIONS)
}

# Fixed-width labels for balanced pill buttons (dataset key -> display label)
DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "fashion-mnist": "FMNIST",
    "cifar10": "CIF10",
    "cifar10-100": "C10+100",
    "cifar10+cifar100": "C10+C100",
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
    "VGG11BN": "VGG11",
    "VGG13BN": "VGG13",
    "VGG16BN": "VGG16",
    "ResNet18Custom": "RNet18",
    "ResNet34Custom": "RNet34",
    "ResNet50Custom": "RNet50",
}
# All models/datasets for Data Visualization (always show every option, not just sidebar selection)
ALL_VIZ_MODELS = list(MODEL_DISPLAY_NAMES.keys())
ALL_VIZ_DATASETS = list(AVAILABLE_DATASETS)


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


def _known_similarity_ranking_candidates(dataset):
    ds = str(dataset).strip()
    if not ds:
        return []
    candidates = [
        PROJECT_ROOT / "similarity_result" / ds / "consensus" / "known_preset_rankings_consensus.json",
        PROJECT_ROOT / "results" / "class_similarity" / ds / "consensus" / "known_preset_rankings_consensus.json",
    ]
    seen = set()
    out = []
    for p in candidates:
        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def _load_similarity_rankings_for_dataset(dataset, metric_preference=None):
    """
    Load similarity-based known preset rankings for a dataset.
    Prefers consensus output, then falls back to per-model aggregate outputs.
    """
    metric_order = list(metric_preference or ["combined", "penultimate", "logit"])
    for path in _known_similarity_ranking_candidates(dataset):
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (json.JSONDecodeError, OSError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        for metric_name in metric_order:
            metric_block = payload.get(metric_name)
            if isinstance(metric_block, dict) and isinstance(metric_block.get("by_k"), dict):
                return metric_name, metric_block, path

    # Fallback: first aggregate ranking found for this dataset.
    pattern = f"**/{str(dataset).strip()}/*/aggregate/known_preset_rankings.json"
    for path in PROJECT_ROOT.glob(pattern):
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (json.JSONDecodeError, OSError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        for metric_name in metric_order:
            metric_block = payload.get(metric_name)
            if isinstance(metric_block, dict) and isinstance(metric_block.get("by_k"), dict):
                return metric_name, metric_block, path
    return None, None, None


def _preset_mapping_from_similarity_rankings(metric_block):
    """
    Convert a metric ranking block into preset mapping:
      { "<N>_known": { "variant1": [...], "variant2": [...] } }
    """
    out = {}
    by_k = metric_block.get("by_k", {}) if isinstance(metric_block, dict) else {}
    if not isinstance(by_k, dict):
        return out
    for count_folder, entry in by_k.items():
        if not isinstance(entry, dict):
            continue
        easy = entry.get("variant1_easy", {}) if isinstance(entry.get("variant1_easy"), dict) else {}
        hard = entry.get("variant2_hard", {}) if isinstance(entry.get("variant2_hard"), dict) else {}
        easy_known = easy.get("known_classes")
        hard_known = hard.get("known_classes")
        if isinstance(easy_known, list):
            out.setdefault(count_folder, {})["variant1"] = sorted(int(x) for x in easy_known)
        if isinstance(hard_known, list):
            out.setdefault(count_folder, {})["variant2"] = sorted(int(x) for x in hard_known)
    return out


def _neg_preview_config_path():
    return DASHBOARD_DIR / "neg_preview_config.json"


def _load_neg_preview_config():
    path = _neg_preview_config_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError, TypeError):
        return {}


def _save_neg_preview_config(data):
    path = _neg_preview_config_path()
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
    if ds_name in ("mnist", "fashion-mnist", "cifar10", "cifar10-100", "svhn"):
        return 10
    if ds_name == "cifar100":
        return 100
    if ds_name == "tiny-imagenet":
        return 200
    return 10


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
    if ds in {"cifar10-100", "cifar10+cifar100", "tiny-imagenet"}:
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

st.title("OSR Experiment Dashboard")
st.caption("**Experiment** -> **Sweep** (one config -> many experiments) -> **Queue** (ordered sweeps, sequential). Multiple **queues** run in parallel.")

# ---- Configuration in sidebar (previously the Configuration tab) ----
with st.sidebar:
    st.markdown("### Configuration")
    st.caption("Create sweeps and assign them to queues. Monitoring is on the main area.")

    # Pill selections live in session_state (buttons can't be inside form and toggle correctly)
    if "config_selected_datasets" not in st.session_state:
        st.session_state["config_selected_datasets"] = ["cifar10-100"]
    if "config_dataset_scale" not in st.session_state:
        st.session_state["config_dataset_scale"] = "large"
    if "config_workspace" not in st.session_state:
        st.session_state["config_workspace"] = "main_experiments"
    if "config_seed_list" not in st.session_state:
        st.session_state["config_seed_list"] = [2]
    if "config_known_classes_list" not in st.session_state:
        st.session_state["config_known_classes_list"] = ["5_known/variant1"]
    if "config_epochs_list" not in st.session_state:
        st.session_state["config_epochs_list"] = list(MAIN_DEFAULT_EPOCHS)

    ws_keys = workspace_keys()
    if st.session_state.get("config_workspace") not in ws_keys:
        st.session_state["config_workspace"] = ws_keys[0]
    if _HAS_ST_PILLS:
        st.pills(
            "Workspace",
            options=ws_keys,
            selection_mode="single",
            key="config_workspace",
            format_func=lambda k: WORKSPACE_CONFIGS[k]["label"],
        )
    else:
        st.caption("Workspace")
        current_ws = st.session_state["config_workspace"]
        ws_cols = st.columns(len(ws_keys))
        for i, ws_key in enumerate(ws_keys):
            label = WORKSPACE_CONFIGS[ws_key]["label"]
            if ws_cols[i].button(
                label,
                key=f"config_ws_btn_{ws_key}",
                type="primary" if ws_key == current_ws else "secondary",
            ):
                if ws_key != current_ws:
                    st.session_state["config_workspace"] = ws_key
                    st.rerun()
    selected_workspace = st.session_state["config_workspace"]
    if selected_workspace != "hp_ablation":
        st.session_state["config_use_batchnorm_list"] = [1]
        st.session_state["config_sampling_mode_list"] = ["uniform"]
    workspace_cfg = WORKSPACE_CONFIGS[selected_workspace]
    available_methods = workspace_cfg["available_methods"]
    methods_state_key = f"config_selected_methods_{selected_workspace}"
    if methods_state_key not in st.session_state:
        st.session_state[methods_state_key] = list(workspace_cfg.get("default_methods") or [])
    else:
        valid = set(available_methods)
        sel = [m for m in st.session_state[methods_state_key] if m in valid]
        if sel != st.session_state[methods_state_key] or not sel:
            st.session_state[methods_state_key] = sel if sel else list(workspace_cfg.get("default_methods") or [])

    # Top row: short name | Save toggle | Queue (single-select: local + cloud)
    config_slots = _ensure_fixed_queues()
    config_slots = (config_slots + [None] * 4)[:4]
    cloud_slots = _ensure_cloud_queues()
    local_queue_options = [QUEUE_LABELS[i] for i in range(4) if config_slots[i] is not None]
    cloud_queue_options = [q.get("name") for q in cloud_slots if isinstance(q, dict) and q.get("name")]
    queue_options = local_queue_options + cloud_queue_options
    queue_option_to_target = {QUEUE_LABELS[i]: config_slots[i]["id"] for i in range(4) if config_slots[i] is not None}
    for cq in cloud_slots:
        name = cq.get("name")
        if name:
            queue_option_to_target[name] = f"cloud::{cq.get('id')}"

    name_col, save_col = st.columns([1, 1])
    with name_col:
        sweep_name = st.text_input(
            "Sweep name",
            value="",
            placeholder="Blank â†’ Sweep 1 - Q1, Sweep 2 - Q1, â€¦ (per queue) or type a custom name",
            key="config_sweep_name",
            max_chars=80,
            help="Optional custom name. Leave blank to let the dashboard generate a queue-specific sweep name.",
        )
    with save_col:
        config_save_results = st.checkbox(
            "Save results",
            value=True,
            key="config_save_results",
            help="Save metrics, graphs, and confusion matrices under the active workspace result directory.",
        )
        config_save_classifier = st.checkbox("Save classifier", value=True, key="config_save_classifier", help="When saving results, also save model weights.")
    st.write("**Qeues**")
    st.caption("Choose where this sweep will be appended.")
    if queue_options:
        existing_sel = st.session_state.get("config_add_to_queue")
        if existing_sel not in queue_options:
            st.session_state["config_add_to_queue"] = queue_options[0]
        local_row = [q for q in local_queue_options][:4]
        cloud_row_1 = [q for q in cloud_queue_options][:4]
        cloud_row_2 = [q for q in cloud_queue_options][4:8]
        queue_display_name = {}
        for i, opt in enumerate(local_queue_options, start=1):
            queue_display_name[opt] = f"Local {i}"
        for i, opt in enumerate(cloud_queue_options, start=1):
            queue_display_name[opt] = f"Cloud {i}"
        flat_options = local_row + cloud_row_1 + cloud_row_2
        option_labels = [queue_display_name.get(opt, opt) for opt in flat_options]
        selected_opt = st.session_state.get("config_add_to_queue", flat_options[0])
        selected_index = flat_options.index(selected_opt) if selected_opt in flat_options else 0
        st.markdown(
            """
            <style>
            div[data-testid="stRadio"] div[role="radiogroup"] {
                display: flex;
                flex-wrap: wrap;
                row-gap: 0.25rem;
            }
            div[data-testid="stRadio"] div[role="radiogroup"] > label {
                width: 25%;
                margin-right: 0;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        selected_label = st.radio(
            "Qeues",
            options=option_labels,
            index=selected_index,
            key="config_add_to_queue_label",
            horizontal=True,
            label_visibility="collapsed",
            help="The new sweep will be appended to this queue.",
        )
        label_to_option = {queue_display_name.get(opt, opt): opt for opt in flat_options}
        add_to_queue_sel = label_to_option.get(selected_label, flat_options[0])
        st.session_state["config_add_to_queue"] = add_to_queue_sel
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

    _SEED_FIXED_OPTS = [1, 2, 3, 4, 5, 6]
    if _HAS_ST_PILLS:
        _home_clamp_multi_pills_ordered("config_seed_fixed_selected", _SEED_FIXED_OPTS, [2])
        st.pills(
            "Seed",
            options=_SEED_FIXED_OPTS,
            selection_mode="multi",
            key="config_seed_fixed_selected",
            format_func=str,
        )
        rand_selected = bool(st.session_state.get("config_seed_rand_selected", False))
        rand_value = st.session_state.get("config_seed_rand_value")
        rand_label = str(rand_value) if (rand_selected and rand_value is not None) else "rand"
        if st.button(
            rand_label,
            key="pill_seed_rand",
            type="primary" if rand_selected else "secondary",
            help="Add one random seed between 10 and 100.",
        ):
            if rand_selected:
                st.session_state["config_seed_rand_selected"] = False
                st.session_state["config_seed_rand_value"] = None
            else:
                st.session_state["config_seed_rand_selected"] = True
                st.session_state["config_seed_rand_value"] = random.randint(10, 100)
            st.rerun()
    else:
        st.write("**Seed**")
        seed_pill_cols = st.columns(7)
        fixed_seed_selected = set(st.session_state.get("config_seed_fixed_selected", []))
        for idx, seed_value in enumerate(_SEED_FIXED_OPTS):
            with seed_pill_cols[idx]:
                is_selected = seed_value in fixed_seed_selected
                if st.button(
                    str(seed_value),
                    key=f"pill_seed_{seed_value}",
                    type="primary" if is_selected else "secondary",
                    help=f"Include initialization seed {seed_value} as a fixed condition.",
                ):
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
            if st.button(
                rand_label,
                key="pill_seed_rand",
                type="primary" if rand_selected else "secondary",
                help="Add one random seed between 10 and 100.",
            ):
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

    st.write("**Dataset scale**")
    if _HAS_ST_PILLS:
        st.pills(
            "Dataset scale",
            options=list(DATASET_SCALE_OPTIONS),
            selection_mode="single",
            key="config_dataset_scale",
            format_func=lambda x: "Small" if x == "small" else "Large",
        )
    else:
        scale_cols = st.columns(2)
        cur_scale = st.session_state.get("config_dataset_scale", "small")
        if scale_cols[0].button("Small", key="pill_scale_small", type="primary" if cur_scale == "small" else "secondary"):
            st.session_state["config_dataset_scale"] = "small"
            st.rerun()
        if scale_cols[1].button("Large", key="pill_scale_large", type="primary" if cur_scale == "large" else "secondary"):
            st.session_state["config_dataset_scale"] = "large"
            st.rerun()
    selected_scale = st.session_state.get("config_dataset_scale", "small")
    st.caption("Small: MNIST, FMNIST, SVHN, CIFAR10 | Large: CIFAR10+100, TinyImageNet")
    visible_datasets = (
        SMALL_DATASETS
        if selected_scale == "small"
        else (HP_LARGE_DATASETS if selected_workspace == "hp_ablation" else LARGE_DATASETS)
    )
    default_datasets = ["mnist"] if selected_scale == "small" else ["cifar10-100"]
    if not any(ds in visible_datasets for ds in st.session_state.get("config_selected_datasets", [])):
        st.session_state["config_selected_datasets"] = list(default_datasets)
    # Main / HP / ablation workspaces: small vs large under the same family as main_experiments.
    if selected_workspace == "main_experiments":
        if selected_scale == "large":
            config_result_dir = "results/main_experiments/large"
        elif selected_scale == "small":
            config_result_dir = "results/main_experiments/small"
    elif selected_workspace == "hp_ablation":
        if selected_scale == "large":
            config_result_dir = "results/hp_ablation/large"
        else:
            config_result_dir = "results/hp_ablation/small"
    elif selected_workspace == "negative_ablation":
        if selected_scale == "large":
            config_result_dir = "results/negative_ablation/large"
        else:
            config_result_dir = "results/negative_ablation/small"
    elif selected_workspace == "positive_ablation":
        if selected_scale == "large":
            config_result_dir = "results/positive_ablation/large"
        else:
            config_result_dir = "results/positive_ablation/small"

    # Dataset: st.pills when available (same look as Results & Analytics); else primary/secondary buttons
    if _HAS_ST_PILLS:
        _home_clamp_multi_pills("config_selected_datasets", visible_datasets, default_datasets)
        st.pills(
            "Dataset",
            options=list(visible_datasets),
            selection_mode="multi",
            key="config_selected_datasets",
            format_func=lambda x: DATASET_DISPLAY_NAMES.get(x, str(x)).strip(),
        )
    else:
        st.write("**Dataset**")
        ds_cols = st.columns(len(visible_datasets))
        for idx, d in enumerate(visible_datasets):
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

    # Known classes: grouped presets for small datasets, explicit preset pools for large datasets.
    kc_list = st.session_state["config_known_classes_list"]
    selected_datasets_for_known = list(st.session_state.get("config_selected_datasets", [])) or ["mnist"]
    if selected_scale == "large":
        st.write("**Pools**")
        st.caption("Large datasets use curated known-class pools; variants control the per-class train cap.")
        selected_large_presets = []
        if _HAS_ST_PILLS:
            for dataset_key, state_key, default_pools in (
                ("cifar10-100", "config_large_pools_c10", ["a"]),
                ("cifar10+cifar100", "config_large_pools_c10c100", ["x"]),
                ("tiny-imagenet", "config_large_pools_tiny", ["a"]),
            ):
                if dataset_key not in selected_datasets_for_known:
                    st.session_state[state_key] = []
                    continue
                st.caption(DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key))
                pool_options = list(LARGE_POOL_DEFS[dataset_key].keys())
                _home_clamp_multi_pills(state_key, pool_options, default_pools)
                st.pills(
                    f"{DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key)} pools",
                    options=pool_options,
                    selection_mode="multi",
                    key=state_key,
                    format_func=lambda x, d=dataset_key: LARGE_POOL_DEFS[d][x]["label"],
                )
        else:
            for dataset_key, state_key, default_pools in (
                ("cifar10-100", "config_large_pools_c10", ["a"]),
                ("cifar10+cifar100", "config_large_pools_c10c100", ["x"]),
                ("tiny-imagenet", "config_large_pools_tiny", ["a"]),
            ):
                if dataset_key not in selected_datasets_for_known:
                    st.session_state[state_key] = []
                    continue
                st.caption(DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key))
                pool_options = list(LARGE_POOL_DEFS[dataset_key].keys())
                current_pools = [p for p in st.session_state.get(state_key, default_pools) if p in pool_options]
                if not current_pools:
                    current_pools = list(default_pools)
                cols = st.columns(max(1, min(4, len(pool_options))))
                for idx, pool_key in enumerate(pool_options):
                    with cols[idx % len(cols)]:
                        label = LARGE_POOL_DEFS[dataset_key][pool_key]["label"]
                        selected = pool_key in current_pools
                        if st.button(
                            label,
                            key=f"pill_large_pool_{dataset_key}_{pool_key}",
                            type="primary" if selected else "secondary",
                            help=LARGE_POOL_DEFS[dataset_key][pool_key]["summary"],
                        ):
                            if selected:
                                current_pools.remove(pool_key)
                            else:
                                current_pools.append(pool_key)
                            if not current_pools:
                                current_pools = list(default_pools)
                            st.session_state[state_key] = [p for p in pool_options if p in current_pools]
                            st.rerun()
                st.session_state[state_key] = [p for p in pool_options if p in current_pools]
        st.caption("Variant")
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills("config_large_variants", list(LARGE_VARIANT_OPTIONS), ["1"])
            st.pills(
                "Variant",
                options=list(LARGE_VARIANT_OPTIONS),
                selection_mode="multi",
                key="config_large_variants",
                format_func=lambda x: LARGE_VARIANT_LABELS.get(x, x),
            )
        else:
            current_variants = [v for v in st.session_state.get("config_large_variants", ["1"]) if v in LARGE_VARIANT_OPTIONS]
            if not current_variants:
                current_variants = ["1"]
            cols = st.columns(len(LARGE_VARIANT_OPTIONS))
            for idx, variant in enumerate(LARGE_VARIANT_OPTIONS):
                with cols[idx % len(cols)]:
                    is_selected = variant in current_variants
                    if st.button(
                        LARGE_VARIANT_LABELS.get(variant, variant),
                        key=f"pill_large_variant_{variant}",
                        type="primary" if is_selected else "secondary",
                        help="Per-class training sample cap for each selected pool.",
                    ):
                        if is_selected:
                            current_variants.remove(variant)
                        else:
                            current_variants.append(variant)
                        if not current_variants:
                            current_variants = ["1"]
                        st.session_state["config_large_variants"] = [v for v in LARGE_VARIANT_OPTIONS if v in current_variants]
                        st.rerun()
            st.session_state["config_large_variants"] = [v for v in LARGE_VARIANT_OPTIONS if v in current_variants]
        for dataset_key, state_key in (
            ("cifar10-100", "config_large_pools_c10"),
            ("cifar10+cifar100", "config_large_pools_c10c100"),
            ("tiny-imagenet", "config_large_pools_tiny"),
        ):
            if dataset_key not in selected_datasets_for_known:
                continue
            for pool_key in st.session_state.get(state_key, []):
                variant_iter = ["1"] if dataset_key == "cifar10+cifar100" else st.session_state.get("config_large_variants", ["1"])
                for variant in variant_iter:
                    preset_id = _large_preset_id(dataset_key, pool_key, variant)
                    if preset_id in LARGE_EXPERIMENT_PRESETS:
                        selected_large_presets.append(preset_id)
        st.session_state["config_large_experiment_presets"] = selected_large_presets
        st.session_state["config_known_classes_list"] = [
            LARGE_EXPERIMENT_PRESETS[p]["known_spec"]
            for p in selected_large_presets
            if p in LARGE_EXPERIMENT_PRESETS
        ]
        if selected_large_presets:
            st.caption("Selected: " + " | ".join(LARGE_EXPERIMENT_PRESETS[p]["label"] for p in selected_large_presets))
        else:
            st.caption("Selected: none")
        kc_list = st.session_state["config_known_classes_list"]
    else:
        if "config_large_experiment_presets" in st.session_state:
            st.session_state["config_large_experiment_presets"] = []
        st.session_state["config_large_pools_c10"] = []
        st.session_state["config_large_pools_c10c100"] = []
        st.session_state["config_large_pools_tiny"] = []
        st.session_state["config_large_variants"] = ["1"]
        # Keep small-dataset known preset defaults sane when moving from large -> small.
        if not any("/" in str(x) and "_known" in str(x) for x in kc_list):
            st.session_state["config_known_classes_list"] = ["5_known/variant1"]
            kc_list = st.session_state["config_known_classes_list"]

    if selected_scale == "small":
        kc_list = st.session_state["config_known_classes_list"]
        if not any("/" in str(x) and "_known" in str(x) for x in kc_list):
            st.session_state["config_known_classes_list"] = ["5_known/variant1"]
            kc_list = st.session_state["config_known_classes_list"]
        st.caption("Small known presets are edited on the Data Diversity page.")
        st.caption(f"Selected: {', '.join(_known_preset_label(t) for t in kc_list) or 'none'}")
        if describe_grouped_known_token is not None and kc_list:
            for token in kc_list:
                preview_parts = []
                for ds_name in selected_datasets_for_known:
                    desc = describe_grouped_known_token(ds_name, token)
                    if desc:
                        preview_parts.append(f"{ds_name}: {{{desc}}}")
                if preview_parts:
                    st.caption(f"{_known_preset_label(token)} -> {' | '.join(preview_parts)}")

    if selected_scale == "small" and False:
        grouped_tokens_set = set()
        if grouped_known_tokens_for_dataset is not None:
            for ds_name in selected_datasets_for_known:
                for token in grouped_known_tokens_for_dataset(ds_name):
                    grouped_tokens_set.add(token)
        # Canonical order: V1 1-9, V1 50/100, V2 1-9, V2 50/100.
        canonical_order = (
            [f"{k}_known/variant1" for k in range(1, 10)]
            + ["50_known/variant1", "100_known/variant1"]
            + [f"{k}_known/variant2" for k in range(1, 10)]
            + ["50_known/variant2", "100_known/variant2"]
        )
        grouped_tokens = [t for t in canonical_order if t in grouped_tokens_set]
        if not grouped_tokens:
            st.write("**Known classes**")
        # Keep only grouped preset tokens in session (drop legacy custom values like "5")
        if grouped_tokens and kc_list:
            valid = [x for x in kc_list if x in grouped_tokens_set]
            if valid != kc_list:
                st.session_state["config_known_classes_list"] = valid
                st.rerun()
            kc_list = st.session_state["config_known_classes_list"]
        if grouped_tokens:
            st.caption("Select preset(s). Use Preset Editor page to modify class mappings.")
            v1_9, v2_9, v1_2050, v2_2050 = _known_class_row_tokens(grouped_tokens)
            _known_row_merge_keys = (
                "config_known_row_v1_1_9",
                "config_known_row_v2_1_9",
                "config_known_row_v1_20_50",
                "config_known_row_v2_20_50",
            )
            if _HAS_ST_PILLS:
                row_defs = list(zip(_known_row_merge_keys, (v1_9, v2_9, v1_2050, v2_2050)))
                _sync_known_class_rows_from_main(st.session_state["config_known_classes_list"], row_defs)
                if v1_9:
                    st.pills(
                        "Variant 1 (1-9 classes)",
                        options=v1_9,
                        selection_mode="multi",
                        key="config_known_row_v1_1_9",
                        format_func=_known_preset_label,
                    )
                if v2_9:
                    st.pills(
                        "Variant 2 (1-9 classes)",
                        options=v2_9,
                        selection_mode="multi",
                        key="config_known_row_v2_1_9",
                        format_func=_known_preset_label,
                    )
                if v1_2050:
                    st.pills(
                        "Variant 1 (20 / 50 classes)",
                        options=v1_2050,
                        selection_mode="multi",
                        key="config_known_row_v1_20_50",
                        format_func=_known_preset_label,
                    )
                if v2_2050:
                    st.pills(
                        "Variant 2 (20 / 50 classes)",
                        options=v2_2050,
                        selection_mode="multi",
                        key="config_known_row_v2_20_50",
                        format_func=_known_preset_label,
                    )
                _merge_known_class_rows_to_main(canonical_order, grouped_tokens_set, list(_known_row_merge_keys))
            else:
                st.write("**Known classes**")
                kc_list = st.session_state["config_known_classes_list"]
                for row_label, tokens_in_row in (
                    ("Variant 1 (1-9 classes)", v1_9),
                    ("Variant 2 (1-9 classes)", v2_9),
                    ("Variant 1 (20 / 50 classes)", v1_2050),
                    ("Variant 2 (20 / 50 classes)", v2_2050),
                ):
                    if not tokens_in_row:
                        continue
                    st.caption(row_label)
                    cols = st.columns(len(tokens_in_row))
                    for idx, token in enumerate(tokens_in_row):
                        with cols[idx]:
                            label = _known_preset_label(token)
                            is_selected = token in kc_list
                            safe_key = str(token).replace("/", "_").replace(" ", "_")
                            if st.button(
                                label,
                                key=f"pill_known_grouped_{safe_key}",
                                type="primary" if is_selected else "secondary",
                                help="Known/unknown preset for the selected datasets. Edit mappings in Preset Editor.",
                            ):
                                sel = list(kc_list)
                                if token in sel:
                                    sel.remove(token)
                                else:
                                    sel.append(token)
                                st.session_state["config_known_classes_list"] = sel
                                st.rerun()
            kc_list = st.session_state["config_known_classes_list"]
            st.caption(f"Selected: {', '.join(_known_preset_label(t) for t in kc_list) or 'none'}")
            if describe_grouped_known_token is not None and kc_list:
                for token in kc_list:
                    preview_parts = []
                    for ds_name in selected_datasets_for_known:
                        desc = describe_grouped_known_token(ds_name, token)
                        if desc:
                            preview_parts.append(f"{ds_name}: {{{desc}}}")
                    if preview_parts:
                        st.caption(f"{_known_preset_label(token)} â†’ {' | '.join(preview_parts)}")

    if _HAS_ST_PILLS:
        _home_clamp_multi_pills(
            methods_state_key,
            available_methods,
            list(workspace_cfg.get("default_methods") or []),
        )
        st.pills(
            "Method",
            options=list(available_methods),
            selection_mode="multi",
            key=methods_state_key,
        )
    else:
        st.write("**Method**")
        n_method_cols = 4
        method_cols = st.columns(n_method_cols)
        for idx, m in enumerate(available_methods):
            with method_cols[idx % n_method_cols]:
                selected = m in st.session_state[methods_state_key]
                if st.button(
                    m,
                    key=f"pill_method_{m}",
                    type="primary" if selected else "secondary",
                    help="Evaluate this method for every selected fixed-condition configuration.",
                ):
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
        "VGG11BN",
        "VGG13BN",
        "VGG16BN",
        "ResNet18Custom",
        "ResNet34Custom",
        "ResNet50Custom",
    ]
    if "config_model_selected" not in st.session_state:
        st.session_state["config_model_selected"] = ["SimpleCNN2"]
    if _HAS_ST_PILLS:
        _home_clamp_multi_pills("config_model_selected", AVAILABLE_MODELS, ["SimpleCNN2"])
        st.pills(
            "Model",
            options=list(AVAILABLE_MODELS),
            selection_mode="multi",
            key="config_model_selected",
            format_func=lambda x: MODEL_DISPLAY_NAMES.get(x, str(x)),
        )
    else:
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
        existing_epochs = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
        st.session_state["config_epochs_fixed_selected"] = [e for e in existing_epochs if e in [1, 20, 100]]
    if "config_epochs_custom_enabled" not in st.session_state:
        st.session_state["config_epochs_custom_enabled"] = any(int(x) not in [1, 20, 100] for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS))
    if "config_epochs_custom_values" not in st.session_state:
        st.session_state["config_epochs_custom_values"] = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS) if int(x) not in [1, 20, 100]]

    _EPOCH_PRESETS = [1, 20, 100]
    if _HAS_ST_PILLS:
        _home_clamp_multi_pills_ordered("config_epochs_fixed_selected", _EPOCH_PRESETS, MAIN_DEFAULT_EPOCHS)
        st.pills(
            "Epochs",
            options=_EPOCH_PRESETS,
            selection_mode="multi",
            key="config_epochs_fixed_selected",
            format_func=str,
        )
        custom_enabled = bool(st.session_state.get("config_epochs_custom_enabled", False))
        if st.button(
            "custom",
            key="pill_epochs_custom",
            type="primary" if custom_enabled else "secondary",
            help="Enable manual epoch values in addition to the preset epoch pills.",
        ):
            st.session_state["config_epochs_custom_enabled"] = not custom_enabled
            if custom_enabled:
                st.session_state["config_epochs_custom_values"] = []
            st.rerun()
    else:
        st.write("**Epochs**")
        ep_pill_cols = st.columns(4)
        fixed_epochs_selected = set(st.session_state.get("config_epochs_fixed_selected", []))
        for idx, ep in enumerate(_EPOCH_PRESETS):
            with ep_pill_cols[idx]:
                is_selected = ep in fixed_epochs_selected
                if st.button(
                    str(ep),
                    key=f"pill_epochs_{ep}",
                    type="primary" if is_selected else "secondary",
                    help=f"Train for {ep} epochs.",
                ):
                    if is_selected:
                        fixed_epochs_selected.discard(ep)
                    else:
                        fixed_epochs_selected.add(ep)
                    st.session_state["config_epochs_fixed_selected"] = sorted(fixed_epochs_selected)
                    st.rerun()

        with ep_pill_cols[3]:
            custom_enabled = bool(st.session_state.get("config_epochs_custom_enabled", False))
            if st.button(
                "custom",
                key="pill_epochs_custom",
                type="primary" if custom_enabled else "secondary",
                help="Enable manual epoch values in addition to the preset epoch pills.",
            ):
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
            new_epochs = st.number_input(
                "Epochs value",
                min_value=1,
                value=20,
                key="epochs_new",
                label_visibility="collapsed",
                help="Add a custom epoch count to the sweep.",
            )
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

    # Learning rate: 0.1, 0.05, 0.01, 0.001, 0.0001 + custom (like epochs)
    LR_FIXED_OPTIONS = [0.1, 0.05, 0.01, 0.001, 0.0001]
    if "config_lr_fixed_selected" not in st.session_state:
        existing_lr = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
        st.session_state["config_lr_fixed_selected"] = [x for x in existing_lr if x in LR_FIXED_OPTIONS]
    if "config_lr_custom_enabled" not in st.session_state:
        existing_lr = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
        st.session_state["config_lr_custom_enabled"] = any(x not in LR_FIXED_OPTIONS for x in existing_lr)
    if "config_lr_custom_values" not in st.session_state:
        existing_lr = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
        st.session_state["config_lr_custom_values"] = [x for x in existing_lr if x not in LR_FIXED_OPTIONS]
    if "config_lr_list" not in st.session_state:
        st.session_state["config_lr_list"] = list(MAIN_DEFAULT_LR)

    def _lr_pill_label(lr):
        lr = float(lr)
        return str(lr) if lr >= 0.01 else f"{lr:.4f}"

    if _HAS_ST_PILLS:
        _home_clamp_multi_pills_float_ordered("config_lr_fixed_selected", LR_FIXED_OPTIONS, MAIN_DEFAULT_LR)
        st.pills(
            "Learning rate",
            options=LR_FIXED_OPTIONS,
            selection_mode="multi",
            key="config_lr_fixed_selected",
            format_func=_lr_pill_label,
        )
        lr_custom_enabled = bool(st.session_state.get("config_lr_custom_enabled", False))
        if st.button(
            "custom",
            key="pill_lr_custom",
            type="primary" if lr_custom_enabled else "secondary",
            help="Enable manual learning-rate values in addition to the preset LR pills.",
        ):
            st.session_state["config_lr_custom_enabled"] = not lr_custom_enabled
            if lr_custom_enabled:
                st.session_state["config_lr_custom_values"] = []
            st.rerun()
    else:
        st.write("**Learning rate**")
        lr_pill_cols = st.columns(len(LR_FIXED_OPTIONS) + 1)
        lr_fixed_selected = set(st.session_state.get("config_lr_fixed_selected", []))
        for idx, lr in enumerate(LR_FIXED_OPTIONS):
            with lr_pill_cols[idx]:
                is_selected = lr in lr_fixed_selected
                label = _lr_pill_label(lr)
                if st.button(
                    label,
                    key=f"pill_lr_{lr}",
                    type="primary" if is_selected else "secondary",
                    help=f"Include learning rate {lr}.",
                ):
                    if is_selected:
                        lr_fixed_selected.discard(lr)
                    else:
                        lr_fixed_selected.add(lr)
                    st.session_state["config_lr_fixed_selected"] = sorted(lr_fixed_selected)
                    st.rerun()
        with lr_pill_cols[len(LR_FIXED_OPTIONS)]:
            lr_custom_enabled = bool(st.session_state.get("config_lr_custom_enabled", False))
            if st.button(
                "custom",
                key="pill_lr_custom",
                type="primary" if lr_custom_enabled else "secondary",
                help="Enable manual learning-rate values in addition to the preset LR pills.",
            ):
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
            new_lr = st.number_input(
                "LR value",
                min_value=1e-6,
                value=5e-4,
                step=1e-5,
                format="%.2e",
                key="lr_new",
                label_visibility="collapsed",
                help="Add a custom learning rate to the sweep.",
            )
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

    optimizer_section = st.container()
    batch_size_section = st.container()

    # Weight decay default is only 0.
    if "config_weight_decay_list" not in st.session_state:
        st.session_state["config_weight_decay_list"] = [0.0]
    WEIGHT_DECAY_OPTIONS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]

    def _wd_pill_label(wd):
        return "0" if float(wd) == 0.0 else f"{float(wd):.0e}"

    if _HAS_ST_PILLS:
        _home_clamp_multi_pills_float_ordered("config_weight_decay_list", WEIGHT_DECAY_OPTIONS, [0.0])
        cur_wd = st.session_state.get("config_weight_decay_list")
        if isinstance(cur_wd, list) and not cur_wd:
            st.session_state["config_weight_decay_list"] = [0.0]
        st.pills(
            "Weight decay",
            options=WEIGHT_DECAY_OPTIONS,
            selection_mode="multi",
            key="config_weight_decay_list",
            format_func=_wd_pill_label,
        )
    else:
        st.write("**Weight decay**")
        wd_cols = st.columns(len(WEIGHT_DECAY_OPTIONS))
        wd_selected = set(float(x) for x in st.session_state.get("config_weight_decay_list", [0.0]))
        for idx, wd in enumerate(WEIGHT_DECAY_OPTIONS):
            with wd_cols[idx]:
                is_selected = wd in wd_selected
                label = _wd_pill_label(wd)
                if st.button(
                    label,
                    key=f"pill_weight_decay_{idx}",
                    type="primary" if is_selected else "secondary",
                    help=f"Include weight decay {wd}.",
                ):
                    if is_selected:
                        wd_selected.discard(wd)
                    else:
                        wd_selected.add(wd)
                    if not wd_selected:
                        wd_selected = {0.0}
                    st.session_state["config_weight_decay_list"] = sorted(wd_selected)
                    st.rerun()
    wd_caption = ", ".join("0" if float(x) == 0.0 else f"{float(x):.0e}" for x in st.session_state.get("config_weight_decay_list", [0.0]))
    st.caption(f"Selected: {wd_caption}")

    if "config_dropout_list" not in st.session_state:
        st.session_state["config_dropout_list"] = [0.0]
    DROPOUT_OPTIONS = [0.0, 0.1, 0.2, 0.3, 0.5]
    if _HAS_ST_PILLS:
        _home_clamp_multi_pills_float_ordered("config_dropout_list", DROPOUT_OPTIONS, [0.0])
        cur_dropout = st.session_state.get("config_dropout_list")
        if isinstance(cur_dropout, list) and not cur_dropout:
            st.session_state["config_dropout_list"] = [0.0]
        st.pills(
            "Dropout",
            options=DROPOUT_OPTIONS,
            selection_mode="multi",
            key="config_dropout_list",
            format_func=lambda x: f"{float(x):.1f}",
        )
    else:
        st.write("**Dropout**")
        dropout_cols = st.columns(len(DROPOUT_OPTIONS))
        dropout_selected = set(float(x) for x in st.session_state.get("config_dropout_list", [0.0]))
        for idx, drop_p in enumerate(DROPOUT_OPTIONS):
            with dropout_cols[idx]:
                is_selected = drop_p in dropout_selected
                if st.button(
                    f"{drop_p:.1f}",
                    key=f"pill_dropout_{idx}",
                    type="primary" if is_selected else "secondary",
                    help=f"Include dropout {drop_p:.1f}.",
                ):
                    if is_selected:
                        dropout_selected.discard(drop_p)
                    else:
                        dropout_selected.add(drop_p)
                    if not dropout_selected:
                        dropout_selected = {0.0}
                    st.session_state["config_dropout_list"] = sorted(dropout_selected)
                    st.rerun()
    st.caption(
        "Selected: "
        + ", ".join(f"{float(x):.1f}" for x in st.session_state.get("config_dropout_list", [0.0]))
    )

    if "config_label_smoothing_list" not in st.session_state:
        st.session_state["config_label_smoothing_list"] = [0.0]
    LABEL_SMOOTHING_OPTIONS = [0.0, 0.05, 0.1, 0.2]
    if _HAS_ST_PILLS:
        _home_clamp_multi_pills_float_ordered("config_label_smoothing_list", LABEL_SMOOTHING_OPTIONS, [0.0])
        cur_ls = st.session_state.get("config_label_smoothing_list")
        if isinstance(cur_ls, list) and not cur_ls:
            st.session_state["config_label_smoothing_list"] = [0.0]
        st.pills(
            "Label smoothing",
            options=LABEL_SMOOTHING_OPTIONS,
            selection_mode="multi",
            key="config_label_smoothing_list",
            format_func=lambda x: f"{float(x):.2f}",
        )
    else:
        st.write("**Label smoothing**")
        ls_cols = st.columns(len(LABEL_SMOOTHING_OPTIONS))
        ls_selected = set(float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0]))
        for idx, ls in enumerate(LABEL_SMOOTHING_OPTIONS):
            with ls_cols[idx]:
                is_selected = ls in ls_selected
                if st.button(
                    f"{ls:.2f}",
                    key=f"pill_label_smoothing_{idx}",
                    type="primary" if is_selected else "secondary",
                    help=f"Include label smoothing {ls:.2f}.",
                ):
                    if is_selected:
                        ls_selected.discard(ls)
                    else:
                        ls_selected.add(ls)
                    if not ls_selected:
                        ls_selected = {0.0}
                    st.session_state["config_label_smoothing_list"] = sorted(ls_selected)
                    st.rerun()
    st.caption(
        "Selected: "
        + ", ".join(f"{float(x):.2f}" for x in st.session_state.get("config_label_smoothing_list", [0.0]))
    )

    if selected_workspace == "hp_ablation":
        if "config_use_batchnorm_list" not in st.session_state:
            st.session_state["config_use_batchnorm_list"] = [1]
        BATCHNORM_OPTIONS = [1, 0]

        def _bn_pill_label(v):
            return "on" if int(v) == 1 else "off"

        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_ordered("config_use_batchnorm_list", BATCHNORM_OPTIONS, [1])
            cur_bn = st.session_state.get("config_use_batchnorm_list")
            if isinstance(cur_bn, list) and not cur_bn:
                st.session_state["config_use_batchnorm_list"] = [1]
            st.pills(
                "BatchNorm (SimpleCNN)",
                options=BATCHNORM_OPTIONS,
                selection_mode="multi",
                key="config_use_batchnorm_list",
                format_func=_bn_pill_label,
            )
        else:
            st.write("**BatchNorm (SimpleCNN)**")
            bn_cols = st.columns(len(BATCHNORM_OPTIONS))
            bn_selected = set(int(x) for x in st.session_state.get("config_use_batchnorm_list", [1]))
            for idx, bn_val in enumerate(BATCHNORM_OPTIONS):
                with bn_cols[idx]:
                    is_selected = bn_val in bn_selected
                    if st.button(
                        _bn_pill_label(bn_val),
                        key=f"pill_batchnorm_{idx}",
                        type="primary" if is_selected else "secondary",
                        help=f"Use BatchNorm {_bn_pill_label(bn_val)}.",
                    ):
                        if is_selected:
                            bn_selected.discard(bn_val)
                        else:
                            bn_selected.add(bn_val)
                        if not bn_selected:
                            bn_selected = {1}
                        st.session_state["config_use_batchnorm_list"] = sorted(bn_selected, reverse=True)
                        st.rerun()
        st.caption(
            "Selected: "
            + ", ".join(_bn_pill_label(x) for x in st.session_state.get("config_use_batchnorm_list", [1]))
        )

        if "config_sampling_mode_list" not in st.session_state:
            st.session_state["config_sampling_mode_list"] = ["uniform"]
        SAMPLING_MODE_OPTIONS = ["uniform", "class_balanced", "class_imbalanced"]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_ordered("config_sampling_mode_list", SAMPLING_MODE_OPTIONS, ["uniform"])
            cur_sampling = st.session_state.get("config_sampling_mode_list")
            if isinstance(cur_sampling, list) and not cur_sampling:
                st.session_state["config_sampling_mode_list"] = ["uniform"]
            st.pills(
                "Sampling",
                options=SAMPLING_MODE_OPTIONS,
                selection_mode="multi",
                key="config_sampling_mode_list",
            )
        else:
            st.write("**Sampling**")
            sm_cols = st.columns(len(SAMPLING_MODE_OPTIONS))
            sm_selected = set(str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"]))
            for idx, mode in enumerate(SAMPLING_MODE_OPTIONS):
                with sm_cols[idx]:
                    is_selected = mode in sm_selected
                    if st.button(
                        mode,
                        key=f"pill_sampling_mode_{idx}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include sampling mode '{mode}' in the sweep.",
                    ):
                        if is_selected:
                            sm_selected.discard(mode)
                        else:
                            sm_selected.add(mode)
                        if not sm_selected:
                            sm_selected = {"uniform"}
                        st.session_state["config_sampling_mode_list"] = sorted(sm_selected)
                        st.rerun()
        st.caption("Selected: " + ", ".join(st.session_state.get("config_sampling_mode_list", ["uniform"])))

    with optimizer_section:
        # Optimizer: sgd, adamw. Momentum pills are only relevant for sgd.
        if "config_optimizer_selected" not in st.session_state:
            st.session_state["config_optimizer_selected"] = list(MAIN_DEFAULT_OPTIMIZER)
        if "config_momentum_selected" not in st.session_state:
            st.session_state["config_momentum_selected"] = list(MAIN_DEFAULT_MOMENTUM)

        _OPT_PRESETS = ["sgd", "adamw"]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills("config_optimizer_selected", _OPT_PRESETS, MAIN_DEFAULT_OPTIMIZER)
            cur_opt = st.session_state.get("config_optimizer_selected")
            if isinstance(cur_opt, list) and not cur_opt:
                st.session_state["config_optimizer_selected"] = list(MAIN_DEFAULT_OPTIMIZER)
            st.pills(
                "Optimizer",
                options=_OPT_PRESETS,
                selection_mode="multi",
                key="config_optimizer_selected",
            )
        else:
            st.write("**Optimizer**")
            opt_cols = st.columns(3)
            optimizer_selected = set(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
            for idx, opt in enumerate(_OPT_PRESETS):
                with opt_cols[idx]:
                    is_selected = opt in optimizer_selected
                    if st.button(
                        opt,
                        key=f"pill_optimizer_{opt}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include optimizer {opt} in the sweep.",
                    ):
                        if is_selected:
                            optimizer_selected.discard(opt)
                        else:
                            optimizer_selected.add(opt)
                        if not optimizer_selected:
                            optimizer_selected.add("adamw")
                        st.session_state["config_optimizer_selected"] = sorted(optimizer_selected)
                        st.rerun()
        st.caption(f"Selected: {', '.join(st.session_state.get('config_optimizer_selected', MAIN_DEFAULT_OPTIMIZER)) or 'none'}")

        if "sgd" in st.session_state.get("config_optimizer_selected", []):
            MOMENTUM_OPTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            if _HAS_ST_PILLS:
                _home_clamp_multi_pills_float_ordered("config_momentum_selected", MOMENTUM_OPTIONS, MAIN_DEFAULT_MOMENTUM)
                cur_mom = st.session_state.get("config_momentum_selected")
                if isinstance(cur_mom, list) and not cur_mom:
                    st.session_state["config_momentum_selected"] = list(MAIN_DEFAULT_MOMENTUM)
                st.pills(
                    "Momentum (for SGD)",
                    options=MOMENTUM_OPTIONS,
                    selection_mode="multi",
                    key="config_momentum_selected",
                    format_func=str,
                )
            else:
                st.write("**Momentum** (for SGD)")
                mom_cols = st.columns(len(MOMENTUM_OPTIONS))
                momentum_selected = set(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM))
                for idx, mom in enumerate(MOMENTUM_OPTIONS):
                    with mom_cols[idx]:
                        is_selected = mom in momentum_selected
                        if st.button(
                            str(mom),
                            key=f"pill_momentum_{mom}",
                            type="primary" if is_selected else "secondary",
                            help=f"Use momentum {mom} for SGD runs.",
                        ):
                            if is_selected:
                                momentum_selected.discard(mom)
                            else:
                                momentum_selected.add(mom)
                            st.session_state["config_momentum_selected"] = sorted(momentum_selected) if momentum_selected else list(MAIN_DEFAULT_MOMENTUM)
                            st.rerun()
            st.caption(f"Selected: {', '.join(str(m) for m in st.session_state.get('config_momentum_selected', MAIN_DEFAULT_MOMENTUM))}")

    with batch_size_section:
        # Batch size: pills 16, 32, 64, 128, 256
        if "config_batch_size_selected" not in st.session_state:
            st.session_state["config_batch_size_selected"] = [64]
        BATCH_SIZE_OPTIONS = [16, 32, 64, 128, 256]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_ordered("config_batch_size_selected", BATCH_SIZE_OPTIONS, [64])
            cur_bs = st.session_state.get("config_batch_size_selected")
            if isinstance(cur_bs, list) and not cur_bs:
                st.session_state["config_batch_size_selected"] = [64]
            st.pills(
                "Batch size",
                options=BATCH_SIZE_OPTIONS,
                selection_mode="multi",
                key="config_batch_size_selected",
                format_func=str,
            )
        else:
            st.write("**Batch size**")
            bs_cols = st.columns(len(BATCH_SIZE_OPTIONS))
            batch_size_selected = set(st.session_state.get("config_batch_size_selected", [64]))
            for idx, bs in enumerate(BATCH_SIZE_OPTIONS):
                with bs_cols[idx]:
                    is_selected = bs in batch_size_selected
                    if st.button(
                        str(bs),
                        key=f"pill_batch_size_{bs}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include batch size {bs}.",
                    ):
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
        neg_modes = ["kplus1", "k", "kk"]
        if "config_neg_integration_selected" not in st.session_state:
            defaults = list(workspace_cfg.get("default_neg_integration", ["kplus1"]))
            st.session_state["config_neg_integration_selected"] = [m for m in defaults if m in neg_modes] or ["kplus1"]

        if _HAS_ST_PILLS:
            _home_clamp_neg_modes("config_neg_integration_selected", neg_modes, ["kplus1"])
            st.pills(
                "Negative integration",
                options=neg_modes,
                selection_mode="multi",
                key="config_neg_integration_selected",
            )
        else:
            st.write("**Negative integration**")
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
        # BLS / EVT unknown detection (computed for all integration types when enabled)
        st.write("**Unknown detection**")
        st.checkbox(
            "Compute BLS & EVT",
            value=True,
            key="config_compute_bls_evt",
            help="Compute BLS and EVT unknown accuracy for all integration types (k, kk, k+1).",
        )
        st.caption("BLS and EVT use MLS (max known logits; k+1 excludes unknown head) from training data. Shown in Results under Binary OS acc â†’ BLS / EVT.")

    if selected_workspace == "hp_ablation":
        _PRETRAIN_OPTIONS = ["none", "jigsaw", "masked_prediction", "contrastive"]
        if "config_ssl_method" not in st.session_state or st.session_state.get("config_ssl_method") not in _PRETRAIN_OPTIONS:
            st.session_state["config_ssl_method"] = "none"
        if _HAS_ST_PILLS:
            st.pills(
                "Pretrain",
                options=_PRETRAIN_OPTIONS,
                selection_mode="single",
                key="config_ssl_method",
                help="Optional SSL pretraining method before supervised OSR training.",
            )
            ssl_method = str(st.session_state.get("config_ssl_method", "none"))
        else:
            ssl_method = st.selectbox(
                "Pretrain",
                options=_PRETRAIN_OPTIONS,
                index=_PRETRAIN_OPTIONS.index(str(st.session_state.get("config_ssl_method", "none"))),
                help="Optional SSL pretraining method before supervised OSR training.",
            )
            st.session_state["config_ssl_method"] = ssl_method
    else:
        st.session_state["config_ssl_method"] = "none"
        ssl_method = "none"
    ssl_epochs = 10
    ssl_lr = 1e-3
    ssl_weight_decay = 1e-5
    ssl_temperature = 0.2
    ssl_mask_ratio = 0.4
    ssl_mask_block_size = 4
    ssl_freeze_backbone = False

    with st.expander("Advanced settings (grid/device)", expanded=False):
        grid_size_list_str = st.text_input(
            "Grid size list (space-separated)",
            value="2",
            help="Only used by shuffle-based negative methods. Provide one or more grid sizes separated by spaces.",
        )
        device = st.text_input("Device", value="cuda:0", help="Execution device passed to training, for example `cuda:0` or `cpu`.")
        datadir = st.text_input("Data directory", value=str(PROJECT_ROOT / "data"), help="Root folder containing the datasets used by training.")
        save_sample_images = st.checkbox(
            "Save sample images",
            value=False,
            help="Save augmentation preview images for inspection. Mainly useful for debugging transformations.",
        )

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
            _epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
            _batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
            _cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
            _weight_decay_list = [float(x) for x in st.session_state.get("config_weight_decay_list", [0.0])]
            _dropout_list = [float(x) for x in st.session_state.get("config_dropout_list", [0.0])]
            _label_smoothing_list = [float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0])]
            _sampling_mode_list = [str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"])]
            if selected_workspace != "hp_ablation":
                _sampling_mode_list = ["uniform"]
            _use_batchnorm_list = [int(x) for x in st.session_state.get("config_use_batchnorm_list", [1])]
            _model_list = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
            _optimizer_list = list(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
            _momentum_list = list(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM)) if "sgd" in _optimizer_list else list(MAIN_DEFAULT_MOMENTUM)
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
                _init_seed_list, _batchsize_list, _cd_lr_list, _weight_decay_list, _dropout_list, _label_smoothing_list, _sampling_mode_list, _use_batchnorm_list, _epochs_classifier_list,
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
                st.caption("Total experiments: â€”")
            else:
                st.caption(f"Total experiments: **{total_experiments}**")
        with ep_col:
            if total_epochs_sweep is None:
                st.caption("Total epochs: â€”")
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
        elif not st.session_state.get("config_weight_decay_list"):
            st.error("Select at least one weight decay value.")
        elif not st.session_state.get("config_dropout_list"):
            st.error("Select at least one dropout value.")
        elif not st.session_state.get("config_label_smoothing_list"):
            st.error("Select at least one label smoothing value.")
        elif selected_workspace == "hp_ablation" and not st.session_state.get("config_sampling_mode_list"):
            st.error("Select at least one sampling mode.")
        elif selected_workspace == "hp_ablation" and not st.session_state.get("config_use_batchnorm_list"):
            st.error("Select at least one BatchNorm setting.")
        elif not st.session_state.get("config_optimizer_selected"):
            st.error("Select at least one optimizer (sgd or adamw).")
        else:
            try:
                init_seed_list = list(st.session_state.get("config_seed_list", [2]))
                known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
                epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
                batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
                batchsize_list_str = " ".join(str(x) for x in batchsize_list)
                cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
                weight_decay_list = [float(x) for x in st.session_state.get("config_weight_decay_list", [0.0])]
                dropout_list = [float(x) for x in st.session_state.get("config_dropout_list", [0.0])]
                label_smoothing_list = [float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0])]
                sampling_mode_list = [str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"])]
                if selected_workspace != "hp_ablation":
                    sampling_mode_list = ["uniform"]
                use_batchnorm_list = [int(x) for x in st.session_state.get("config_use_batchnorm_list", [1])]
                model_list_parsed = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
                optimizer_list = list(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
                momentum_list = list(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM)) if "sgd" in st.session_state.get("config_optimizer_selected", []) else list(MAIN_DEFAULT_MOMENTUM)
                grid_size_list = config_builder.parse_int_list(grid_size_list_str)
                model_list_str = " ".join(model_list_parsed)
                cd_lr_list_str = " ".join(str(x) for x in cd_lr_list)
                weight_decay_list_str = " ".join(str(x) for x in weight_decay_list)
                dropout_list_str = " ".join(str(x) for x in dropout_list)
                label_smoothing_list_str = " ".join(str(x) for x in label_smoothing_list)
                sampling_mode_list_str = " ".join(str(x) for x in sampling_mode_list)
                use_batchnorm_list_str = " ".join(str(int(x)) for x in use_batchnorm_list)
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
                    init_seed_list, batchsize_list, cd_lr_list, weight_decay_list, dropout_list, label_smoothing_list, sampling_mode_list, use_batchnorm_list, epochs_classifier_list,
                    model_list_parsed, optimizer_list, momentum_list, grid_size_list,
                    device, datadir, config_save_results, config_save_classifier if config_save_results else False, config_result_dir, save_sample_images,
                    **filtered_optional_kwargs,
                )
                if not experiments:
                    st.warning("No experiments generated.")
                else:
                    selected_target = queue_option_to_target.get(add_to_queue_sel)
                    if not selected_target and queue_options:
                        selected_target = queue_option_to_target.get(queue_options[0])
                    is_cloud_target = str(selected_target).startswith("cloud::")
                    target_queue = None if is_cloud_target else (data.get_queue(selected_target) if selected_target else None)
                    if (not is_cloud_target) and not target_queue:
                        st.error("Could not resolve the target queue for this sweep.")
                    else:
                        if is_cloud_target:
                            q_tag = _cloud_queue_label_to_tag(add_to_queue_sel)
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
                            "weight_decay_list_str": weight_decay_list_str,
                            "dropout_list_str": dropout_list_str,
                            "label_smoothing_list_str": label_smoothing_list_str,
                            "sampling_mode_list_str": sampling_mode_list_str,
                            "use_batchnorm_list_str": use_batchnorm_list_str,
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
                        if is_cloud_target:
                            cloud_queue_id = str(selected_target).split("::", 1)[1]
                            cloud_qs = _ensure_cloud_queues()
                            for cq in cloud_qs:
                                if cq.get("id") == cloud_queue_id:
                                    cq["sweep_ids"] = list(cq.get("sweep_ids") or []) + [sweep_id]
                                    if cq.get("status") == "idle":
                                        cq["status"] = "pending"
                                    break
                            _save_cloud_queues(cloud_qs)
                        else:
                            qu = target_queue
                            new_sweep_ids = list(qu.get("sweep_ids") or []) + [sweep_id]
                            updates = {"sweep_ids": new_sweep_ids}
                            if qu.get("status") == "idle":
                                updates["status"] = "pending"
                            data.update_queue(selected_target, **updates)
                        added_to = add_to_queue_sel
                        st.success(f"**Sweep created:** {name} ({len(experiments)} experiments). Added to **{added_to}**. See **Queues** on the main area.")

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
try:
    queue_time_estimates = time_estimation.refresh_queue_time_estimates_json(queues=queues)
except Exception:
    queue_time_estimates = {}
expanded_id = st.session_state.get("monitor_expanded_queue_id")
slots = (queues + [None] * 4)[:4]
queue_mode_tabs = st.tabs(["Local", "Cloud"])

with queue_mode_tabs[0]:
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
                cc_disp = vm.get("current_cfg")
                curr_line = _compact_exp_line(cc_disp) if cc_disp else "-"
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
                timing_card = data.get_queue_timing_stats(q["id"])
                sess_card_sec = _queue_session_wall_seconds(q)
                exp_sum_card = float(timing_card.get("total_experiment_seconds") or 0)
                time_bits_card = []
                if sess_card_sec is not None:
                    time_bits_card.append(f"queue session {_format_duration_sec(sess_card_sec)}")
                if exp_sum_card > 0:
                    time_bits_card.append(f"sum of experiments {_format_duration_sec(exp_sum_card)}")
                queue_time_html = ""
                if time_bits_card:
                    queue_time_html = (
                        f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.85);margin-top:4px;">'
                        f'â± {_html_esc(" Â· ".join(time_bits_card))}</div>'
                    )
                estimate_line = time_estimation.format_queue_estimate_label(
                    queue_time_estimates.get(q["id"]),
                    _format_duration_sec,
                )
                estimate_time_html = ""
                if estimate_line:
                    estimate_time_html = (
                        f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.80);margin-top:2px;">'
                        f'{_html_esc(estimate_line)}</div>'
                    )
                focus_sw_secs = 0.0
                if focus_sweep and focus_sweep.get("sweep_id"):
                    focus_sw_secs = float((timing_card.get("by_sweep_id") or {}).get(focus_sweep["sweep_id"]) or 0)
                sweep_time_html = ""
                if focus_sw_secs > 0:
                    sweep_time_html = (
                        f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.78);margin-top:2px;">'
                        f'Focus sweep total: {_html_esc(_format_duration_sec(focus_sw_secs))}</div>'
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
                    f'<div style="font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;">Current: {_html_esc(curr_line)}</div>'
                    f'{queue_time_html}'
                    f'{estimate_time_html}'
                    f'{sweep_time_html}'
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
                # Play / Pause on the card only; use expanded panel for Rerun failed
                has_sweeps = len(q.get("sweep_ids") or []) > 0
                if status == "running":
                    if st.button("Pause", key=f"monitor_pause_card_{q['id']}", use_container_width=True, type="primary"):
                        data.update_queue(q["id"], cancel_requested=True)
                        st.rerun()
                elif has_sweeps:
                    if st.button("Play", key=f"monitor_play_card_{q['id']}", use_container_width=True, type="primary"):
                        data.update_queue(q["id"], **_queue_play_updates(q))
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
            timing_ex = data.get_queue_timing_stats(q["id"])
            sess_ex = _queue_session_wall_seconds(q)
            exp_sum_ex = float(timing_ex.get("total_experiment_seconds") or 0)
            timing_md_parts = []
            if sess_ex is not None:
                timing_md_parts.append(f"Queue session wall: **{_format_duration_sec(sess_ex)}** (since Play)")
            if exp_sum_ex > 0:
                timing_md_parts.append(f"Total experiment wall (sum): **{_format_duration_sec(exp_sum_ex)}**")
            by_sw_ex = timing_ex.get("by_sweep_id") or {}
            sw_line_parts = []
            for sid in sorted(by_sw_ex.keys()):
                secs = float(by_sw_ex.get(sid) or 0)
                if secs > 0:
                    sn = sweeps_by_id.get(sid, {}).get("name", sid)
                    sw_line_parts.append(f"**{sn}**: {_format_duration_sec(secs)}")
            if sw_line_parts:
                timing_md_parts.append("Per sweep (sum of runs): " + " Â· ".join(sw_line_parts))
            estimate_md = time_estimation.format_queue_estimate_label(
                queue_time_estimates.get(q["id"]),
                _format_duration_sec,
            )
            if estimate_md:
                timing_md_parts.append(f"Estimate: **{estimate_md}**")
            timing_block = ("  \n" + "  \n".join(timing_md_parts)) if timing_md_parts else ""
            st.markdown(
                f"**Queue {queue_name}**  \n"
                f"{vm.get('waiting_count', 0)} waiting | {running_count} running | {vm.get('done_count', 0)} done | {len(failed_list)} failed"
                f"{timing_block}"
            )

            tab_running, tab_completed = st.tabs(["Running experiments", "Completed runs"])

            with tab_running:
                runnable_failed_exp, skipped_failed_n = collect_runnable_failed_configs(q["id"])
                can_rerun_failed_exp = len(runnable_failed_exp) > 0 and q.get("status") != "running"
                rerun_help_exp = (
                    "Builds a sweep of only failed runs, **replaces** this queueâ€™s sweep list with that sweep (so Play runs just retries), clears this queueâ€™s completed/failed history, and resets progress. Old sweeps stay in the global list for re-adding if needed."
                    if can_rerun_failed_exp
                    else "No failed runs with restorable configs, or the queue is still running."
                )
                run_col, rerun_col, reset_col = st.columns([1, 1, 1])
                with run_col:
                    if q.get("status") == "running":
                        if st.button("Pause", key=f"monitor_stop_{q['id']}", type="primary"):
                            data.update_queue(q["id"], cancel_requested=True)
                            st.rerun()
                    elif len(q.get("sweep_ids") or []) > 0:
                        if st.button("Play", key=f"monitor_start_{q['id']}", type="primary"):
                            data.update_queue(q["id"], **_queue_play_updates(q))
                            start_queue_runner(q["id"])
                            st.rerun()
                    else:
                        st.caption("Add sweeps in the sidebar to enable Play.")
                with rerun_col:
                    if q.get("status") == "running":
                        st.button(
                            "Rerun failed",
                            key=f"monitor_rerun_failed_exp_dis_{q['id']}",
                            disabled=True,
                            help="Pause the queue first; the runner does not pick up new sweeps mid-run.",
                        )
                    elif st.button(
                        "Rerun failed",
                        key=f"monitor_rerun_failed_exp_go_{q['id']}",
                        disabled=not can_rerun_failed_exp,
                        help=rerun_help_exp,
                    ):
                        ok_rf, msg_rf = enqueue_rerun_failed_sweep(q["id"])
                        if ok_rf:
                            st.success(msg_rf)
                        else:
                            st.error(msg_rf)
                        st.rerun()
                with reset_col:
                    if st.button("Reset queue", key=f"monitor_reset_queue_{q['id']}", help="Stop runner, remove all sweeps from this queue, clear results and progress; queue becomes idle."):
                        reset_queue_to_idle(q["id"])
                        st.rerun()

                with st.expander("Configs included on **Rerun failed** (restorable failures)", expanded=False):
                    if not runnable_failed_exp:
                        st.caption(
                            "None. Failed rows need a still-present sweep definition, or configs are incomplete."
                            if (failed_list or skipped_failed_n)
                            else "No failed experiments recorded for this queue."
                        )
                    else:
                        st.caption(f"{len(runnable_failed_exp)} experiment(s), in run order:")
                        for i, cfg in enumerate(runnable_failed_exp):
                            st.caption(f"{i + 1}. {_compact_exp_line(cfg)}")
                        if skipped_failed_n:
                            st.caption(f"{skipped_failed_n} failed row(s) omitted (incomplete or missing sweep).")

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
                        icon = "âœ“" if ok else "âœ—"
                        sweep_name = sweeps_by_id.get(row.get("sweep_id"), {}).get("name", row.get("sweep_id", "?"))
                        line = _compact_exp_line(row.get("config") or {})
                        ts = (row.get("finished_at") or "")[:19]
                        ws = row.get("wall_seconds")
                        ts_sub = ts
                        if ws is not None:
                            try:
                                ts_sub = f"{ts} Â· wall {_format_duration_sec(float(ws))}"
                            except (TypeError, ValueError):
                                pass
                        st.markdown(
                            f"{icon} **{label}** Â· `{sweep_name}` Â· {line}  \n"
                            f"<span style='opacity:0.75;font-size:0.85rem'>{_html_esc(ts_sub)}</span>",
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
    usage = gpu_monitor.get_gpu_usage()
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
            # Fixed colors: Usage (blue), Other (grey). Keep a simple two-bucket legend.
            GPU_COLORS = {
                "Usage": "#4a9eff",
                "Other": "#4a4a52",
            }
            labels = []
            values = []
            colors_list = []
            used_mb = int(usage.get("used_mb", 0) or 0)
            free_mb = int(usage.get("free_mb", 0) or 0)
            labels.append(f"Usage ({used_mb} MB)")
            values.append(used_mb)
            colors_list.append(GPU_COLORS["Usage"])
            labels.append(f"Other ({free_mb} MB)")
            values.append(free_mb)
            colors_list.append(GPU_COLORS["Other"])
            if sum(values) > 0:
                fig = go.Figure(
                    data=[
                        go.Pie(
                            labels=labels,
                            values=values,
                            hole=0.4,
                            marker_colors=colors_list,
                            showlegend=True,
                            legendgrouptitle_text="",
                            textinfo="percent",
                        )
                    ]
                )
                fig.update_layout(
                    title="GPU memory (usage vs other)",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e0e0e0", size=12),
                    legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
                    margin=dict(t=50, b=120),
                    height=470,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("No GPU usage detected yet.")
            if usage.get("attribution_note"):
                st.warning(usage.get("attribution_note"))
            st.caption("Auto-refresh every 30 s. Use **Refresh GPU** to update now.")
        except Exception as e:
            st.caption(f"Pie chart unavailable: {e}")

with queue_mode_tabs[1]:
    st.subheader("Cloud queues")
    st.caption(
        "Sweeps and ordering stay on this PC. **Play** runs `runner.py` locally; each experiment is submitted to the "
        "remote job API, the trained bundle is downloaded under your `result_dir`, then `main.py --eval_only` runs here."
    )
    cloud_queues = _ensure_cloud_queues()
    cloud_slots = (cloud_queues + [None] * 8)[:8]
    for row_start in (0, 4):
        cloud_cols = st.columns(4)
        for col_idx in range(4):
            idx = row_start + col_idx
            q = cloud_slots[idx]
            label = CLOUD_QUEUE_LABELS[idx]
            with cloud_cols[col_idx]:
                if q is None:
                    bg_color, fill_color = "#2a2a2a", "#3d3d3d"
                    status = "NO QUEUE"
                    n_sweeps = 0
                    done = 0
                    total = 0
                    curr_line = "-"
                    pct = 0
                    accent = "#94a3b8"
                    qid = None
                else:
                    status = str(q.get("status") or "idle")
                    n_sweeps = len(q.get("sweep_ids") or [])
                    done = len(q.get("completed") or [])
                    total = done + len(q.get("failed") or [])
                    cc = q.get("current")
                    curr_line = _compact_exp_line(cc) if isinstance(cc, dict) and cc else "-"
                    pct = 0
                    st_for_color = status if status in (
                        "idle", "pending", "running", "done", "cancelled", "failed",
                    ) else "pending"
                    bg_color, fill_color, accent = _queue_status_color(st_for_color)
                    qid = q.get("id")
                queue_bar = _bar_html("Queue progress", done, total, fill=accent, text=f"{done}/{total}" if total else "-", height=7)
                st.markdown(
                    f'<div style="border-radius:10px;border:1px solid rgba(255,255,255,0.2);padding:14px 16px;background:{bg_color};margin-bottom:10px;position:relative;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.2);">'
                    f'<div style="position:absolute;left:0;top:0;bottom:0;width:{pct}%;background:{fill_color};opacity:0.55;"></div>'
                    f'<div style="position:relative;z-index:1;">'
                    f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">'
                    f'<span style="font-weight:700;font-size:1rem;">{label}</span>'
                    f'<span style="font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:{accent};background:rgba(0,0,0,0.3);padding:2px 8px;border-radius:6px;">{status}</span>'
                    f'</div>'
                    f'<div style="font-size:0.8rem;color:rgba(255,255,255,0.9);">Sweeps: {n_sweeps} | {done}/{total or "-"} exp</div>'
                    f'<div style="font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;">Current: {_html_esc(curr_line)}</div>'
                    f'{queue_bar}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
                if qid and isinstance(q, dict):
                    has_sweeps = n_sweeps > 0
                    if status == "running":
                        if st.button(
                            "Pause",
                            key=f"cloud_monitor_pause_{idx}",
                            use_container_width=True,
                            type="primary",
                            help="Request cancel; runner stops after the current remote step when possible.",
                        ):
                            cloud_ql.update_cloud_queue(qid, cancel_requested=True)
                            st.rerun()
                    elif has_sweeps:
                        if st.button(
                            "Play",
                            key=f"cloud_monitor_play_{idx}",
                            use_container_width=True,
                            type="primary",
                            help="Start local runner for this cloud queue (remote train + local eval).",
                        ):
                            updates = _queue_play_updates(q)
                            updates["current_sweep_id"] = None
                            updates["current_exp_index"] = None
                            cloud_ql.update_cloud_queue(qid, **updates)
                            start_queue_runner(qid)
                            st.rerun()
                    else:
                        st.caption("Add sweeps in Configuration (assign to this cloud queue) first.")


# ---- Visualize sidebar options: models, dataset, negative augmentations ----
def _dashboard_model_for_viz(model_display_name, channels, size, out_dim=10):
    """Build a model instance for visualization (torchinfo/torchview). model_display_name = sidebar name."""
    MODEL_TO_MAIN = {
        "VGG11BN": "vgg11",
        "VGG13BN": "vgg13",
        "VGG16BN": "vgg16",
        "ResNet18Custom": "resnet18",
        "ResNet34Custom": "resnet34",
        "ResNet50Custom": "resnet50",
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
    if dataset in ("svhn", "cifar10", "cifar10-100", "cifar100"):
        return 3, 32
    if dataset in ("mnist", "fashion-mnist"):
        return 3, 28
    if dataset == "tiny-imagenet":
        return 3, 32
    return 3, 32


st.markdown("---")
st.subheader("Data Visualization")
st.caption("Explore all datasets, models, and presets. Options here are independent of sidebar configuration.")

viz_mode = st.radio(
    "Visualization section",
    ["Model summary", "Augmentation preview"],
    horizontal=True,
    key="viz_section_mode",
)

if "viz_model_dataset" not in st.session_state:
    st.session_state["viz_model_dataset"] = "cifar10"
if "viz_ds_select" not in st.session_state:
    st.session_state["viz_ds_select"] = "cifar10"
if "viz_aug_ds" not in st.session_state:
    st.session_state["viz_aug_ds"] = "cifar10"

if viz_mode == "Model summary":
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

elif viz_mode == "Augmentation preview":
    st.caption("Dataset preset editor + known/unknown sample visualization.")
    ds_viz = st.selectbox("Dataset", options=ALL_VIZ_DATASETS, key="viz_ds_select")
    num_classes_total = (
        200
        if ds_viz == "tiny-imagenet"
        else (100 if ds_viz == "cifar100" else (110 if ds_viz == "cifar10-100" else 10))
    )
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

    apply_col, save_col, del_col = st.columns(3)
    with apply_col:
        metric_choice = st.selectbox(
            "Similarity metric",
            options=["combined", "penultimate", "logit"],
            index=0,
            key=f"viz_similarity_metric_{ds_viz}",
            help="Metric used to source variant1 (easy) and variant2 (hard) preset mappings.",
        )
        if st.button("Set based on similarity", key=f"viz_apply_similarity_{ds_viz}", help="Apply variant1/variant2 class mappings from similarity ranking outputs."):
            metric_name, ranking_block, ranking_path = _load_similarity_rankings_for_dataset(
                ds_viz,
                metric_preference=[metric_choice, "combined", "penultimate", "logit"],
            )
            if ranking_block is None:
                st.warning(
                    "No similarity ranking file found for this dataset. "
                    "Run `test_similarity.py` (or build consensus) first."
                )
            else:
                suggested = _preset_mapping_from_similarity_rankings(ranking_block)
                allowed_tokens = set(grouped_known_tokens_for_dataset(ds_viz)) if grouped_known_tokens_for_dataset is not None else set()
                applied = 0
                cfg_data.setdefault(ds_viz, {})
                for count_folder, by_variant in suggested.items():
                    if not isinstance(by_variant, dict):
                        continue
                    for variant, classes in by_variant.items():
                        token = f"{count_folder}/{variant}"
                        if allowed_tokens and token not in allowed_tokens:
                            continue
                        cfg_data.setdefault(ds_viz, {}).setdefault(count_folder, {})[variant] = [int(x) for x in classes]
                        applied += 1
                if applied == 0:
                    st.warning("Similarity file was found, but no compatible grouped presets were available to apply.")
                else:
                    _save_known_class_config(cfg_data)
                    _refresh_grouped_known_layouts_runtime()
                    st.success(
                        f"Applied {applied} preset mapping(s) from similarity rankings "
                        f"(metric: {metric_name}, source: {ranking_path})."
                    )
                    st.rerun()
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
        "cifar10-100": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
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
            st.markdown("**Sample images â€” known classes**")
            cols_per_row = 4
            for start in range(0, len(imgs_known), cols_per_row):
                row = st.columns(cols_per_row)
                for j, col in enumerate(row):
                    if start + j < len(imgs_known):
                        arr, lbl = imgs_known[start + j]
                        col.image(arr, caption=f"Class {lbl}", use_container_width=True)
            st.markdown("**Sample images â€” unknown classes**")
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
        "cifar10-100": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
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


def _viz_white_panel_like_tensor(t_chw):
    """Match spatial size of normalized tensor [C,H,W]; white RGB for st.image."""
    _, h, w = t_chw.shape
    return np.ones((int(h), int(w), 3), dtype=np.float32)


# --- Removed: MLS / on-the-fly negative preview (not sampled from the `.pt` bank).
# Dashboard augmentation preview uses `_viz_negatives_from_openmix_bank_tensor` (CPU bank, row gather only).
# def _viz_apply_legacy_negative(x_1chw, mode, perm_path, grid_size):
#     """x_1chw: [1,C,H,W] normalized batch slice. MLS-style: shuffle, smoothshuffle, cutpaste, â€¦"""
#     try:
#         from Baselines.custom_negatives import cut, rot, blur, paint
#         from Baselines.custom_negatives import generate_shuffled_tensors, smooth_patch_edges, generate_permutations
#     except ImportError:
#         from custom_negatives import cut, rot, blur, paint
#         from custom_negatives import generate_shuffled_tensors, smooth_patch_edges, generate_permutations
#     if mode in ("shuffle", "smoothshuffle") and not perm_path.exists():
#         generate_permutations(grid_size=grid_size, num_permutations=100, save_path=str(perm_path))
#     if mode == "cutpaste":
#         return cut(x_1chw)
#     if mode == "rot":
#         return rot(x_1chw)
#     if mode == "blur":
#         return blur(x_1chw)
#     if mode == "shuffle":
#         out, _ = generate_shuffled_tensors(x_1chw, grid_size=grid_size, path=str(perm_path))
#         return out
#     if mode == "smoothshuffle":
#         out, _ = generate_shuffled_tensors(x_1chw, grid_size=grid_size, path=str(perm_path))
#         return smooth_patch_edges(out, grid_size=grid_size, blur_kernel_size=5)
#     if mode == "paint":
#         return paint(x_1chw)
#     return x_1chw


def _viz_parse_known_classes_csv(s: str):
    """Comma-separated class ids; order preserved (must match training / bank filename)."""
    s = (s or "").strip()
    if not s:
        return [0, 1, 2, 3, 4]
    return [int(p.strip()) for p in s.split(",") if p.strip()]


def _viz_openmix_bank_dataset_stem(dataset: str) -> str:
    """Hybrid ``cifar10-100`` training uses the CIFAR-10 full-train OpenMix bank."""
    d = str(dataset).lower()
    return "cifar10" if d == "cifar10-100" else str(dataset)


def _viz_resolve_openmix_bank_path(dataset: str, gc: int, nv: int, datadir: Path, override: str) -> Path:
    """Default path: one full-train bank per dataset (global row index = full training index)."""
    if (override or "").strip():
        return Path(override.strip())
    root = datadir / "openmix_neg_banks"
    stem = f"{_viz_openmix_bank_dataset_stem(dataset)}_fulltrain_gc{int(gc)}_nv{int(nv)}"
    p6, p3 = root / f"{stem}_a6.pt", root / f"{stem}.pt"
    if p6.is_file():
        return p6
    if p3.is_file():
        return p3
    return p6


def _viz_discover_openmix_bank_paths(dataset: str, datadir: Path) -> list[Path]:
    root = datadir / "openmix_neg_banks"
    if not root.is_dir():
        return []
    ds = _viz_openmix_bank_dataset_stem(dataset)
    return sorted(p for p in root.glob(f"{ds}_fulltrain_gc*_nv*.pt") if p.is_file())


def _viz_parse_openmix_bank_filename(path: Path):
    """
    Parse `{dataset}_fulltrain_gc{gc}_nv{nv}[_a6].pt`.
    Returns (dataset, gc, nv) or None.
    """
    stem = path.stem
    if stem.endswith("_a6"):
        stem = stem[: -len("_a6")]
    m = re.match(r"^([a-zA-Z0-9-]+)_fulltrain_gc(\d+)_nv(\d+)$", stem)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def _viz_torch_load_bank(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _viz_load_openmix_bank_tensor(st_session_state, bank_path: Path, force_reload: bool):
    """Cache full bank on CPU in session_state to avoid reloading large .pt every rerun."""
    key_t = "viz_openmix_bank_tensor"
    key_p = "viz_openmix_bank_tensor_path"
    path_s = str(bank_path.resolve())
    if force_reload:
        st_session_state.pop(key_t, None)
        st_session_state.pop(key_p, None)
    if st_session_state.get(key_p) != path_s or st_session_state.get(key_t) is None:
        if not bank_path.is_file():
            return None, f"Bank file not found: {bank_path}"
        payload = _viz_torch_load_bank(bank_path)
        b = payload.get("bank") if isinstance(payload, dict) else None
        if b is None or not torch.is_tensor(b):
            return None, "Invalid bank payload (missing tensor 'bank')."
        if b.dim() != 6:
            return None, f"Expected 6D bank [N,A,V,C,H,W], got dim {b.dim()} shape {tuple(b.shape)}."
        na = int(b.size(1))
        if na not in (3, 6):
            return None, f"Bank dim A must be 3 (legacy) or 6 (full); got A={na}."
        st_session_state[key_t] = b.cpu()
        st_session_state[key_p] = path_s
    return st_session_state[key_t], None


def _viz_negatives_from_openmix_bank_tensor(
    sample_idx: torch.Tensor, bank: torch.Tensor, mode: str, random_aug_indices=None
):
    """
    Same indexing as training `build_custom_openmix_batch_from_bank`.
    random_aug_indices: subset of [0..A-1] used only for mode == bank_random (matches --openmix_bank_active_augs).

    Expects ``bank`` on **CPU** (session cache); only ``B`` rows are gathered (same memory pattern as training).
    """
    if bank.dim() != 6:
        return None, "Bank must be 6D [N,A,V,C,H,W]."
    if not bank.is_cpu:
        return (
            None,
            "Preview requires the OpenMix bank on CPU (reload the bank file). CUDA-resident full banks are not supported.",
        )
    B = int(sample_idx.numel())
    if B == 0:
        return bank.new_empty(0, *bank.shape[-3:]), None
    idx = sample_idx.detach().long().view(-1).cpu()
    N, n_aug, V = int(bank.size(0)), int(bank.size(1)), int(bank.size(2))
    if idx.min().item() < 0 or idx.max().item() >= N:
        return (
            None,
            f"Sample indices out of range for bank (N={N}): min={idx.min().item()} max={idx.max().item()}. "
            "Check known classes order matches the bank file.",
        )

    def _check_aug(a: int):
        if a >= n_aug:
            return (
                f"This bank has A={n_aug} augmentation types; need slot {a} (full `_a6.pt`). Rebuild the bank."
            )
        return None

    if mode == "bank_random":
        pool = list(random_aug_indices) if random_aug_indices is not None else list(range(n_aug))
        pool = sorted({int(p) for p in pool if 0 <= int(p) < n_aug})
        if not pool:
            return None, "Random bank pool is empty (select pills in **Random bank mix** / match bank depth)."
        pool_t = torch.tensor(pool, dtype=torch.long)
        pos = torch.randint(0, pool_t.numel(), (B,))
        aug_i = pool_t[pos]
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_openmixup":
        err = _check_aug(0)
        if err:
            return None, err
        aug_i = torch.zeros(B, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_opencutout":
        err = _check_aug(1)
        if err:
            return None, err
        aug_i = torch.ones(B, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_opencutmix":
        err = _check_aug(2)
        if err:
            return None, err
        aug_i = torch.full((B,), 2, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_shuffle":
        err = _check_aug(3)
        if err:
            return None, err
        aug_i = torch.full((B,), 3, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    else:
        return None, f"Unknown bank negative mode: {mode}"
    return bank[idx, aug_i, ver_i], None


if viz_mode == "Augmentation preview":
    BANK_NEG_VIZ_MODES = frozenset(
        {
            "bank_random",
            "bank_openmixup",
            "bank_opencutout",
            "bank_opencutmix",
            "bank_shuffle",
        }
    )
    
    # Dropdown labels for augmentation preview (keys must match BANK_NEG_VIZ_MODES exactly â€” no on-the-fly MLS keys).
    _BANK_NEG_VIZ_LABELS = {
        "bank_random": "Random (pool from **Random bank mix** tab Ã— version)",
        "bank_openmixup": "OpenMixup (bank slot 0)",
        "bank_opencutout": "OpenCutout (bank slot 1)",
        "bank_opencutmix": "OpenCutmix (bank slot 2)",
        "bank_shuffle": "Shuffle (bank slot 3)",
    }
    assert set(_BANK_NEG_VIZ_LABELS) == BANK_NEG_VIZ_MODES
    
    if viz_mode == "Augmentation preview":
        # The rest of the augmentation preview remains inside the selected branch.
        st.caption(
            "**Augmentation preview** â€” each row: **Original | Positive | Negative** (same sample per row; train order is deterministic). "
            "Negative column uses the **full-train** bank under `data/openmix_neg_banks/` (`<dataset>_fulltrain_gc*_nv*_a6.pt`), "
            "loaded on **CPU** for preview; only the previewed rows are read (same idea as training: no whole bank on GPU). "
            "Rows are indexed by **global** training index; pick **Known classes** for which images to preview. "
            "White panels mark a view that does not apply for that tab."
        )
        cache_col, clear_col = st.columns([3, 1])
        with cache_col:
            keep_viz_bank_cached = st.checkbox(
                "Keep OpenMix bank cached after preview",
                value=False,
                key="viz_keep_openmix_bank_cached",
                help=(
                    "Off by default to avoid Streamlit holding a 15-35 GB bank while training queues run. "
                    "Turn on only when you are repeatedly previewing and not memory constrained."
                ),
            )
            vm = psutil.virtual_memory()
            if _queue_runner_active() and vm.available < 32 * 1024**3:
                st.warning(
                    f"Queue is running and available RAM is {_format_gb(vm.available)}. "
                    "Bank preview may compete with training memory; clear cached tensors if a bank job is about to start."
                )
        skip_viz_bank_load = False
        with clear_col:
            if st.button("Clear preview memory", key="viz_clear_bank_cache"):
                did_clear = _clear_viz_bank_cache()
                skip_viz_bank_load = True
                st.success("Cleared preview tensors." if did_clear else "No preview tensor was cached.")
        n_aug_show = st.number_input(
            "Number of samples",
            min_value=1,
            max_value=5000,
            value=4,
            step=1,
            key="viz_n_aug",
            help="First N samples from the known-class train loader (deterministic order).",
        )
        ds_aug = st.selectbox("Dataset", options=ALL_VIZ_DATASETS, key="viz_aug_ds")
        datadir_path = PROJECT_ROOT / "data"
        datadir = str(datadir_path)
        image_size = 28 if ds_aug in ("mnist", "fashion-mnist") else 32
    
        _kc_csv = st.text_input(
            "Known classes for preview (comma-separated)",
            value="0,1,2,3,4",
            key="viz_aug_known_csv",
            help="Which classes to draw from the train loader; bank negatives use the same **global** train index for each image.",
        )
        try:
            known_classes = _viz_parse_known_classes_csv(_kc_csv)
        except ValueError:
            known_classes = [0, 1, 2, 3, 4]
            st.warning("Invalid known-classes field; using `[0,1,2,3,4]`.")
    
        _bank_candidates = _viz_discover_openmix_bank_paths(ds_aug, datadir_path)
        _bank_pick_key = "viz_aug_bank_pick_path"
        if _bank_candidates:
            _opt_paths = [str(p.resolve()) for p in _bank_candidates]
            if st.session_state.get(_bank_pick_key) not in _opt_paths:
                st.session_state[_bank_pick_key] = _opt_paths[0]
    
            def _bank_pick_label(path_str: str):
                p = Path(path_str)
                parsed = _viz_parse_openmix_bank_filename(p)
                if parsed and parsed[0] == ds_aug:
                    _ds, gc, nv = parsed
                    return f"{p.name}  â€”  gc={gc}, nv={nv} (full-train bank)"
                return p.name
    
            _picked = st.selectbox(
                "OpenMix bank file",
                options=_opt_paths,
                format_func=_bank_pick_label,
                key=_bank_pick_key,
                help="Full training set bank; batch indices are **global** train positions into this file.",
            )
            aug_viz_bank_path = Path(_picked)
        else:
            st.warning(
                f"No full-train `.pt` banks found under `{datadir_path / 'openmix_neg_banks'}` for **{ds_aug}**. "
                "Run `python precompute_openmix_banks.py` or train with `openmix_bank`, or set a path below."
            )
            _manual_bank = st.text_input(
                "Path to bank `.pt` (if not in default folder)",
                value="",
                key="viz_aug_bank_manual_path",
            ).strip()
            if _manual_bank:
                aug_viz_bank_path = Path(_manual_bank)
            else:
                aug_viz_bank_path = _viz_resolve_openmix_bank_path(ds_aug, 32, 5, datadir_path, "")
    
        aug_subtabs = st.tabs(["Basic", "Positive", "Negative", "Combined"])
    
        try:
            from dataloader import get_osr_centralized_loaders
        except Exception:
            get_osr_centralized_loaders = None
        if get_osr_centralized_loaders is None:
            st.error("Could not import dataloader.")
        else:
            from torch.utils.data import DataLoader
    
            _neg_key = "viz_neg_col_mode_v2"
            if st.session_state.get(_neg_key) not in BANK_NEG_VIZ_MODES:
                st.session_state[_neg_key] = "bank_random"
            neg_viz_mode = st.session_state.get(_neg_key, "bank_random")
            train_bs = max(int(n_aug_show), 32)
            train_loader_no_aug, _, _ = get_osr_centralized_loaders(
                ds_aug,
                datadir,
                known_classes=known_classes,
                train_bs=train_bs,
                test_bs=256,
                drop_last=False,
                positive_aug=None,
                args=None,
                return_train_sample_index=True,
            )
            train_loader_no_aug = DataLoader(
                train_loader_no_aug.dataset,
                batch_size=train_bs,
                shuffle=False,
                drop_last=False,
            )
            batch = next(iter(train_loader_no_aug))
            X_no_aug, y_batch, sample_idx_batch = batch[0], batch[1], batch[2]
            X_no_aug = X_no_aug[: int(n_aug_show)].clone()
            if X_no_aug.dim() == 3:
                X_no_aug = X_no_aug.unsqueeze(0).expand(int(n_aug_show), -1, -1, -1)[: int(n_aug_show)]
            y_batch = y_batch[: X_no_aug.size(0)]
            sample_idx_batch = sample_idx_batch[: X_no_aug.size(0)].clone()
            B = X_no_aug.size(0)
    
            X_orig_ra = X_pos_ra = None
            try:
                from PIL import Image
                try:
                    from Baselines.goodclosedset import get_transform
                except ImportError:
                    from goodclosedset import get_transform
                from dataloader import (
                    CIFAR10_truncated,
                    CIFAR100_truncated,
                    MNIST_truncated,
                    FashionMNIST_truncated,
                    SVHN_custom,
                    load_cifar10_data,
                    load_cifar100_data,
                    load_mnist_data,
                    load_fashion_mnist_data,
                    load_svhn_data,
                )
                import numpy as _np
    
                class _Args:
                    dataset = None
    
                _args = _Args()
                _args.dataset = ds_aug
                _ds_ra = "cifar10" if ds_aug == "cifar10-100" else ds_aug
                transform_train, transform_test = get_transform(
                    "rand-augment", image_size=image_size, args=_args, dataset=_ds_ra
                )
                if transform_train is not None and transform_test is not None:
                    if ds_aug in ("cifar10", "cifar10-100"):
                        _, y_train, _, _, _, _ = load_cifar10_data(datadir)
                    elif ds_aug == "cifar100":
                        _, y_train, _, _ = load_cifar100_data(datadir)
                    elif ds_aug == "mnist":
                        _, y_train, _, _ = load_mnist_data(datadir)
                    elif ds_aug == "fashion-mnist":
                        _, y_train, _, _, _, _ = load_fashion_mnist_data(datadir)
                    elif ds_aug == "svhn":
                        _, y_train, _, _ = load_svhn_data(datadir)
                    else:
                        y_train = _np.array([])
                    y_train = _np.asarray(y_train)
                    train_idxs = _np.where(_np.isin(y_train, list(known_classes)))[0]
                    raw_ds = None
                    if len(train_idxs) > 0:
                        if ds_aug in ("cifar10", "cifar10-100"):
                            raw_ds = CIFAR10_truncated(
                                datadir, dataidxs=train_idxs, train=True, transform=None, download=False
                            )
                        elif ds_aug == "cifar100":
                            raw_ds = CIFAR100_truncated(
                                datadir, dataidxs=train_idxs, train=True, transform=None, download=False
                            )
                        elif ds_aug == "mnist":
                            raw_ds = MNIST_truncated(
                                datadir, dataidxs=train_idxs, train=True, transform=None, download=False
                            )
                        elif ds_aug == "fashion-mnist":
                            raw_ds = FashionMNIST_truncated(
                                datadir, dataidxs=train_idxs, train=True, transform=None, download=False
                            )
                        elif ds_aug == "svhn":
                            raw_ds = SVHN_custom(datadir, dataidxs=train_idxs, train=True, transform=None)
                    if raw_ds is not None and len(raw_ds) > 0:
                        o_list, p_list = [], []
                        for idx in range(min(B, len(raw_ds))):
                            img, _ = raw_ds[idx]
                            if isinstance(img, _np.ndarray):
                                img = Image.fromarray(
                                    img.astype("uint8"), mode="L" if img.ndim == 2 else "RGB"
                                )
                            elif hasattr(img, "numpy"):
                                img = Image.fromarray(img.numpy().astype("uint8"), mode="L")
                            elif not isinstance(img, Image.Image):
                                img = Image.fromarray(_np.asarray(img))
                            o_list.append(transform_test(img))
                            p_list.append(transform_train(img))
                        X_orig_ra = torch.stack(o_list)
                        X_pos_ra = torch.stack(p_list)
            except Exception:
                X_orig_ra = X_pos_ra = None
    
            bank_tensor = None
            bank_err = None
            # Preview negatives are always bank-sampled (neg_viz_mode âˆˆ BANK_NEG_VIZ_MODES).
            bank_path = aug_viz_bank_path
            if skip_viz_bank_load:
                bank_err = "Preview bank load skipped after clearing memory. Rerun or change a control to preview again."
            else:
                if not keep_viz_bank_cached:
                    _clear_viz_bank_cache()
                bank_tensor, bank_err = _viz_load_openmix_bank_tensor(st.session_state, bank_path, False)
            if bank_err:
                st.error(bank_err)
            elif bank_tensor is not None:
                st.caption(
                    f"Using bank: `{bank_path}` â€” shape `{tuple(bank_tensor.shape)}` on **CPU** "
                    f"(indices = train subset order, same as `openmix_bank` training; per-batch rows only)."
                )
    
            try:
                from Baselines.openmix_train import OPENMIX_BANK_AUG_NAMES as _BANK_AUG_NAMES
            except ImportError:
                from openmix_train import OPENMIX_BANK_AUG_NAMES as _BANK_AUG_NAMES
    
            _pool_key = "viz_bank_random_pool_indices"
            _draft_key = "viz_bank_neg_pool_draft"
            _names = list(_BANK_AUG_NAMES)
            _blocked_aug_names = {
                "smoothshuffle",
                "smooth shuffle",
                "cutpaste",
                "cut paste",
            }
            _allowed_aug_indices = [
                i for i, n in enumerate(_names) if str(n).strip().lower() not in _blocked_aug_names
            ]
            _allowed_aug_names = [_names[i] for i in _allowed_aug_indices]
            _neg_cfg = _load_neg_preview_config()
            _neg_cfg_ds = _neg_cfg.get(ds_aug, {}) if isinstance(_neg_cfg, dict) else {}
            _saved_pool = _neg_cfg_ds.get("random_pool_indices", None) if isinstance(_neg_cfg_ds, dict) else None
            if _pool_key not in st.session_state:
                if isinstance(_saved_pool, list):
                    _saved = sorted(
                        {
                            int(x)
                            for x in _saved_pool
                            if str(x).lstrip("-").isdigit() and int(x) in _allowed_aug_indices
                        }
                    )
                    st.session_state[_pool_key] = _saved if _saved else list(_allowed_aug_indices)
                else:
                    st.session_state[_pool_key] = list(_allowed_aug_indices)
            if _draft_key not in st.session_state:
                st.session_state[_draft_key] = [
                    _names[i]
                    for i in sorted(st.session_state[_pool_key])
                    if 0 <= i < len(_names) and i in _allowed_aug_indices
                ]
    
            def _effective_random_pool():
                raw = st.session_state.get(_pool_key) or []
                raw = [int(x) for x in raw if int(x) in _allowed_aug_indices]
                if bank_tensor is None:
                    return [int(x) for x in raw if 0 <= int(x) < len(_BANK_AUG_NAMES)]
                n_a = int(bank_tensor.size(1))
                return sorted({int(x) for x in raw if 0 <= int(x) < n_a})
    
            def _build_X_neg_bank():
                """Sample negatives from the OpenMix `.pt` bank tensor only."""
                if bank_tensor is None:
                    return None
                if X_no_aug.size(1) != 3:
                    st.warning("Bank expects **3-channel** tensors (e.g. MNIST after grayscaleâ†’3ch).")
                    return None
                pool_arg = _effective_random_pool() if neg_viz_mode == "bank_random" else None
                neg_t, err = _viz_negatives_from_openmix_bank_tensor(
                    sample_idx_batch.cpu(),
                    bank_tensor,
                    neg_viz_mode,
                    random_aug_indices=pool_arg,
                )
                if err:
                    st.error(err)
                    return None
                return neg_t
    
            X_neg_col = _build_X_neg_bank()
            X_neg_combined = X_neg_col
    
            def _row_three(x0, cap0, x1, cap1, x2, cap2):
                n0 = x0.size(0)
                for i in range(n0):
                    w0 = _viz_white_panel_like_tensor(x0[i])
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.image(_aug_to_display(x0[i], ds_aug), caption=f"{cap0} {i+1}", use_container_width=True)
                    with c2:
                        if x1 is None or i >= x1.size(0):
                            st.image(w0, caption=f"{cap1} {i+1}", use_container_width=True)
                        else:
                            st.image(_aug_to_display(x1[i], ds_aug), caption=f"{cap1} {i+1}", use_container_width=True)
                    with c3:
                        if x2 is None or i >= x2.size(0):
                            st.image(w0, caption=f"{cap2} {i+1}", use_container_width=True)
                        else:
                            st.image(_aug_to_display(x2[i], ds_aug), caption=f"{cap2} {i+1}", use_container_width=True)
    
            with aug_subtabs[0]:
                st.caption("**Basic** â€” normalized training tensor only (no extra augmentations).")
                _row_three(X_no_aug, "Original", None, "Positive (n/a)", None, "Negative (n/a)")
    
            with aug_subtabs[1]:
                st.caption("**Positive** â€” RandAugment on raw known-class crops (when available).")
                if X_pos_ra is None:
                    st.info("RandAugment path unavailable for this dataset; positive column is white.")
                _row_three(X_no_aug, "Original", X_pos_ra, "RandAugment", None, "Negative (n/a)")
    
            with aug_subtabs[2]:
                _committed = sorted(
                    int(x)
                    for x in st.session_state.get(_pool_key, list(_allowed_aug_indices))
                    if int(x) in _allowed_aug_indices
                )
                _applied_parts = [f"{_names[i]} (slot {i})" for i in _committed if 0 <= i < len(_names)]
                st.info(
                    "**Random-bank pool (applied for Negative method):** "
                    + (", ".join(_applied_parts) if _applied_parts else "âˆ…")
                    + f"  â€”  `--openmix_bank_active_augs` style indices: `{','.join(str(i) for i in _committed) or ''}`"
                )
    
                st.warning(
                    "This control changes the **preview only** for now. It does **not** reconfigure the actual "
                    "**Negative** / **Combined** training algorithm from the dashboard."
                )
    
                _neg_opts = list(_BANK_NEG_VIZ_LABELS.keys())
                st.selectbox(
                    "Negative type (bank `.pt` only)",
                    options=_neg_opts,
                    format_func=lambda m: _BANK_NEG_VIZ_LABELS.get(m, m),
                    key="viz_neg_col_mode_v2",
                )
                st.caption(
                    "All options sample negatives from the **`.pt` bank** under `data/openmix_neg_banks/` "
                    "(bank tensor cached on **CPU**; only the displayed rows are read)."
                )
                neg_view_tabs = st.tabs(["Preview", "Random bank mix"])
                with neg_view_tabs[0]:
                    st.caption("**Negative preview** â€” bank files: `â€¦_a6.pt` (6 slots) or legacy `â€¦.pt` (3 slots).")
                    _row_three(
                        X_no_aug,
                        "Original",
                        None,
                        "Positive (n/a)",
                        X_neg_col,
                        neg_viz_mode.replace("_", " "),
                    )
                with neg_view_tabs[1]:
                    st.caption(
                        "Same **multi-select pills** pattern as the sidebar (Streamlit `st.pills` when available). "
                        "Selection is a **draft** until **Confirm change**."
                    )
                    st.caption(
                        "Confirming this updates the **preview pool only**. Actual training still follows the "
                        "configured algorithm/defaults, not this preview control."
                    )
                    eff = _effective_random_pool()
                    if bank_tensor is not None:
                        st.caption(
                            f"Intersected with this bank file (A={int(bank_tensor.size(1))}): indices `{eff or 'âˆ…'}`"
                        )
                    else:
                        st.caption("No bank loaded â€” intersected pool cannot be computed.")
    
                    _home_clamp_multi_pills_ordered(_draft_key, _allowed_aug_names, list(_allowed_aug_names))
                    if _HAS_ST_PILLS:
                        st.pills(
                            "Select augmentations (draft)",
                            options=_allowed_aug_names,
                            selection_mode="multi",
                            key=_draft_key,
                        )
                    else:
                        st.write("**Select augmentations (draft)**")
                        _dc = st.columns(3)
                        _draft_set = set(st.session_state.get(_draft_key, _allowed_aug_names))
                        for _idx, _nm in enumerate(_allowed_aug_names):
                            with _dc[_idx % 3]:
                                _sel = _nm in _draft_set
                                if st.button(
                                    _nm,
                                    key=f"viz_bank_draft_btn_{_idx}",
                                    type="primary" if _sel else "secondary",
                                ):
                                    _ds = set(st.session_state.get(_draft_key, list(_allowed_aug_names)))
                                    if _nm in _ds:
                                        _ds.discard(_nm)
                                    else:
                                        _ds.add(_nm)
                                    st.session_state[_draft_key] = [n for n in _allowed_aug_names if n in _ds]
                                    st.rerun()
    
                    _b1, _b2 = st.columns(2)
                    with _b1:
                        if st.button("Confirm change", type="primary", key="viz_bank_neg_confirm"):
                            _draft = list(st.session_state.get(_draft_key, []))
                            if not _draft:
                                st.warning("Select at least one augmentation.")
                            else:
                                st.session_state[_pool_key] = sorted(
                                    {_names.index(x) for x in _draft if x in _allowed_aug_names}
                                )
                                _persist = _load_neg_preview_config()
                                if not isinstance(_persist, dict):
                                    _persist = {}
                                _persist.setdefault(ds_aug, {})["random_pool_indices"] = list(
                                    st.session_state[_pool_key]
                                )
                                _save_neg_preview_config(_persist)
                                st.success("Applied â€” random-bank preview uses this pool.")
                                st.rerun()
                    with _b2:
                        if st.button("Reset draft to applied", key="viz_bank_neg_reset_draft"):
                            _ci = st.session_state.get(_pool_key, list(_allowed_aug_indices))
                            st.session_state[_draft_key] = [
                                _names[i]
                                for i in sorted(_ci)
                                if 0 <= i < len(_names) and i in _allowed_aug_indices
                            ]
                            st.rerun()
    
                    if neg_viz_mode == "bank_random" and not eff:
                        st.warning(
                            "Applied pool is empty for this bank depth â€” **Random** negatives will fail until you "
                            "**Confirm** a non-empty selection that fits the loaded file."
                        )
    
            with aug_subtabs[3]:
                st.caption(
                    "**Combined** â€” RandAugment middle column; **bank** negatives use the same precomputed bank as the **Negative** tab (clean-batch indexing, same as training)."
                )
                if X_pos_ra is None:
                    st.info("RandAugment unavailable; middle column is white.")
                x_left = X_orig_ra if X_orig_ra is not None else X_no_aug
                xm = X_pos_ra
                xn = X_neg_combined
                nc = int(x_left.size(0))
                if xm is not None:
                    nc = min(nc, int(xm.size(0)))
                if xn is not None:
                    nc = min(nc, int(xn.size(0)))
                _row_three(
                    x_left[:nc],
                    "Original",
                    xm[:nc] if xm is not None else None,
                    "RandAugment",
                    xn[:nc] if xn is not None else None,
                    neg_viz_mode.replace("_", " "),
                )
    
            st.markdown("---")
            st.markdown("**Saved OpenMix grids** (`Baselines/sample_images/.../openmix/`)")
            sample_root = PROJECT_ROOT / "Baselines" / "sample_images"
            if not sample_root.exists():
                st.caption("No `Baselines/sample_images` yet â€” run training with **Save sample images**.")
            else:
                grids = sorted(sample_root.rglob("openmix/grid_original.png"))
                if not grids:
                    st.caption("No saved OpenMix grids found. Train with `--save_sample_images` and method `openmix`.")
                else:
                    rels = [str(p.parent.relative_to(sample_root)) for p in grids]
                    pick = st.selectbox("OpenMix run folder", rels, key="viz_openmix_saved_pick")
                    if pick:
                        folder = sample_root / pick
                        for gname in ("grid_original.png", "grid_openmixup.png"):
                            gp = folder / gname
                            if gp.is_file():
                                st.image(str(gp), caption=gname, use_container_width=True)
                        for sub in (
                            "original",
                            "openmixup",
                            "opencutout_unknown",
                            "opencutout_aux",
                            "opencutmix_unknown",
                            "opencutmix_aux",
                        ):
                            subp = folder / sub
                            if subp.is_dir() and any(subp.glob("*.png")):
                                with st.expander(sub, expanded=False):
                                    pngs = sorted(subp.glob("*.png"))[:16]
                                    cc = st.columns(4)
                                    for idx, png in enumerate(pngs):
                                        with cc[idx % 4]:
                                            st.image(str(png), caption=png.name, use_container_width=True)
    
            if not keep_viz_bank_cached:
                bank_tensor = None
                X_neg_col = None
                X_neg_combined = None
                _clear_viz_bank_cache()
