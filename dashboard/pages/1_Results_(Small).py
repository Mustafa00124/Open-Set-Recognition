"""
Results & Analytics page: tables from result_dir with a dedicated sidebar (filters only on this page).
"""
import importlib.util
import inspect
import json
import math
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import result_reader as rr
except ImportError:
    rr = None
try:
    import plotly.graph_objects as go
except ImportError:
    go = None
try:
    from dashboard import report_utils
except ImportError:
    report_utils = None
try:
    from dashboard import queue_actions
except ImportError:
    queue_actions = None
try:
    from dashboard import data as _dash_data
except ImportError:
    _dash_data = None
try:
    from experiments.known_layouts import resolve_known_classes_value as _resolve_known_classes
except ImportError:
    _resolve_known_classes = None
try:
    from experiments.workspaces import WORKSPACE_CONFIGS, normalize_result_dir, workspace_for_result_dir
except ImportError:
    WORKSPACE_CONFIGS = {
        "main_experiments": {
            "label": "Main Experiments",
            "result_dir": "results/main_experiments/small",
            "result_scan_dir": "results/main_experiments",
            "available_methods": ["Basic", "Positive", "Negative", "Combined"],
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
        },
        "ssl_ablation": {"label": "SSL Ablation", "result_dir": "results/ssl_ablation"},
    }

    def normalize_result_dir(path):
        if path == "results":
            return "results/main_experiments/small"
        if path == "ablation_results":
            return "results/negative_ablation/small"
        if path == "results/hp_ablation":
            return "results/hp_ablation/small"
        if path == "results/negative_ablation":
            return "results/negative_ablation/small"
        return path

    def workspace_for_result_dir(path):
        p = str(path).replace("\\", "/").rstrip("/").lower()
        if p.startswith("results/main_experiments"):
            return "main_experiments"
        if p.startswith("results/hp_ablation"):
            return "hp_ablation"
        if p.startswith("results/negative_ablation"):
            return "negative_ablation"
        if p.startswith("results/ssl_ablation"):
            return "ssl_ablation"
        for key, cfg in WORKSPACE_CONFIGS.items():
            if cfg["result_dir"].replace("\\", "/").rstrip("/").lower() == p:
                return key
        return "main_experiments"

import streamlit as st
import pandas as pd
import numpy as np

POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")
POSTHOC_SCORE_LABELS = {"mls": "MLS", "msp": "MSP", "energy": "Energy", "mds": "MDS"}
METHOD_DISPLAY_ORDER = list(SHARED_METHOD_DISPLAY_ORDER)


def _display_method_sort_key(method_label):
    return sort_key_for_order(method_label, METHOD_DISPLAY_ORDER)


def _qm_dialog_clear_state():
    st.session_state.pop("_qm_dialog_open", None)
    st.session_state.pop("_qm_dialog_data", None)


def _queue_missing_exp_dialog_decorator():
    try:
        if "on_dismiss" in inspect.signature(st.dialog).parameters:
            return st.dialog("Queue missing experiments", on_dismiss=_qm_dialog_clear_state)
    except (TypeError, ValueError, AttributeError):
        pass
    return st.dialog("Queue missing experiments")


def _qm_missing_entry_row_label(me, train_to_alias):
    """Sidebar-style method + epochs — one row per (method, dataset, epochs); avoids repeated method names looking like duplicates."""
    m = me.get("disk_method", "")
    m_disp = train_to_alias.get(m, m)
    ep = me.get("epochs")
    if ep is not None:
        return f"{m_disp} (ep {ep})"
    return str(m_disp)

from dashboard.analytics_common import (
    SMALL_DATASETS_FIXED,
    DATASET_DISPLAY_NAMES,
    METHOD_DISPLAY_ORDER as SHARED_METHOD_DISPLAY_ORDER,
    MODEL_DISPLAY_ORDER,
    canonical_epoch_for_dataset,
    SIDEBAR_HP_BATCH_SIZES,
    SIDEBAR_HP_EPOCHS_PRESETS,
    SIDEBAR_HP_LR_PRESETS,
    SIDEBAR_HP_MOMENTUM_SGD,
    SIDEBAR_HP_WEIGHT_DECAY,
    accent_value as _accent_value,
    format_lr_value as _format_lr_value,
    format_metric_value as _format_metric_value,
    format_run_cell_mean_std as _format_run_cell_mean_std,
    merge_float_hp_presets_with_discovered,
    merge_int_hp_presets_with_discovered,
    metric_direction_word as _metric_direction_word,
    metric_is_lower_better as _metric_is_lower_better,
    sort_metric_df as _sort_metric_df,
    sort_key_for_order,
    style_pvals as _style_pvals,
)


def _load_dashboard_insights():
    """Streamlit multipage runs can trigger KeyError on 'dashboard' for submodule import; load via importlib."""
    pkg_name = "dashboard"
    path = str(DASHBOARD_DIR)
    mod = sys.modules.get(pkg_name)
    if mod is None:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [path]
        pkg.__file__ = str(DASHBOARD_DIR / "__init__.py")
        sys.modules[pkg_name] = pkg
    elif not getattr(mod, "__path__", None):
        mod.__path__ = [path]
    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.insights",
        str(DASHBOARD_DIR / "insights.py"),
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load dashboard/insights.py")
    insights_mod = importlib.util.module_from_spec(spec)
    sys.modules[f"{pkg_name}.insights"] = insights_mod
    spec.loader.exec_module(insights_mod)
    return insights_mod


try:
    from dashboard import insights as _insights
except (ImportError, ModuleNotFoundError, KeyError, AttributeError):
    _insights = _load_dashboard_insights()

st.set_page_config(page_title="Results (Small) — OSR Dashboard", layout="wide", initial_sidebar_state="expanded")

_CUR_PAGE = "results_analytics"
_PREV_PAGE = st.session_state.get("_dashboard_last_page_id")
if _PREV_PAGE is not None and _PREV_PAGE != _CUR_PAGE:
    _qm_dialog_clear_state()
st.session_state["_dashboard_last_page_id"] = _CUR_PAGE

# Result directory + data (session state shared with main app)
if "res_result_dir" not in st.session_state:
    st.session_state["res_result_dir"] = "results/main_experiments/small"
st.session_state["res_result_dir"] = normalize_result_dir(st.session_state["res_result_dir"])
_ws_keys_rt = list(WORKSPACE_CONFIGS.keys())
if "res_workspace" not in st.session_state or st.session_state.get("res_workspace") not in _ws_keys_rt:
    st.session_state["res_workspace"] = workspace_for_result_dir(st.session_state["res_result_dir"])
    if st.session_state["res_workspace"] not in _ws_keys_rt:
        st.session_state["res_workspace"] = _ws_keys_rt[0]
st.session_state["res_result_dir"] = normalize_result_dir(
    WORKSPACE_CONFIGS[st.session_state["res_workspace"]]["result_dir"]
)
result_dir = st.session_state["res_result_dir"]
_ws_cfg = WORKSPACE_CONFIGS.get(st.session_state["res_workspace"], {})
_scan_rel = _ws_cfg.get("result_scan_dir")
result_path = PROJECT_ROOT / (_scan_rel if _scan_rel else result_dir)
data_raw = {}
configs = {}
if result_path.is_dir() and rr is not None:
    data_raw = rr.load_all_results(str(result_path.resolve()))
    configs = rr.discover_configs(data_raw) if data_raw else {}

ALL_MODELS_FIXED = list(MODEL_DISPLAY_ORDER)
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
MODEL_DISPLAY_TO_CANONICAL = {v: k for k, v in MODEL_DISPLAY_NAMES.items()}

# Reverse of main.normalize_model_name: on-disk / CLI folder names vs class names in ALL_MODELS_FIXED.
_CLI_MODEL_FOLDER_TO_CANONICAL = {
    "vgg11": "VGG11BN",
    "vgg13": "VGG13BN",
    "vgg16": "VGG16BN",
    "resnet18": "ResNet18Custom",
    "resnet34": "ResNet34Custom",
    "resnet50": "ResNet50Custom",
}


def _canonical_model_name(name):
    """Map result-path / CLI model folder names to ALL_MODELS_FIXED names (dedupes vgg16 vs VGG16BN)."""
    if name is None or name == "—":
        return name
    s = str(name).strip()
    if s in MODEL_DISPLAY_TO_CANONICAL:
        return MODEL_DISPLAY_TO_CANONICAL[s]
    if s in ALL_MODELS_FIXED:
        return s
    low = s.lower()
    if low in _CLI_MODEL_FOLDER_TO_CANONICAL:
        return _CLI_MODEL_FOLDER_TO_CANONICAL[low]
    for m in ALL_MODELS_FIXED:
        if m.lower() == low:
            return m
    return s


def _model_sort_key(name):
    return sort_key_for_order(_canonical_model_name(name), MODEL_DISPLAY_ORDER)


def _formatted_dim_sort_key(dim, label):
    if dim == "method":
        return _display_method_sort_key(label)
    if dim == "model":
        return _model_sort_key(label)
    return (0, str(label))


ALL_OPTS_FIXED = ["adamw", "sgd"]
_KNOWN_PRESET_ORDER = (
    [f"{k}_known/variant1" for k in range(1, 10)]
    + ["50_known/variant1", "100_known/variant1"]
    + [f"{k}_known/variant2" for k in range(1, 10)]
    + ["50_known/variant2", "100_known/variant2"]
)
ALL_KNOWN_FIXED = list(_KNOWN_PRESET_ORDER)


def _workspace_method_options(workspace_key, discovered_methods):
    ws_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    configured = list(ws_cfg.get("available_methods", []))
    # Match Home: method pills are exactly `available_methods` when the workspace defines them.
    # Do not append legacy disk labels (e.g. MLS, OpenMix) that map to the same runs as Basic/Positive/…
    if configured:
        return configured
    _, _, train_to_alias = _workspace_method_maps(workspace_key)
    rd_abs = str(PROJECT_ROOT / ws_cfg.get("result_dir", "results/main_experiments/small"))
    discovered_display = []
    for m in discovered_methods:
        canon = m
        if rr is not None and hasattr(rr, "_normalize_method_folder_for_layout"):
            canon = rr._normalize_method_folder_for_layout(m, rd_abs)
        label = train_to_alias.get(canon, train_to_alias.get(m, canon))
        discovered_display.append(label)
    seen = set()
    deduped = []
    for lbl in discovered_display:
        if lbl not in seen:
            seen.add(lbl)
            deduped.append(lbl)
    merged = configured + [x for x in deduped if x not in configured]
    return merged


def _workspace_method_maps(workspace_key):
    ws_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    alias_to_ablation = ws_cfg.get("method_alias_to_ablation", {}) or {}
    ablation_to_train = ws_cfg.get("ablation_to_train_method", {}) or {}
    train_to_alias = {}
    # Register primary sidebar names first so legacy aliases (MLS→pos, OpenMix→openmix, …) do not overwrite.
    for alias in ws_cfg.get("available_methods") or []:
        if alias not in alias_to_ablation:
            continue
        ablation = alias_to_ablation[alias]
        train = ablation_to_train.get(ablation, ablation)
        train_to_alias[train] = alias
        train_to_alias[ablation] = alias
    for alias, ablation in alias_to_ablation.items():
        train = ablation_to_train.get(ablation, ablation)
        if train not in train_to_alias:
            train_to_alias[train] = alias
        if ablation not in train_to_alias:
            train_to_alias[ablation] = alias
    return alias_to_ablation, ablation_to_train, train_to_alias


def _canonical_method_name(method_raw, workspace_key):
    """Normalize disk/CLI method labels so sidebar filters match saved run folders."""
    s = str(method_raw or "").strip()
    if not s:
        return s
    for suffix in ("_kplus1", "_kk", "_contrastive"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    if workspace_key == "negative_ablation":
        # Shuffle-based negative ablations persist the grid size in the method folder,
        # e.g. n_shuffle_2, n_pool4_co_sh_2, n_pool4_co_cm_mu_sh_2.
        if s.startswith("n_shuffle_"):
            tail = s[len("n_shuffle_") :]
            if tail.isdigit():
                return "n_shuffle"
        m = re.match(r"^(n_pool4_(?:co|cm|mu|sh)(?:_(?:co|cm|mu|sh))*)_(\d+)$", s)
        if m:
            return m.group(1)
    return s


def _method_matches_selection(method_raw, selected_method_filters, workspace_key):
    if not selected_method_filters:
        return False
    alias_to_ablation, ablation_to_train, _ = _workspace_method_maps(workspace_key)
    allowed = set()
    for m in selected_method_filters:
        allowed.add(m)
        ab = alias_to_ablation.get(m, m)
        allowed.add(ab)
        allowed.add(ablation_to_train.get(ab, ab))
    method_norm = _canonical_method_name(method_raw, workspace_key)
    allowed_norm = {_canonical_method_name(a, workspace_key) for a in allowed}
    return method_raw in allowed or method_norm in allowed or method_norm in allowed_norm


def _display_method(method_raw, workspace_key):
    _, _, train_to_alias = _workspace_method_maps(workspace_key)
    ws_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    rd_abs = str(PROJECT_ROOT / ws_cfg.get("result_dir", "results/main_experiments/small"))
    canon = method_raw
    if rr is not None and hasattr(rr, "_normalize_method_folder_for_layout"):
        canon = rr._normalize_method_folder_for_layout(method_raw, rd_abs)
    canon = _canonical_method_name(canon, workspace_key)
    return train_to_alias.get(canon, train_to_alias.get(method_raw, canon))


def _resolve_base_dir(result_dir, method, dataset, known_folder, model, optimizer, epochs, seed):
    result_path = Path(result_dir)
    known_folder_str = known_folder if isinstance(known_folder, str) else "Known_" + "_".join(str(c) for c in known_folder)
    sub = f"{dataset}/{known_folder_str}/{model}/{optimizer}/epochs_{epochs}"
    for path_method in [method, f"{method}_kplus1"]:
        base = result_path / path_method / sub
        model_weights_dir = base / "model_weights"
        model_path = model_weights_dir / f"model_seed_{seed}.pt"
        if model_path.exists():
            return base, path_method
        pattern = f"{dataset}/**/{known_folder_str}/{model}/{optimizer}/epochs_{epochs}/model_weights/model_seed_{seed}.pt"
        matches = sorted((result_path / path_method).glob(pattern))
        if matches:
            return matches[0].parent.parent, path_method
    return None, None


def _parse_saved_run_parts(rel_parts):
    rel = tuple(rel_parts)
    if len(rel) >= 2 and rel[0] in ("small", "large"):
        rel = rel[1:]
    if len(rel) < 7:
        return None
    epochs_idx = None
    for i, part in enumerate(rel):
        if str(part).startswith("epochs_"):
            epochs_idx = i
            break
    if epochs_idx is None or epochs_idx < 5:
        return None
    path_method = rel[0]
    dataset = rel[1]
    known_folder = "/".join(rel[2:epochs_idx - 2])
    model = rel[epochs_idx - 2]
    optimizer = rel[epochs_idx - 1]
    if not known_folder:
        return None
    return path_method, dataset, known_folder, model, optimizer, rel[epochs_idx]


def _list_saved_runs(result_dir):
    ws = workspace_for_result_dir(str(result_dir))
    cfg = WORKSPACE_CONFIGS.get(ws, {})
    scan_root = cfg.get("result_scan_dir")
    result_path = Path(scan_root) if scan_root else Path(result_dir)
    if not result_path.exists():
        return []
    runs = []
    for mw in result_path.rglob("model_weights"):
        if not mw.is_dir():
            continue
        epochs_dir = mw.parent
        parsed = _parse_saved_run_parts(epochs_dir.relative_to(result_path).parts)
        if parsed is None:
            continue
        path_method, dataset, known_folder, model, optimizer, epochs_folder = parsed
        if rr is not None and hasattr(rr, "_normalize_method_folder_for_layout"):
            path_method = rr._normalize_method_folder_for_layout(path_method, str(result_dir))
        try:
            epochs = int(str(epochs_folder).split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        seeds = []
        for f in mw.glob("model_seed_*.pt"):
            try:
                seeds.append(int(f.stem.replace("model_seed_", "")))
            except ValueError:
                pass
        if seeds:
            runs.append((path_method, dataset, known_folder, model, optimizer, epochs, sorted(seeds)))
    return runs


def _load_result_json(base_dir, seed):
    json_path = base_dir / "result_json" / f"results_seed_{seed}.json"
    if not json_path.exists():
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _latent_candidate_bases(path_method, dataset, known_folder, model, optimizer, epochs, seed):
    run_id = f"{model}_{optimizer}_epochs_{epochs}_seed_{seed}"
    return [
        PROJECT_ROOT / "latent_visualization" / path_method / dataset / known_folder / run_id,
        PROJECT_ROOT / "latent_visualization" / (path_method + "_kplus1") / dataset / known_folder / run_id,
    ]


def _resolve_latent_metrics_path(path_method, dataset, known_folder, model, optimizer, epochs, seed):
    for base in _latent_candidate_bases(path_method, dataset, known_folder, model, optimizer, epochs, seed):
        metrics_path = base / "metrics.json"
        if metrics_path.is_file():
            return metrics_path
    return None


def _resolve_circuit_analysis_path(path_method, dataset, known_folder, model, optimizer, epochs, seed):
    for base in _latent_candidate_bases(path_method, dataset, known_folder, model, optimizer, epochs, seed):
        circuit_path = base / "circuit_analysis.json"
        if circuit_path.is_file():
            return circuit_path
    return None


def _build_circuit_layer_df(result_dir, method_sel, dataset_sel, known_sel, model_opt_sel, epoch_sel, workspace_key):
    rows = []
    for path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seeds in _list_saved_runs(result_dir):
        if not _method_matches_selection(path_method, method_sel, workspace_key):
            continue
        if dataset_name not in dataset_sel or _canonical_known_preset_key(known_name) not in known_sel:
            continue
        if (_canonical_model_name(model_name), optimizer_name) not in model_opt_sel:
            continue
        if epoch_sel:
            ce = canonical_epoch_for_dataset(dataset_name)
            if ce not in epoch_sel or epochs_value != ce:
                continue
        for seed_value in seeds:
            cpath = _resolve_circuit_analysis_path(
                path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seed_value
            )
            if cpath is None:
                continue
            try:
                with open(cpath, "r", encoding="utf-8") as f:
                    cp = json.load(f)
            except Exception:
                continue
            layers = cp.get("layers", [])
            for lay in layers:
                rows.append(
                    {
                        "method": _display_method(path_method, workspace_key),
                        "dataset": dataset_name,
                        "known": known_name,
                        "known_count": _n_known_from_folder(known_name),
                        "model": _canonical_model_name(model_name),
                        "optimizer": optimizer_name,
                        "epochs": epochs_value,
                        "seed": seed_value,
                        "layer_index": lay.get("layer_index"),
                        "layer_name": lay.get("layer_name"),
                        "gate_dim": lay.get("gate_dim"),
                        "known_test_mean_similarity_to_dense": lay.get("known_test_mean_similarity_to_dense"),
                        "unknown_test_mean_similarity_to_dense": lay.get("unknown_test_mean_similarity_to_dense"),
                        "known_minus_unknown_mean_gap": lay.get("known_minus_unknown_mean_gap"),
                        "num_dense_clusters": lay.get("num_dense_clusters"),
                        "num_clusters": lay.get("num_clusters"),
                        "noise_points": lay.get("noise_points"),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _build_filtered_geometric_df(result_dir, method_sel, dataset_sel, known_sel, model_opt_sel, epoch_sel, workspace_key):
    rows = []
    metric_keys = list(_insights.INSIGHTS_CORE_METRIC_KEYS)
    for path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seeds in _list_saved_runs(result_dir):
        if not _method_matches_selection(path_method, method_sel, workspace_key):
            continue
        if dataset_name not in dataset_sel or _canonical_known_preset_key(known_name) not in known_sel:
            continue
        if (model_name, optimizer_name) not in model_opt_sel:
            continue
        if epoch_sel:
            ce = canonical_epoch_for_dataset(dataset_name)
            if ce not in epoch_sel or epochs_value != ce:
                continue
        for seed_value in seeds:
            base_dir, _ = _resolve_base_dir(
                result_dir, path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seed_value
            )
            metrics_path = None
            if base_dir is not None:
                candidate = base_dir / "geometric" / f"geometric_seed_{seed_value}.json"
                if candidate.is_file():
                    metrics_path = candidate
            if metrics_path is None:
                metrics_path = _resolve_latent_metrics_path(
                    path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seed_value
                )
            if metrics_path is None:
                continue
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    metrics_payload = json.load(f)
            except Exception:
                continue
            result_payload = _load_result_json(base_dir, seed_value) if base_dir is not None else None
            if not result_payload:
                continue
            row = {
                "method": _display_method(path_method, workspace_key),
                "dataset": dataset_name,
                "known": known_name,
                "known_count": _n_known_from_folder(known_name),
                "model": model_name,
                "optimizer": optimizer_name,
                "epochs": epochs_value,
                "seed": seed_value,
            }
            for metric_key in metric_keys:
                row[metric_key] = result_payload.get(metric_key)
            for space_name in ["penultimate", "logits", "dino", "dino_penultimate"]:
                space_payload = metrics_payload.get(space_name, {}) or {}
                for metric_key in _insights.GEOMETRY_METRIC_LABELS.keys():
                    row[f"{space_name}__{metric_key}"] = space_payload.get(metric_key)
            rows.append(row)
    return pd.DataFrame(rows)


def _hp_rows_for_saved_geometry_run(
    ana_data,
    path_method,
    dataset_name,
    known_name,
    model_name,
    optimizer_name,
    epochs_value,
    method_sel,
    dataset_sel,
    known_sel,
    model_opt_sel,
    epoch_sel,
    batch_sel,
    lr_sel,
    wd_sel,
    mom_sel,
    workspace_key,
):
    """
    Match result_reader aggregates to a disk run for HP columns (batch, lr, wd, momentum).
    Returns one or more (batch_size, cd_lr, weight_decay, momentum) tuples; if no match, a single row of Nones.
    """
    if not ana_data:
        return [(None, None, None, None)]
    seen = set()
    out = []
    model_disk = _canonical_model_name(model_name)
    for cfg_key, key_metrics in ana_data.items():
        model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
        if model is None:
            continue
        if (_canonical_model_name(model), optimizer) not in model_opt_sel:
            continue
        if int(epochs) != int(epochs_value):
            continue
        if batch_sel and batch_size not in batch_sel:
            continue
        if lr_sel and cd_lr not in lr_sel:
            continue
        if wd_sel and weight_decay not in wd_sel:
            continue
        if str(optimizer).lower() == "sgd" and mom_sel and momentum not in mom_sel:
            continue
        trip = (path_method, dataset_name, known_name)
        if trip not in key_metrics:
            continue
        if not _method_matches_selection(path_method, method_sel, workspace_key):
            continue
        if dataset_name not in dataset_sel:
            continue
        if _canonical_known_preset_key(known_name) not in known_sel:
            continue
        if epoch_sel:
            ce = canonical_epoch_for_dataset(dataset_name)
            if ce not in epoch_sel or int(epochs_value) != int(ce):
                continue
        tup = (batch_size, cd_lr, weight_decay, momentum)
        if tup not in seen:
            seen.add(tup)
            out.append(tup)
    if not out:
        return [(None, None, None, None)]
    return out


def _build_geometry_analytics_df(
    result_dir,
    ana_data,
    method_sel,
    dataset_sel,
    known_sel,
    model_opt_sel,
    epoch_sel,
    batch_sel,
    lr_sel,
    wd_sel,
    mom_sel,
    workspace_key,
):
    """
    Wide table: one row per (run, seed, HP match) with latent / classifier / circuit columns from geometric.json.
    """
    try:
        import geometric_analysis as lmu
    except ImportError:
        return None, "Could not import geometric_analysis."
    result_path = Path(result_dir)
    if not result_path.is_absolute():
        result_path = PROJECT_ROOT / result_dir
    rows = []
    for path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seeds in _list_saved_runs(str(result_path)):
        if not _method_matches_selection(path_method, method_sel, workspace_key):
            continue
        if dataset_name not in dataset_sel or _canonical_known_preset_key(known_name) not in known_sel:
            continue
        if (_canonical_model_name(model_name), optimizer_name) not in model_opt_sel:
            continue
        if epoch_sel:
            ce = canonical_epoch_for_dataset(dataset_name)
            if ce not in epoch_sel or epochs_value != ce:
                continue
        hp_rows = _hp_rows_for_saved_geometry_run(
            ana_data or {},
            path_method,
            dataset_name,
            known_name,
            model_name,
            optimizer_name,
            epochs_value,
            method_sel,
            dataset_sel,
            known_sel,
            model_opt_sel,
            epoch_sel,
            batch_sel,
            lr_sel,
            wd_sel,
            mom_sel,
            workspace_key,
        )
        for seed_value in seeds:
            base_dir, _ = _resolve_base_dir(
                result_dir, path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seed_value
            )
            geometric_path = None
            if base_dir is not None:
                candidate = base_dir / "geometric" / f"geometric_seed_{seed_value}.json"
                if candidate.is_file():
                    geometric_path = candidate
            metrics_path = geometric_path or _resolve_latent_metrics_path(
                path_method, dataset_name, known_name, model_name, optimizer_name, epochs_value, seed_value
            )
            if metrics_path is None:
                continue
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    metrics_payload = json.load(f)
            except Exception:
                continue
            flat = lmu.flatten_saved_geometry_metrics_for_row(metrics_payload)
            for batch_size, cd_lr, weight_decay, momentum in hp_rows:
                rows.append(
                    {
                        "method": _display_method(path_method, workspace_key),
                        "dataset": dataset_name,
                        "known": known_name,
                        "known_count": _n_known_from_folder(known_name),
                        "model": _canonical_model_name(model_name),
                        "optimizer": optimizer_name,
                        "epochs": epochs_value,
                        "seed": seed_value,
                        "batch_size": batch_size,
                        "cd_lr": cd_lr,
                        "weight_decay": weight_decay,
                        "momentum": momentum,
                        **flat,
                    }
                )
    if not rows:
        return pd.DataFrame(), None
    return pd.DataFrame(rows), None


def _canonical_known_preset_key(known_folder):
    """
    Grouped known-class layouts use paths like 5_known/variant1/Known_0_2_4_6_8; flat layouts use
    5_known/variant1. Collapse to the preset key (N_known/variantX) so one sidebar pill matches all
    on-disk variants and session keys stay consistent.
    """
    s = str(known_folder or "").replace("\\", "/").strip("/")
    if not s:
        return s
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2 and "_known" in parts[0] and str(parts[1]).startswith("variant"):
        return f"{parts[0]}/{parts[1]}"
    return s


def _canonical_known_preset_from_cfg(dataset, kc_csv):
    """Map stored known_classes CSV to sidebar preset key (e.g. 5_known/variant1); None if not a grouped preset."""
    try:
        parts = [int(x.strip()) for x in str(kc_csv or "").split(",") if x.strip()]
    except ValueError:
        return None
    if not parts:
        return None
    try:
        from experiments.known_layouts import get_grouped_known_layout

        dataset_layout = str(dataset or "").strip().lower().replace("_", "-")
        layout = get_grouped_known_layout(dataset_layout, parts)
    except Exception:
        layout = None
    if layout is None:
        return None
    cf, var = layout
    return _canonical_known_preset_key(f"{cf}/{var}")


_HAS_ST_PILLS = getattr(st, "pills", None) is not None


def _clamp_form_selection_list(form_key, options, legacy_prefix):
    """Keep st.pills session list aligned with current option set; seed from legacy booleans if missing."""
    opts = list(options)
    if not opts:
        return
    opt_set = set(opts)
    cur = st.session_state.get(form_key)
    if cur is None:
        st.session_state[form_key] = [o for o in opts if st.session_state.get(f"{legacy_prefix}{o}", True)]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [o for o in cur if o in opt_set]
    st.session_state[form_key] = filtered if filtered else list(opts)


def _sync_pills_form_to_legacy_pickers(snapshots):
    """After Apply, copy res_form_* multi-selects onto res_* boolean keys (rest of page unchanged)."""
    for form_key, legacy_prefix, all_options in snapshots:
        raw = st.session_state.get(form_key)
        if raw is None:
            continue
        sel = raw if isinstance(raw, list) else ([raw] if raw is not None else [])
        for opt in all_options:
            st.session_state[f"{legacy_prefix}{opt}"] = any(opt == x for x in sel)


def _filter_checkbox_grid(options, key_prefix, labels=None, cols=4):
    """Checkbox grid for use inside st.form (fallback when st.pills unavailable)."""
    labels = labels or {}
    if not options:
        return
    ncols = max(1, int(cols))
    rows = [options[i:i + ncols] for i in range(0, len(options), ncols)]
    for row in rows:
        c = st.columns(len(row))
        for i, opt in enumerate(row):
            key = f"{key_prefix}{opt}"
            st.session_state.setdefault(key, True)
            lbl = labels.get(opt, str(opt))
            c[i].checkbox(lbl, key=key)


def _pills_multi_row(label, options, form_key, legacy_prefix, labels_map=None):
    """Pill-style multi-select inside st.form (Streamlit >= 1.45)."""
    labels_map = labels_map or {}
    opts = list(options)
    if not opts:
        return
    _clamp_form_selection_list(form_key, opts, legacy_prefix)
    st.pills(
        label,
        options=opts,
        selection_mode="multi",
        key=form_key,
        format_func=lambda x: labels_map.get(x, str(x)),
    )


def _columns_order_canonical(by_known, kf_keys, dataset_sel, epoch_sel):
    """One (dataset, epoch) column per dataset using canonical_epoch_for_dataset (not combinatorial)."""
    datasets_in_preset = set()
    for k in kf_keys:
        for d, _e in by_known[k]:
            datasets_in_preset.add(d)
    pairs = []
    for d in sorted(datasets_in_preset):
        if d not in dataset_sel:
            continue
        ce = canonical_epoch_for_dataset(d)
        if epoch_sel and ce not in epoch_sel:
            continue
        pairs.append((d, ce))
    return pairs


def _epoch_sel_matches_canonical(dataset, epochs_run, epoch_sel):
    """Graphs / long-form rows: only the canonical epoch for that dataset when epoch_sel is set."""
    if not epoch_sel:
        return True
    ce = canonical_epoch_for_dataset(dataset)
    return ce in epoch_sel and int(epochs_run) == int(ce)


def _known_preset_label(token):
    """Display token like 5_known/variant1 as 5K-V1 (handles .../Known_* grouped suffixes)."""
    token = _canonical_known_preset_key(token)
    try:
        cf, var = str(token).split("/", 1)
        n = cf.replace("_known", "")
        vv = var.replace("variant", "V")
        return f"{n}K-{vv}"
    except Exception:
        return str(token)


def _results_known_preset_n(token) -> int:
    t = _canonical_known_preset_key(token)
    cf = str(t).split("/", 1)[0]
    return int(cf.replace("_known", ""))


def _results_known_filter_rows(tokens):
    """Align with Home: V1 (1-9), V1 (50/100), V2 (1-9), V2 (50/100); skip empty rows."""
    toks = list(tokens)
    v1 = [t for t in toks if str(_canonical_known_preset_key(t)).endswith("/variant1")]
    v2 = [t for t in toks if str(_canonical_known_preset_key(t)).endswith("/variant2")]

    def nk(t):
        return _results_known_preset_n(t)

    v1_19 = sorted([t for t in v1 if nk(t) <= 9], key=nk)
    v1_large = sorted([t for t in v1 if nk(t) >= 50], key=nk)
    v2_19 = sorted([t for t in v2 if nk(t) <= 9], key=nk)
    v2_large = sorted([t for t in v2 if nk(t) >= 50], key=nk)
    return [x for x in (v1_19, v1_large, v2_19, v2_large) if x]


def _unpack_result_cfg_key(cfg_key):
    """
    Backward-compatible unpack for result_reader keys:
      old: (model, optimizer, epochs)
      new: (model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum)
    """
    if len(cfg_key) >= 7:
        model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = cfg_key[:7]
    elif len(cfg_key) >= 5:
        model, optimizer, epochs, batch_size, cd_lr = cfg_key[:5]
        weight_decay, momentum = None, None
    elif len(cfg_key) >= 3:
        model, optimizer, epochs = cfg_key[:3]
        batch_size, cd_lr, weight_decay, momentum = None, None, None, None
    else:
        return None, None, None, None, None, None, None
    return model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum


def _hp_values_from_cfg_keys(cfg_keys, idx):
    """Collect non-None hyperparameter values at idx from result_reader config keys (2=epochs … 6=momentum)."""
    out = set()
    for k in cfg_keys or []:
        v = _unpack_result_cfg_key(k)[idx]
        if v is not None:
            out.add(v)
    return out


def _sorted_hp_groups(ana_data, model_ana, optimizer_ana, bs_sel, lr_sel, wd_sel, mom_sel):
    """Unique (batch_size, cd_lr, weight_decay, momentum) for model/optimizer, after sidebar filters."""
    seen = set()
    for cfg_key in ana_data:
        m, o, _epochs, bs, lr, wd, mom = _unpack_result_cfg_key(cfg_key)
        if (m, o) != (model_ana, optimizer_ana):
            continue
        if bs_sel and bs not in bs_sel:
            continue
        if lr_sel and lr not in lr_sel:
            continue
        if wd_sel and wd not in wd_sel:
            continue
        if optimizer_ana == "sgd" and mom_sel and mom not in mom_sel:
            continue
        seen.add((bs, lr, wd, mom))

    def _key(t):
        bs, lr, wd, mom = t
        return (
            bs if bs is not None else -1,
            float(lr) if lr is not None else -1.0,
            float(wd) if wd is not None else -1.0,
            float(mom) if mom is not None else -1.0,
        )

    return sorted(seen, key=_key)


def _format_run_line(known_folder, model_name, lr, batch_size, optimizer_name, weight_decay=None, momentum=None):
    """
    Single caption line for a result table (no labels).
    Fixed sequence: preset · model · lr · batch · optimizer
    (preset uses 5K V1-style spacing from _known_preset_label).
    """
    preset = _known_preset_label(known_folder).replace("-", " ")
    m = MODEL_DISPLAY_NAMES.get(model_name, model_name)
    lr_s = f"{float(lr):.2e}" if lr is not None else "—"
    if batch_size is not None:
        try:
            b = str(int(batch_size))
        except (TypeError, ValueError):
            b = str(batch_size)
    else:
        b = "—"
    wd_s = f"{float(weight_decay):.2e}" if weight_decay is not None else "—"
    mom_s = f"{float(momentum):.3g}" if momentum is not None else "—"
    if str(optimizer_name).lower() == "sgd":
        return f"{preset} · {m} · {lr_s} · {b} · wd={wd_s} · mom={mom_s} · {optimizer_name}"
    return f"{preset} · {m} · {lr_s} · {b} · wd={wd_s} · {optimizer_name}"


# Sidebar: filters only on this page (collapsible with arrow)
with st.sidebar:
    st.markdown("### Filters")
    st.caption("Use the arrow above to collapse this panel.")
    ws_keys = list(WORKSPACE_CONFIGS.keys())
    if st.session_state.get("res_workspace") not in ws_keys:
        st.session_state["res_workspace"] = workspace_for_result_dir(result_dir)
        if st.session_state["res_workspace"] not in ws_keys:
            st.session_state["res_workspace"] = ws_keys[0]
    current_ws = st.session_state["res_workspace"]
    if _HAS_ST_PILLS:
        st.pills(
            "Workspace",
            options=ws_keys,
            selection_mode="single",
            key="res_workspace",
            format_func=lambda k: WORKSPACE_CONFIGS[k]["label"],
        )
    else:
        st.caption("Results workspace")
        ws_cols = st.columns(len(ws_keys))
        for i, ws_key in enumerate(ws_keys):
            label = WORKSPACE_CONFIGS[ws_key]["label"]
            btn_label = f"✓ {label}" if ws_key == current_ws else label
            if ws_cols[i].button(
                btn_label,
                key=f"res_ws_btn_{ws_key}",
                type="primary" if ws_key == current_ws else "secondary",
            ):
                if ws_key != current_ws:
                    st.session_state["res_workspace"] = ws_key
                    st.session_state["res_result_dir"] = normalize_result_dir(WORKSPACE_CONFIGS[ws_key]["result_dir"])
                    st.rerun()
    st.divider()
    all_datasets_disc = sorted(set(d for (_, _), cfg in configs.items() for kf, cols in cfg["by_known"].items() for d, _ in cols)) if configs else []
    all_known_disc = sorted(set(kf for (_, _), cfg in configs.items() for kf in cfg["by_known"].keys())) if configs else []
    all_methods_disc = sorted(set(m for (_, _), cfg in configs.items() for m in cfg["methods"]), key=_display_method_sort_key) if configs else []
    all_methods_sb = _workspace_method_options(current_ws, all_methods_disc)
    model_opt_list = sorted(configs.keys(), key=lambda t: (_model_sort_key(t[0]), str(t[1]))) if configs else []
    all_models_disc = sorted(set(_canonical_model_name(m) for (m, _) in model_opt_list), key=_model_sort_key)
    all_opts_disc = sorted(set(o for (_, o) in model_opt_list))
    all_datasets = sorted(set(SMALL_DATASETS_FIXED) | {d for d in all_datasets_disc if d in SMALL_DATASETS_FIXED})
    _ko = {t: i for i, t in enumerate(_KNOWN_PRESET_ORDER)}
    all_known = sorted(
        set(ALL_KNOWN_FIXED) | set(_canonical_known_preset_key(k) for k in all_known_disc),
        key=lambda t: (_ko.get(t, 10**9), str(t)),
    )
    all_models_sb = sorted(set(ALL_MODELS_FIXED) | set(all_models_disc), key=_model_sort_key)
    all_opts_sb = list(ALL_OPTS_FIXED)
    _cfg_keys = list(data_raw.keys()) if data_raw else []
    ep_disc = _hp_values_from_cfg_keys(_cfg_keys, 2)
    all_epochs_sb = merge_int_hp_presets_with_discovered(SIDEBAR_HP_EPOCHS_PRESETS, ep_disc)
    all_bs_sb = merge_int_hp_presets_with_discovered(SIDEBAR_HP_BATCH_SIZES, _hp_values_from_cfg_keys(_cfg_keys, 3))
    all_lr_sb = merge_float_hp_presets_with_discovered(SIDEBAR_HP_LR_PRESETS, _hp_values_from_cfg_keys(_cfg_keys, 4))
    all_wd_sb = merge_float_hp_presets_with_discovered(SIDEBAR_HP_WEIGHT_DECAY, _hp_values_from_cfg_keys(_cfg_keys, 5))
    all_mom_sb = merge_float_hp_presets_with_discovered(SIDEBAR_HP_MOMENTUM_SGD, _hp_values_from_cfg_keys(_cfg_keys, 6))

    # Epochs are shown in run labels; keep all canonical epochs active and do not expose an epoch picker here.
    st.session_state.pop("res_epochs", None)

    for _opts, _pfx in (
        (all_methods_sb, "res_method_"),
        (all_datasets, "res_dataset_"),
        (all_known, "res_known_"),
        (all_models_sb, "res_model_"),
        (list(POSTHOC_SCORE_NAMES), "res_knownness_score_"),
        (all_opts_sb, "res_opt_"),
        (all_bs_sb, "res_bs_"),
        (all_lr_sb, "res_lr_"),
        (all_wd_sb, "res_wd_"),
        (all_mom_sb, "res_mom_"),
    ):
        for _opt in _opts:
            st.session_state.setdefault(f"{_pfx}{_opt}", True)

    st.caption(
        "Metric tables use **one epoch per dataset** (CIFAR-10 → 100; MNIST, FMNIST, SVHN → 20). "
        "Adjust filters and click **Apply filters**."
    )
    with st.form("res_filters_form", clear_on_submit=False):
        if _HAS_ST_PILLS:
            _pills_multi_row("Method", all_methods_sb, "res_form_methods", "res_method_", None)
        else:
            st.write("**Method**")
            _filter_checkbox_grid(all_methods_sb, "res_method_", cols=4)
        ds_labels = {d: DATASET_DISPLAY_NAMES.get(d, d) for d in all_datasets}
        if _HAS_ST_PILLS:
            _pills_multi_row("Dataset", all_datasets, "res_form_datasets", "res_dataset_", ds_labels)
        else:
            st.write("**Dataset**")
            _filter_checkbox_grid(all_datasets, "res_dataset_", labels=ds_labels, cols=max(1, len(all_datasets)))
        st.caption("Known classes: select preset(s).")
        if _HAS_ST_PILLS:
            known_labels = {t: _known_preset_label(t) for t in all_known}
            _pills_multi_row("Known classes", all_known, "res_form_known", "res_known_", known_labels)
        else:
            for tokens_in_row in _results_known_filter_rows(all_known):
                labels = {t: _known_preset_label(t) for t in tokens_in_row}
                _filter_checkbox_grid(tokens_in_row, "res_known_", labels=labels, cols=len(tokens_in_row))
        model_labels = {m: MODEL_DISPLAY_NAMES.get(m, m) for m in all_models_sb}
        if _HAS_ST_PILLS:
            _pills_multi_row("Model", all_models_sb, "res_form_models", "res_model_", model_labels)
        else:
            st.write("**Model**")
            _filter_checkbox_grid(all_models_sb, "res_model_", labels=model_labels, cols=4)
        score_labels = POSTHOC_SCORE_LABELS
        if _HAS_ST_PILLS:
            _pills_multi_row("Knownness Score", list(POSTHOC_SCORE_NAMES), "res_form_knownness_scores", "res_knownness_score_", score_labels)
        else:
            st.write("**Knownness Score**")
            _filter_checkbox_grid(list(POSTHOC_SCORE_NAMES), "res_knownness_score_", labels=score_labels, cols=len(POSTHOC_SCORE_NAMES))
        if _HAS_ST_PILLS:
            _pills_multi_row("Optimizer", all_opts_sb, "res_form_opts", "res_opt_", None)
        else:
            st.write("**Optimizer**")
            _filter_checkbox_grid(all_opts_sb, "res_opt_", cols=3)
        bs_labels = {b: str(int(b)) for b in all_bs_sb}
        if _HAS_ST_PILLS:
            _pills_multi_row("Batch size", all_bs_sb, "res_form_bs", "res_bs_", bs_labels)
        else:
            st.write("**Batch size**")
            _filter_checkbox_grid(all_bs_sb, "res_bs_", labels=bs_labels, cols=min(6, max(1, len(all_bs_sb))))
        lr_labels = {lr: (str(lr) if float(lr) >= 0.01 else f"{float(lr):.4f}") for lr in all_lr_sb}
        if _HAS_ST_PILLS:
            _pills_multi_row("Learning rate", all_lr_sb, "res_form_lr", "res_lr_", lr_labels)
        else:
            st.write("**Learning rate**")
            _filter_checkbox_grid(all_lr_sb, "res_lr_", labels=lr_labels, cols=min(6, max(1, len(all_lr_sb))))
        wd_labels = {wd: "0" if abs(float(wd)) < 1e-15 else f"{float(wd):.0e}" for wd in all_wd_sb}
        if _HAS_ST_PILLS:
            _pills_multi_row("Weight decay", all_wd_sb, "res_form_wd", "res_wd_", wd_labels)
        else:
            st.write("**Weight decay**")
            _filter_checkbox_grid(all_wd_sb, "res_wd_", labels=wd_labels, cols=min(6, max(1, len(all_wd_sb))))
        if "sgd" in all_opts_sb:
            mom_labels = {mom: f"{float(mom):.3g}" for mom in all_mom_sb}
            if _HAS_ST_PILLS:
                _pills_multi_row("Momentum (SGD)", all_mom_sb, "res_form_mom", "res_mom_", mom_labels)
            else:
                st.write("**Momentum (SGD)**")
                _filter_checkbox_grid(all_mom_sb, "res_mom_", labels=mom_labels, cols=min(6, max(1, len(all_mom_sb))))
        submitted = st.form_submit_button("Apply filters", type="primary", use_container_width=True)

    if submitted and _HAS_ST_PILLS:
        _sync_snapshots = [
            ("res_form_methods", "res_method_", all_methods_sb),
            ("res_form_datasets", "res_dataset_", all_datasets),
            ("res_form_known", "res_known_", all_known),
            ("res_form_models", "res_model_", all_models_sb),
            ("res_form_knownness_scores", "res_knownness_score_", list(POSTHOC_SCORE_NAMES)),
            ("res_form_opts", "res_opt_", all_opts_sb),
            ("res_form_bs", "res_bs_", all_bs_sb),
            ("res_form_lr", "res_lr_", all_lr_sb),
            ("res_form_wd", "res_wd_", all_wd_sb),
        ]
        if "sgd" in all_opts_sb:
            _sync_snapshots.append(("res_form_mom", "res_mom_", all_mom_sb))
        _sync_pills_form_to_legacy_pickers(_sync_snapshots)

    _meth_sel = [m for m in all_methods_sb if st.session_state.get(f"res_method_{m}", True)]
    _ds_sel = [d for d in all_datasets if st.session_state.get(f"res_dataset_{d}", True)]
    _k_sel = [k for k in all_known if st.session_state.get(f"res_known_{k}", True)]
    _m_sel = [m for m in all_models_sb if st.session_state.get(f"res_model_{m}", True)]
    _score_sel = [s for s in POSTHOC_SCORE_NAMES if st.session_state.get(f"res_knownness_score_{s}", True)]
    _o_sel = [o for o in all_opts_sb if st.session_state.get(f"res_opt_{o}", True)]
    _bs_sel = [b for b in all_bs_sb if st.session_state.get(f"res_bs_{b}", True)]
    _lr_sel = [lr for lr in all_lr_sb if st.session_state.get(f"res_lr_{lr}", True)]
    _wd_sel = [wd for wd in all_wd_sb if st.session_state.get(f"res_wd_{wd}", True)]
    if "sgd" in _o_sel:
        _mom_sel = [mom for mom in all_mom_sb if st.session_state.get(f"res_mom_{mom}", True)]
    else:
        _mom_sel = []
    if not configs:
        st.info("No results discovered for this workspace yet. Filters still available.")

def _discover_analytics_paths(result_path):
    """Discover graph/CM artifacts, including nested HP layouts under epochs_*."""
    result_path = Path(result_path).resolve()
    if not result_path.is_dir():
        return [], [], []
    graph_entries = []
    cm_entries = []
    ku_auroc_entries = []

    def _epochs_ancestor(path_obj: Path):
        for parent in path_obj.parents:
            if parent.name.startswith("epochs_"):
                return parent
        return None

    def _seed_from_stem(stem: str, prefix: str):
        if not stem.startswith(prefix):
            return None
        try:
            return int(stem.replace(prefix, ""))
        except ValueError:
            return None

    def _run_meta_from_artifact(path_obj: Path):
        try:
            # Parse from the full artifact-relative path; _parse_result_rel_parts
            # finds the epochs_* segment and backtracks model/optimizer/known parts.
            # Using only epochs_dir-relative parts drops too much context for
            # grouped known layouts such as 5_known/variant1.
            rel = path_obj.relative_to(result_path).parts
        except ValueError:
            return None
        parsed = rr._parse_result_rel_parts(rel) if rr is not None and hasattr(rr, "_parse_result_rel_parts") else None
        if parsed is None:
            return None
        method, dataset, known, model, optimizer, epochs_folder = parsed
        if rr is not None and hasattr(rr, "_normalize_method_folder_for_layout"):
            method = rr._normalize_method_folder_for_layout(method, str(result_path))
        try:
            epochs = int(str(epochs_folder).replace("epochs_", ""))
        except ValueError:
            return None
        return method, dataset, known, model, optimizer, epochs, None

    graph_index = {}
    for p in result_path.rglob("loss_and_scores_seed_*"):
        if p.suffix.lower() not in {".json", ".png"}:
            continue
        seed = _seed_from_stem(p.stem, "loss_and_scores_seed_")
        if seed is None:
            continue
        run_meta = _run_meta_from_artifact(p)
        if run_meta is None:
            continue
        method, dataset, known, model, optimizer, epochs, _ = run_meta
        core = (method, dataset, known, model, optimizer, epochs, seed)
        run_sig = str(p.parent.parent.resolve()).lower()
        key = (core, run_sig)
        rec = graph_index.setdefault(key, {"json": None, "png": None})
        if p.suffix.lower() == ".json":
            rec["json"] = str(p)
        else:
            rec["png"] = str(p)

    for key in sorted(graph_index.keys()):
        core, _run_sig = key
        rec = graph_index[key]
        graph_entries.append((*core, rec["json"], rec["png"]))

    cm_index = {}
    for p in result_path.rglob("confusion_matrix_seed_*"):
        if p.suffix.lower() not in {".json", ".png"}:
            continue
        seed = _seed_from_stem(p.stem, "confusion_matrix_seed_")
        if seed is None:
            continue
        run_meta = _run_meta_from_artifact(p)
        if run_meta is None:
            continue
        method, dataset, known, model, optimizer, epochs, _ = run_meta
        core = (method, dataset, known, model, optimizer, epochs, seed)
        run_sig = str(p.parent.parent.resolve()).lower()
        key = (core, run_sig)
        rec = cm_index.setdefault(key, {"json": None, "png": None})
        if p.suffix.lower() == ".json":
            rec["json"] = str(p)
        else:
            rec["png"] = str(p)

    for key in sorted(cm_index.keys()):
        core, _run_sig = key
        rec = cm_index[key]
        cm_entries.append((*core, rec["json"], rec["png"]))

    ku_index = {}
    for p in result_path.rglob("known_unknown_auroc_matrix_seed_*"):
        if p.suffix.lower() not in {".json", ".png"}:
            continue
        seed = _seed_from_stem(p.stem, "known_unknown_auroc_matrix_seed_")
        if seed is None:
            continue
        run_meta = _run_meta_from_artifact(p)
        if run_meta is None:
            continue
        method, dataset, known, model, optimizer, epochs, _ = run_meta
        core = (method, dataset, known, model, optimizer, epochs, seed)
        run_sig = str(p.parent.parent.resolve()).lower()
        key = (core, run_sig)
        rec = ku_index.setdefault(key, {"json": None, "png": None})
        if p.suffix.lower() == ".json":
            rec["json"] = str(p)
        else:
            rec["png"] = str(p)

    for key in sorted(ku_index.keys()):
        core, _run_sig = key
        rec = ku_index[key]
        ku_auroc_entries.append((*core, rec["json"], rec["png"]))

    return graph_entries, cm_entries, ku_auroc_entries


def _discover_analytics_paths_multi(result_paths):
    """Merge analytics artifacts across multiple result roots, deduping by run+seed."""
    graph_idx = {}
    cm_idx = {}
    ku_idx = {}

    def _entry_dedupe_key(entry):
        base = tuple(entry[:7])
        art = entry[7] or entry[8]
        if not art:
            return (*base, "")
        try:
            run_sig = str(Path(art).resolve().parent.parent).lower()
        except Exception:
            run_sig = str(art)
        return (*base, run_sig)

    for rp in result_paths:
        g_entries, c_entries, ku_entries = _discover_analytics_paths(rp)
        for entry in g_entries:
            key = _entry_dedupe_key(entry)
            prev = graph_idx.get(key)
            if prev is None:
                graph_idx[key] = entry
                continue
            prev_json, prev_png = prev[7], prev[8]
            cur_json, cur_png = entry[7], entry[8]
            graph_idx[key] = (
                *prev[:7],
                prev_json or cur_json,
                prev_png or cur_png,
            )
        for entry in c_entries:
            key = _entry_dedupe_key(entry)
            prev = cm_idx.get(key)
            if prev is None:
                cm_idx[key] = entry
                continue
            prev_json, prev_png = prev[7], prev[8]
            cur_json, cur_png = entry[7], entry[8]
            cm_idx[key] = (
                *prev[:7],
                prev_json or cur_json,
                prev_png or cur_png,
            )
        for entry in ku_entries:
            key = _entry_dedupe_key(entry)
            prev = ku_idx.get(key)
            if prev is None:
                ku_idx[key] = entry
                continue
            prev_json, prev_png = prev[7], prev[8]
            cur_json, cur_png = entry[7], entry[8]
            ku_idx[key] = (
                *prev[:7],
                prev_json or cur_json,
                prev_png or cur_png,
            )
    return (
        sorted(graph_idx.values(), key=lambda x: x[:7]),
        sorted(cm_idx.values(), key=lambda x: x[:7]),
        sorted(ku_idx.values(), key=lambda x: x[:7]),
    )


def _plot_loss_and_scores_from_json(json_path):
    """Load loss_and_scores JSON and return list of Plotly figures (loss + validation)."""
    if go is None:
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    figs = []
    epochs = data.get("epoch", [])
    train_loss = data.get("train_loss", [])
    if epochs and train_loss:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs, y=train_loss, mode="lines", name="Train loss (total)", line=dict(color="#4a9eff")))
        train_loss_neg = data.get("train_loss_negative", [])
        if train_loss_neg:
            fig_loss.add_trace(go.Scatter(x=epochs, y=train_loss_neg, mode="lines", name="Train loss (negative)", line=dict(color="#e74c3c")))
        fig_loss.update_layout(title="Train loss vs epoch", xaxis_title="Epoch", yaxis_title="Loss", template="plotly_dark", height=320, margin=dict(t=40, b=40))
        figs.append(fig_loss)
    val_epoch = data.get("val_epoch", [])
    if val_epoch:
        fig_val = go.Figure()
        val_acc = data.get("val_cs_accuracy") or data.get("val_known_accuracy")
        if val_acc:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=val_acc, mode="lines+markers", name="Validation acc (%)", line=dict(color="#2ecc71")))
        if "val_auroc" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=[x * 100 for x in data["val_auroc"]], mode="lines+markers", name="AUROC (%)", line=dict(color="#9b59b6")))
        if fig_val.data:
            fig_val.update_layout(title="Validation: accuracy & AUROC", xaxis_title="Epoch", yaxis_title="Score", template="plotly_dark", height=320, margin=dict(t=40, b=40))
            figs.append(fig_val)
    return figs


def _plot_confusion_matrix_from_json(json_path):
    """Load confusion_matrix JSON and return a Plotly heatmap figure, or None."""
    if go is None:
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    cm = data.get("confusion_matrix", [])
    row_labels = data.get("confusion_matrix_row_labels", [])
    col_labels = data.get("confusion_matrix_col_labels", [])
    if not cm:
        return None
    n_rows, n_cols = len(cm), len(cm[0]) if cm else 0
    x_vals = col_labels or list(range(n_cols))
    y_vals = row_labels or list(range(n_rows))
    z_flat = [v for row in cm for v in row]
    z_min, z_max = min(z_flat), max(z_flat)
    z_range = z_max - z_min if z_max > z_min else 1.0
    annotations = []
    for i in range(n_rows):
        for j in range(n_cols):
            val = cm[i][j]
            norm = (val - z_min) / z_range if z_range else 0.5
            font_color = "white" if norm > 0.5 else "black"
            annotations.append(dict(
                x=x_vals[j], y=y_vals[i],
                text=str(int(round(val))),
                showarrow=False,
                font=dict(size=12, color=font_color),
                xref="x", yref="y",
            ))
    fig = go.Figure(data=go.Heatmap(z=cm, x=x_vals, y=y_vals, colorscale="Blues", hoverongaps=False))
    fig.update_layout(
        annotations=annotations,
        title="Confusion matrix (True vs Predicted)",
        xaxis_title="Predicted",
        yaxis_title="True",
        template="plotly_dark",
        height=400 + max(0, len(cm) * 24),
        margin=dict(t=50, b=50),
    )
    return fig


def _n_known_from_folder(known_folder):
    """Return number of known classes from either grouped preset or explicit class folder."""
    token = _canonical_known_preset_key(known_folder)
    preset_head = str(token).split("/", 1)[0]
    if preset_head.endswith("_known"):
        try:
            return int(preset_head.replace("_known", ""))
        except ValueError:
            pass

    # Fallback: explicit class-list folder like Known_0_1_2.
    leaf = (
        rr._known_folder_leaf(known_folder)
        if rr is not None and hasattr(rr, "_known_folder_leaf")
        else str(known_folder).replace("\\", "/").split("/")[-1]
    )
    if not leaf or not leaf.startswith("Known_"):
        return 0
    rest = leaf.replace("Known_", "", 1).strip()
    return len([x for x in rest.split("_") if x.strip()]) if rest else 0


def _known_variant_from_folder(known_folder):
    """Return grouped-known variant token (e.g. variant1), else default."""
    token = _canonical_known_preset_key(known_folder)
    parts = str(token).split("/", 1)
    if len(parts) == 2 and parts[1].startswith("variant"):
        return parts[1]
    return "default"


def _style_bold_max(df, id_col="Method", numeric_df=None):
    """Return a Styler that bolds the largest value in each column."""
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("—", ""):
            return None
        try:
            return float(s.split()[0].replace(",", ""))
        except Exception:
            return None

    def bold_max(s):
        if s.name == id_col:
            return [""] * len(s)
        if numeric_df is not None and s.name in numeric_df.columns:
            vals = pd.to_numeric(numeric_df[s.name], errors="coerce")
        else:
            vals = s.apply(_to_float)
        if vals.isna().all():
            return [""] * len(s)
        vals = vals.fillna(float("-inf"))
        m = vals.max()
        if m == float("-inf"):
            return [""] * len(s)
        return ["font-weight: 700; color: #ff9800;" if v == m else "" for v in vals]

    return df.style.apply(bold_max)


def _style_bold_min(df, id_col="Method", numeric_df=None):
    """Bold the smallest value in each column (for lower-is-better metrics e.g. FPR95)."""
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("—", ""):
            return None
        try:
            return float(s.split()[0].replace(",", ""))
        except Exception:
            return None

    def bold_min(s):
        if s.name == id_col:
            return [""] * len(s)
        if numeric_df is not None and s.name in numeric_df.columns:
            vals = pd.to_numeric(numeric_df[s.name], errors="coerce")
        else:
            vals = s.apply(_to_float)
        if vals.isna().all():
            return [""] * len(s)
        vals = vals.fillna(float("inf"))
        m = vals.min()
        if m == float("inf"):
            return [""] * len(s)
        return ["font-weight: 700; color: #ff9800;" if v == m else "" for v in vals]

    return df.style.apply(bold_min)


def _known_context(known_folder):
    parts = str(known_folder).replace("\\", "/").split("/")
    prefix_parts = parts[:-1]
    known_preset = "/".join(prefix_parts) if prefix_parts else str(known_folder)
    known_split = next((p for p in prefix_parts if str(p).startswith("variant")), None)
    if known_split is None and prefix_parts:
        known_split = prefix_parts[-1]
    return {
        "known_preset": known_preset,
        "known_split": known_split or "default",
        "known_count": int(_n_known_from_folder(known_folder)),
    }


def _known_classes_csv_from_known_folder(dataset, known_folder):
    """Best-effort known_classes CSV from a saved known-folder path."""
    parts = str(known_folder or "").replace("\\", "/").split("/")
    for p in reversed(parts):
        if p.startswith("Known_"):
            toks = [x for x in p[len("Known_") :].split("_") if x]
            if toks:
                return ",".join(toks)
    preset_token = "/".join(parts[:2]) if len(parts) >= 2 else str(known_folder or "")
    if _resolve_known_classes is not None:
        resolved = _resolve_known_classes(dataset, preset_token)
        if resolved:
            return resolved
    return None


def _load_timing_events_from_results_json(result_path, workspace_key):
    """
    Fallback timing source from saved result_json files.
    Returns list of timing-event dicts aligned with dashboard.load_timing_events_flat shape.
    """
    out = []
    if rr is None or not result_path.is_dir():
        return out
    for json_path in result_path.rglob("result_json/results_seed_*.json"):
        try:
            rel = json_path.relative_to(result_path).parts
            parsed = rr._parse_result_rel_parts(rel) if hasattr(rr, "_parse_result_rel_parts") else None
            if parsed is None:
                continue
            method, dataset, known_folder, model, optimizer, epochs_folder = parsed
            if hasattr(rr, "_normalize_method_folder_for_layout"):
                method = rr._normalize_method_folder_for_layout(method, str(result_path))
            epochs = int(str(epochs_folder).replace("epochs_", ""))
            js = json.loads(json_path.read_text(encoding="utf-8"))
            wall_s = js.get("wall_time_seconds")
            if not isinstance(wall_s, (int, float)) or float(wall_s) <= 0:
                continue
            kc_csv = _known_classes_csv_from_known_folder(dataset, known_folder)
            hp = rr._extract_hparams_from_rel_parts(rel) if hasattr(rr, "_extract_hparams_from_rel_parts") else {}
            cfg = {
                "dataset": dataset,
                "model": _canonical_model_name(model),
                "optimizer": optimizer,
                "epochs_classifier": epochs,
                "batch_size": js.get("batch_size", hp.get("batch_size")),
                "cd_lr": js.get("cd_lr", hp.get("cd_lr")),
                "weight_decay": js.get("weight_decay", hp.get("weight_decay")),
                "momentum": js.get("momentum", hp.get("momentum")),
                "known_classes": kc_csv,
                # Keep method in CLI-style family (strip disk suffixes).
                "method": _canonical_method_name(method, workspace_key),
            }
            out.append(
                {
                    "id": f"json:{json_path.as_posix()}",
                    "queue_id": None,
                    "queue_name": "results_json",
                    "sweep_id": None,
                    "sweep_name": "results_json",
                    "exp_index": int(js.get("seed", 0) or 0),
                    "status": "completed",
                    "finished_at": None,
                    "wall_seconds": float(wall_s),
                    "result_dir": str(result_path),
                    "config": cfg,
                    "_source": "json",
                }
            )
        except Exception:
            continue
    return out


def _build_long_runs_df(result_path, method_sel, dataset_sel, known_sel, model_opt_sel, epoch_sel, batch_sel=None, lr_sel=None, workspace_key="main_experiments"):
    rows = []
    for json_path in result_path.rglob("result_json/results_seed_*.json"):
        try:
            rel = json_path.relative_to(result_path).parts
            parsed = rr._parse_result_rel_parts(rel) if rr is not None and hasattr(rr, "_parse_result_rel_parts") else None
            if parsed is None:
                continue
            method, dataset, known_folder, model, optimizer, epochs_folder = parsed
            if hasattr(rr, "_normalize_method_folder_for_layout"):
                method = rr._normalize_method_folder_for_layout(method, str(result_path))
            if (not _method_matches_selection(method, method_sel, workspace_key)) or dataset not in dataset_sel or _canonical_known_preset_key(known_folder) not in known_sel:
                continue
            if (model, optimizer) not in model_opt_sel:
                continue
            epochs = int(epochs_folder.replace("epochs_", ""))
            if epoch_sel:
                ce = canonical_epoch_for_dataset(dataset)
                if ce not in epoch_sel or epochs != ce:
                    continue
            stem = json_path.stem
            seed = int(stem.replace("results_seed_", ""))
            with open(json_path, "r", encoding="utf-8") as f:
                js = json.load(f)
            batch_size = js.get("batch_size")
            cd_lr = js.get("cd_lr")
            weight_decay = js.get("weight_decay")
            if batch_sel and batch_size not in batch_sel:
                continue
            if lr_sel and cd_lr not in lr_sel:
                continue
            known_ctx = _known_context(known_folder)
            method_display = _display_method(method, workspace_key)
            for metric in _insights.INSIGHTS_CORE_METRIC_KEYS:
                val = rr.metric_value_from_result_json(js, metric) if rr is not None and hasattr(rr, "metric_value_from_result_json") else None
                if val is None and isinstance(js.get(metric), (int, float)):
                    val = float(js[metric])
                if val is not None:
                    rows.append(
                        {
                            "score": float(val),
                            "metric": metric,
                            "method": method,
                            "method_display": method_display,
                            "dataset": dataset,
                            "model": model,
                            "optimizer": optimizer,
                            "seed": str(seed),
                            "known": known_folder,
                            "known_preset": known_ctx["known_preset"],
                            "known_split": known_ctx["known_split"],
                            "known_count": known_ctx["known_count"],
                            "epochs": int(epochs),
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
                            "weight_decay": weight_decay,
                        }
                    )
        except Exception:
            continue
    return pd.DataFrame(rows)


# Report metric keys and titles (same order as Result metrics tabs / INSIGHTS_METRIC_LABELS)
REPORT_METRICS = [
    ("auroc", "AUROC (%)"),
    ("aupr_in", "AUPR-in"),
    ("aupr_out", "AUPR-out"),
    ("fpr95", "FPR95 (lower is better)"),
    ("oscr", "OSCR"),
    ("cs_accuracy", "CS accuracy (%)"),
    ("os_accuracy", "OS accuracy (%)"),
    ("unknown_accuracy", "UK accuracy (%)"),
]

RESULT_TARGET_METRIC_KEYS = list(_insights.INSIGHTS_METRIC_LABELS.keys())


def _build_report_data(data_raw, configs, result_dir, rr):
    """Build filter_summary, table_sections, and stats_df from current sidebar filters (same logic as page)."""
    if not data_raw or not configs or not rr:
        return None, [], None
    current_ws = workspace_for_result_dir(result_dir)
    all_datasets_disc = sorted(set(d for (_, _), cfg in configs.items() for kf, cols in cfg["by_known"].items() for d, _ in cols))
    _ko_rep = {t: i for i, t in enumerate(_KNOWN_PRESET_ORDER)}
    all_known = sorted(
        set(ALL_KNOWN_FIXED)
        | set(
            _canonical_known_preset_key(kf)
            for (_, _), cfg in configs.items()
            for kf in cfg["by_known"].keys()
        ),
        key=lambda t: (_ko_rep.get(t, 10**9), str(t)),
    )
    all_methods_disc = sorted(set(m for (_, _), cfg in configs.items() for m in cfg["methods"]), key=_display_method_sort_key)
    all_methods = _workspace_method_options(current_ws, all_methods_disc)
    model_opt_list = sorted(configs.keys(), key=lambda t: (_model_sort_key(t[0]), str(t[1])))
    all_models_disc = sorted(set(_canonical_model_name(m) for (m, _) in model_opt_list), key=_model_sort_key)
    all_opts_disc = sorted(set(o for (_, o) in model_opt_list))
    all_datasets = sorted(set(SMALL_DATASETS_FIXED) | {d for d in all_datasets_disc if d in SMALL_DATASETS_FIXED})
    all_models = sorted(set(ALL_MODELS_FIXED) | set(all_models_disc), key=_model_sort_key)
    all_opts = list(ALL_OPTS_FIXED)
    _rep_keys = list(data_raw.keys()) if data_raw else []
    all_epochs = merge_int_hp_presets_with_discovered(SIDEBAR_HP_EPOCHS_PRESETS, _hp_values_from_cfg_keys(_rep_keys, 2))
    all_bs = merge_int_hp_presets_with_discovered(SIDEBAR_HP_BATCH_SIZES, _hp_values_from_cfg_keys(_rep_keys, 3))
    all_lr = merge_float_hp_presets_with_discovered(SIDEBAR_HP_LR_PRESETS, _hp_values_from_cfg_keys(_rep_keys, 4))
    all_wd = merge_float_hp_presets_with_discovered(SIDEBAR_HP_WEIGHT_DECAY, _hp_values_from_cfg_keys(_rep_keys, 5))
    all_mom = merge_float_hp_presets_with_discovered(SIDEBAR_HP_MOMENTUM_SGD, _hp_values_from_cfg_keys(_rep_keys, 6))
    method_sel = [m for m in all_methods if st.session_state.get(f"res_method_{m}", True)]
    dataset_sel = [d for d in all_datasets if st.session_state.get(f"res_dataset_{d}", True)]
    known_sel = [k for k in all_known if st.session_state.get(f"res_known_{k}", True)]
    model_sel = [m for m in all_models if st.session_state.get(f"res_model_{m}", True)]
    opt_sel = [o for o in all_opts if st.session_state.get(f"res_opt_{o}", True)]
    bs_sel = [b for b in all_bs if st.session_state.get(f"res_bs_{b}", True)]
    lr_sel = [lr for lr in all_lr if st.session_state.get(f"res_lr_{lr}", True)]
    wd_sel = [wd for wd in all_wd if st.session_state.get(f"res_wd_{wd}", True)]
    mom_sel = [mom for mom in all_mom if st.session_state.get(f"res_mom_{mom}", True)]
    model_opt_sel = [
        (m, o) for (m, o) in model_opt_list if _canonical_model_name(m) in model_sel and o in opt_sel
    ]
    epoch_sel = list(all_epochs)
    filter_summary = f"Result dir: {result_dir} | Methods: {', '.join(method_sel[:6])}{'...' if len(method_sel) > 6 else ''} | Datasets: {', '.join(dataset_sel)} | Known: {len(known_sel)} sets"
    table_sections = []
    for (model, optimizer) in model_opt_sel:
        if (model, optimizer) not in configs:
            continue
        methods = [m for m in configs[(model, optimizer)]["methods"] if _method_matches_selection(m, method_sel, current_ws)]
        by_known = configs[(model, optimizer)]["by_known"]
        hp_groups = _sorted_hp_groups(data_raw, model, optimizer, bs_sel, lr_sel, wd_sel, mom_sel)
        if not hp_groups:
            continue
        for (bs_hp, lr_hp, wd_hp, mom_hp) in hp_groups:
            for metric_key, metric_title in REPORT_METRICS:
                for preset_canon in known_sel:
                    kf_keys = [kf for kf in by_known if _canonical_known_preset_key(kf) == preset_canon]
                    if not kf_keys:
                        continue
                    columns_order = _columns_order_canonical(by_known, kf_keys, dataset_sel, epoch_sel)
                    if not columns_order:
                        continue
                    data_config_per_known = {}
                    for cfg_key, key_metrics in data_raw.items():
                        m, o, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                        if (m, o) != (model, optimizer):
                            continue
                        if (batch_size, cd_lr, weight_decay, momentum) != (bs_hp, lr_hp, wd_hp, mom_hp):
                            continue
                        if bs_sel and batch_size not in bs_sel:
                            continue
                        if lr_sel and cd_lr not in lr_sel:
                            continue
                        if wd_sel and weight_decay not in wd_sel:
                            continue
                        if optimizer == "sgd" and mom_sel and momentum not in mom_sel:
                            continue
                        for (method, dataset, kf), metrics in key_metrics.items():
                            if (
                                _canonical_known_preset_key(kf) != preset_canon
                                or not _method_matches_selection(method, method_sel, current_ws)
                                or (dataset, epochs) not in columns_order
                            ):
                                continue
                            key = (method, dataset, epochs)
                            if key not in data_config_per_known:
                                data_config_per_known[key] = {}
                            data_config_per_known[key].update(metrics)
                    methods_order = sorted(methods, key=lambda m: _display_method_sort_key(_display_method(m, workspace_key)))
                    rows = []
                    for method in methods_order:
                        row = {"Method": _display_method(method, current_ws)}
                        for (d, e) in columns_order:
                            vals = data_config_per_known.get((method, d, e), {}).get(metric_key, [])
                            mean, std, n = rr.unpack_aggregate_seeds(vals)
                            row[f"{d} ({e})"] = _format_run_cell_mean_std(metric_key, mean, std, n)
                        rows.append(row)
                    if rows:
                        run_line = _format_run_line(
                            preset_canon, model, lr_hp, bs_hp, optimizer, weight_decay=wd_hp, momentum=mom_hp
                        )
                        table_sections.append({
                            "title": f"{metric_title} — {run_line}",
                            "df": pd.DataFrame(rows),
                        })
    # Stats table: same as Statistics > Relative ranking (metric order matches Result metrics / Insight targets; FPR95 lower is better)
    stats_df = None
    if method_sel and model_opt_sel:
        rows_flat = []
        for cfg_key, key_metrics in data_raw.items():
            model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
            if (model, optimizer) not in model_opt_sel:
                continue
            if bs_sel and batch_size not in bs_sel:
                continue
            if lr_sel and cd_lr not in lr_sel:
                continue
            if wd_sel and weight_decay not in wd_sel:
                continue
            if optimizer == "sgd" and mom_sel and momentum not in mom_sel:
                continue
            for (method, dataset, kf), metrics in key_metrics.items():
                if (not _method_matches_selection(method, method_sel, current_ws)) or dataset not in dataset_sel or _canonical_known_preset_key(kf) not in known_sel:
                    continue
                for metric in RESULT_TARGET_METRIC_KEYS:
                    vals = metrics.get(metric, [])
                    if not vals:
                        continue
                    mean, std, n = rr.unpack_aggregate_seeds(vals)
                    if mean is None:
                        continue
                    rows_flat.append({"method": _display_method(method, current_ws), "dataset": dataset, "known": kf, "model": model, "optimizer": optimizer, "epochs": epochs, "metric": metric, "mean": mean, "std": std, "n_seeds": n})
        if rows_flat:
            df_s = pd.DataFrame(rows_flat)
            group_cols = ["dataset", "known", "metric", "model", "optimizer", "epochs"]
            grp_no_metric = [c for c in group_cols if c != "metric"]
            lower_better_metrics = {"fpr95"}
            best_parts = []
            for metric in df_s["metric"].unique():
                df_m = df_s[df_s["metric"] == metric]
                if len(df_m) == 0:
                    continue
                if metric in lower_better_metrics:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmin()]
                else:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmax()]
                best_parts.append(best_m)
            best_per_group = pd.concat(best_parts, ignore_index=False) if best_parts else pd.DataFrame()
            wins_total = best_per_group["method"].value_counts() if len(best_per_group) else pd.Series(dtype=int)
            n_comparisons = len(best_per_group)
            methods_in_comparison = sorted(
                set(df_s["method"].unique()),
                key=lambda m: _display_method_sort_key(_display_method(m, workspace_key)) if rr is not None else str(m),
            )

            def _wins_for_metric(metric_name, lower_is_better=False):
                df_m = df_s[df_s["metric"] == metric_name]
                if len(df_m) == 0:
                    return pd.Series(dtype=int)
                if lower_is_better:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmin()]
                else:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmax()]
                return best_m["method"].value_counts()

            stats_df = pd.DataFrame({
                "Method": methods_in_comparison,
                "Total wins": [int(wins_total.get(m, 0)) for m in methods_in_comparison],
                "Wins (AUROC)": [int(_wins_for_metric("auroc").get(m, 0)) for m in methods_in_comparison],
                "Wins (AUPR-in)": [int(_wins_for_metric("aupr_in").get(m, 0)) for m in methods_in_comparison],
                "Wins (AUPR-out)": [int(_wins_for_metric("aupr_out").get(m, 0)) for m in methods_in_comparison],
                "Wins (FPR95)": [int(_wins_for_metric("fpr95", lower_is_better=True).get(m, 0)) for m in methods_in_comparison],
                "Wins (OSCR)": [int(_wins_for_metric("oscr").get(m, 0)) for m in methods_in_comparison],
                "Wins (CS acc)": [int(_wins_for_metric("cs_accuracy").get(m, 0)) for m in methods_in_comparison],
                "Wins (OS acc)": [int(_wins_for_metric("os_accuracy").get(m, 0)) for m in methods_in_comparison],
                "Wins (UK acc)": [int(_wins_for_metric("unknown_accuracy").get(m, 0)) for m in methods_in_comparison],
            })
            stats_df["Win rate (%)"] = (100.0 * stats_df["Total wins"] / n_comparisons).round(1)
    return filter_summary, table_sections, stats_df


# Main: Tables + Analytics tabs
st.title("Results (Small)")
cap_col, btn_col = st.columns([4, 1])
with cap_col:
    st.caption(
        "Use the **sidebar** to select configuration. **Result metrics**: AUROC, AUPR-in/out, FPR95, OSCR, CS/OS accuracy, UK accuracy. "
        "**Graphs**: loss, validation, result trend, confusion matrix, dominance tables. **Geometry**: latent / classifier / circuit tables from **geometric.json** (same filters as other analytics). "
        "**Insight**: sentence-style experimental, target, and geometry relationships. "
        "**Wall time** is available inside **Tables** as a metric (same layout controls as AUROC/AUPR/etc.)."
    )
with btn_col:
    if report_utils is not None and report_utils.REPORTLAB_AVAILABLE and st.button("Email report", key="results_email_report"):
        st.session_state["results_email_report_show_dialog"] = True
        st.rerun()

# Email dialog: enter recipient (default from config), then Send or Cancel
if st.session_state.get("results_email_report_show_dialog") and report_utils is not None:
    default_email = getattr(report_utils, "REPORT_EMAIL_TO", "sidd.mustafa4@gmail.com")
    with st.container(border=True):
        st.markdown("**Send report by email**")
        email_recipient = st.text_input("Recipient email", value=default_email, key="results_email_recipient", placeholder="email@example.com")
        if not email_recipient:
            email_recipient = default_email
        send_col, cancel_col = st.columns(2)
        with send_col:
            if st.button("Send report", key="results_email_send"):
                st.session_state["results_email_to"] = st.session_state.get("results_email_recipient", default_email) or default_email
                st.session_state["results_email_report_requested"] = True
                st.session_state["results_email_report_show_dialog"] = False
                st.rerun()
        with cancel_col:
            if st.button("Cancel", key="results_email_cancel"):
                st.session_state["results_email_report_show_dialog"] = False
                st.rerun()

# Build and send report using same data logic as page (_build_report_data)
if st.session_state.get("results_email_report_requested") and report_utils is not None and report_utils.REPORTLAB_AVAILABLE and result_path.is_dir() and data_raw and configs and rr:
    default_email = getattr(report_utils, "REPORT_EMAIL_TO", "sidd.mustafa4@gmail.com")
    email_to = st.session_state.get("results_email_to", default_email) or default_email
    filter_summary, table_sections, stats_df = _build_report_data(data_raw, configs, result_dir, rr)
    st.session_state["results_email_report_requested"] = False
    st.session_state.pop("results_email_to", None)
    if filter_summary is not None:
        pdf_bytes = report_utils.build_pdf(filter_summary, table_sections, [], stats_df)
        if pdf_bytes:
            ok, msg = report_utils.send_report_email(pdf_bytes, to_email=email_to)
            if ok:
                st.success(f"Report sent to {email_to}.")
            else:
                st.error("Email failed: " + msg)
        else:
            st.error("Could not build PDF.")
    else:
        st.warning("No report data for current filters.")

if not result_path.is_dir():
    st.warning("Result directory not found. Use the **sidebar** to pick a workspace under results/.")
elif rr is None:
    st.error("Could not import result_reader.")
else:
    ana_data = data_raw
    ana_configs = configs
    _RESULT_SUBPAGES = [
        "Tables",
        "Graphs",
        "Insights",
    ]
    selected_results_subpage = st.radio(
        "Results subpage",
        options=_RESULT_SUBPAGES,
        key="results_subpage_selector",
        horizontal=True,
    )

    current_ws_ana = workspace_for_result_dir(result_dir)
    graph_roots = [result_path]
    # Graphs/CM are often split across these two workspaces; include both roots together.
    if current_ws_ana in {"main_experiments", "hp_ablation"}:
        for ws_key in ("main_experiments", "hp_ablation"):
            p = PROJECT_ROOT / WORKSPACE_CONFIGS.get(ws_key, {}).get("result_dir", "")
            if p.is_dir() and p not in graph_roots:
                graph_roots.append(p)
    graph_entries, cm_entries, ku_auroc_entries = _discover_analytics_paths_multi(graph_roots)
    artifact_entries = graph_entries + cm_entries + ku_auroc_entries
    all_methods_ana_disc = sorted(
        set(e[0] for e in artifact_entries) | (set(m for (_, _), cfg in ana_configs.items() for m in cfg["methods"]) if ana_configs else set()),
        key=_display_method_sort_key,
    )
    all_methods_ana = _workspace_method_options(current_ws_ana, all_methods_ana_disc)
    all_datasets_ana_disc = sorted(set(e[1] for e in artifact_entries) | (set(d for (_, _), cfg in ana_configs.items() for kf, cols in cfg["by_known"].items() for d, _ in cols) if ana_configs else set()))
    all_datasets_ana = sorted(set(SMALL_DATASETS_FIXED) | {d for d in all_datasets_ana_disc if d in SMALL_DATASETS_FIXED})
    _known_raw_ana = set(e[2] for e in artifact_entries) | (
        set(kf for (_, _), cfg in ana_configs.items() for kf in cfg["by_known"].keys()) if ana_configs else set()
    )
    all_known_ana = sorted(set(_canonical_known_preset_key(k) for k in _known_raw_ana))
    model_opt_ana = sorted(
        set((e[3], e[4]) for e in artifact_entries) | (set(ana_configs.keys()) if ana_configs else set()),
        key=lambda t: (_model_sort_key(t[0]), str(t[1])),
    )
    if not model_opt_ana:
        model_opt_ana = [("—", "—")]
    all_models_ana = sorted(
        set(ALL_MODELS_FIXED) | set(_canonical_model_name(m) for (m, _) in model_opt_ana if m != "—"),
        key=_model_sort_key,
    )
    all_opts_ana = list(ALL_OPTS_FIXED)
    ep_from_graphs = {e[5] for e in artifact_entries}
    ep_from_data = _hp_values_from_cfg_keys(list(ana_data.keys()) if ana_data else [], 2)
    all_epochs_ana = merge_int_hp_presets_with_discovered(SIDEBAR_HP_EPOCHS_PRESETS, ep_from_graphs | ep_from_data)
    _ana_keys = list(ana_data.keys()) if ana_data else []
    all_bs_ana = merge_int_hp_presets_with_discovered(SIDEBAR_HP_BATCH_SIZES, _hp_values_from_cfg_keys(_ana_keys, 3))
    all_lr_ana = merge_float_hp_presets_with_discovered(SIDEBAR_HP_LR_PRESETS, _hp_values_from_cfg_keys(_ana_keys, 4))
    all_wd_ana = merge_float_hp_presets_with_discovered(SIDEBAR_HP_WEIGHT_DECAY, _hp_values_from_cfg_keys(_ana_keys, 5))
    all_mom_ana = merge_float_hp_presets_with_discovered(SIDEBAR_HP_MOMENTUM_SGD, _hp_values_from_cfg_keys(_ana_keys, 6))

    # Selections from sidebar (config only; no metric selection)
    _method_sel = [m for m in all_methods_ana if st.session_state.get(f"res_method_{m}", True)]
    _dataset_sel = [d for d in all_datasets_ana if st.session_state.get(f"res_dataset_{d}", True)]
    _known_sel = [k for k in all_known_ana if st.session_state.get(f"res_known_{k}", True)]
    _model_sel = [m for m in all_models_ana if st.session_state.get(f"res_model_{m}", True)]
    _knownness_score_sel = [s for s in POSTHOC_SCORE_NAMES if st.session_state.get(f"res_knownness_score_{s}", True)]
    if not _knownness_score_sel:
        _knownness_score_sel = list(POSTHOC_SCORE_NAMES)
    _opt_sel = [o for o in all_opts_ana if st.session_state.get(f"res_opt_{o}", True)]
    _bs_sel = [b for b in all_bs_ana if st.session_state.get(f"res_bs_{b}", True)]
    _lr_sel = [lr for lr in all_lr_ana if st.session_state.get(f"res_lr_{lr}", True)]
    _wd_sel = [wd for wd in all_wd_ana if st.session_state.get(f"res_wd_{wd}", True)]
    _mom_sel = [mom for mom in all_mom_ana if st.session_state.get(f"res_mom_{mom}", True)]
    _model_opt_sel = [
        (m, o)
        for (m, o) in model_opt_ana
        if (m, o) != ("—", "—") and _canonical_model_name(m) in _model_sel and o in _opt_sel
    ]
    _epoch_sel = list(all_epochs_ana)

    # Time tables are intentionally sourced only from persisted result_json files.
    # This avoids DB queue timing drift and guarantees parity with saved experiment artifacts.
    _timing_events_workspace = _load_timing_events_from_results_json(result_path, current_ws_ana)

    def _disk_method_to_cli_method(disk_method, workspace_key):
        """Reverse-map a result-directory method name to the CLI --method value used by main.py / runner."""
        alias_to_ablation, ablation_to_train, train_to_alias = _workspace_method_maps(workspace_key)
        base = str(disk_method or "").strip()
        for suffix in ("_kplus1", "_kk", "_contrastive"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        alias_for_base = train_to_alias.get(base)
        if alias_for_base:
            ablation = alias_to_ablation.get(alias_for_base, alias_for_base)
            return ablation_to_train.get(ablation, ablation)
        for alias, ablation in alias_to_ablation.items():
            train = ablation_to_train.get(ablation, ablation)
            if train == base or ablation == base:
                return train
        return base

    def _approx_same_scalar(a, b):
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        try:
            fa, fb = float(a), float(b)
            return abs(fa - fb) < 1e-8 * max(1.0, abs(fa), abs(fb))
        except (TypeError, ValueError):
            return str(a) == str(b)

    def _timing_cfg_matches_hp_row(cfg, bs_hp, lr_hp, wd_hp, mom_hp, optimizer_ana):
        try:
            if int(cfg.get("batch_size")) != int(bs_hp):
                return False
        except (TypeError, ValueError):
            return False
        if not _approx_same_scalar(cfg.get("cd_lr"), lr_hp):
            return False
        if not _approx_same_scalar(cfg.get("weight_decay"), wd_hp):
            return False
        if str(optimizer_ana).lower() == "sgd":
            if not _approx_same_scalar(cfg.get("momentum"), mom_hp):
                return False
        return True

    def _format_duration_hms(sec: float) -> str:
        """Format wall-clock duration: seconds if <60, m+s if <3600, h+m if >=3600."""
        try:
            s = float(sec)
        except (TypeError, ValueError):
            return "—"
        if s < 0:
            s = 0.0
        if s < 60:
            return f"{s:.1f} s"
        if s < 3600:
            m = int(s // 60)
            rem = s - 60 * m
            if rem < 0.05:
                return f"{m}m"
            return f"{m}m {rem:.1f}s"
        h = int(s // 3600)
        rem_min = (s % 3600) / 60.0
        if rem_min < 0.05:
            return f"{h}h"
        return f"{h}h {rem_min:.1f}m"

    def _format_wall_cell_seconds(walls):
        if not walls:
            return "—"
        vals = [float(x) for x in walls]
        mean, std, n = rr.unpack_aggregate_seeds(vals)
        if mean is None:
            return "—"
        if n is not None and n > 1:
            mstr = _format_duration_hms(mean)
            sstr = _format_duration_hms(std if std is not None else 0.0)
            if mstr == "—" or sstr == "—":
                return "—"
            return f"{mstr} ± {sstr} (n={n})"
        return _format_duration_hms(mean)

    def _hp_groups_from_timing_events(t_ev, model_ana, optimizer_ana):
        """When no result_reader HP rows exist, still show time tables from queue timing only."""

        def _sort_key(t):
            bs, lr, wd, mom = t
            return (
                bs if bs is not None else -1,
                float(lr) if lr is not None else -1.0,
                float(wd) if wd is not None else -1.0,
                float(mom) if mom is not None else -1.0,
            )

        seen = set()
        for ev in t_ev:
            cfg = ev.get("config") or {}
            if _canonical_model_name(cfg.get("model")) != _canonical_model_name(model_ana):
                continue
            if cfg.get("optimizer") != optimizer_ana:
                continue
            try:
                bs = int(cfg.get("batch_size"))
            except (TypeError, ValueError):
                continue
            lr, wd, mom = cfg.get("cd_lr"), cfg.get("weight_decay"), cfg.get("momentum")
            if _bs_sel and bs not in _bs_sel:
                continue
            if _lr_sel and lr not in _lr_sel:
                continue
            if _wd_sel and wd not in _wd_sel:
                continue
            if optimizer_ana == "sgd" and _mom_sel and mom not in _mom_sel:
                continue
            seen.add((bs, lr, wd, mom))
        return sorted(seen, key=_sort_key)

    def _render_timing_tables(timing_events_rd):
        """Same layout as Result metrics: _format_run_line then Method × dataset(epochs) with wall seconds."""
        st.caption(
            "Wall time per **main.py** run (queue runner), aligned with **Result metrics**: one **config line** per block, "
            "then **Method** rows and **dataset (epochs)** columns. "
            "Durations: under **60 s** as seconds; **60 s–1 h** as minutes+seconds; **1 h+** as hours+minutes; multiple seeds → **mean ± std (n=…)**."
        )
        if not timing_events_rd:
            st.info("No wall-time rows found in `result_json` for this workspace `result_dir`.")
            return
        if not ana_configs or not _model_opt_sel:
            st.caption("No data or select at least one **Model** and **Optimizer** in the sidebar.")
            return
        any_shown = False
        avg_cells = defaultdict(list)  # (method_label, dataset_epoch_label) -> [block_means...]
        avg_row_order = []
        avg_col_order = []

        def _append_ordered(target_list, value):
            if value not in target_list:
                target_list.append(value)

        for (model_ana, optimizer_ana) in _model_opt_sel:
            if (model_ana, optimizer_ana) not in ana_configs:
                continue
            methods_list = [
                m for m in ana_configs[(model_ana, optimizer_ana)]["methods"]
                if _method_matches_selection(m, _method_sel, current_ws_ana)
            ]
            if not methods_list:
                continue
            by_known = ana_configs[(model_ana, optimizer_ana)]["by_known"]
            hp_groups = _sorted_hp_groups(ana_data, model_ana, optimizer_ana, _bs_sel, _lr_sel, _wd_sel, _mom_sel)
            if not hp_groups:
                hp_groups = _hp_groups_from_timing_events(timing_events_rd, model_ana, optimizer_ana)
            if not hp_groups:
                continue
            for (bs_hp, lr_hp, wd_hp, mom_hp) in hp_groups:
                for preset_canon in _known_sel:
                    kf_keys = [kf for kf in by_known if _canonical_known_preset_key(kf) == preset_canon]
                    if not kf_keys:
                        continue
                    columns_order = _columns_order_canonical(by_known, kf_keys, _dataset_sel, _epoch_sel)
                    if not columns_order:
                        continue
                    cell_walls = defaultdict(list)
                    for ev in timing_events_rd:
                        cfg = ev.get("config") or {}
                        if _canonical_model_name(cfg.get("model")) != _canonical_model_name(model_ana):
                            continue
                        if cfg.get("optimizer") != optimizer_ana:
                            continue
                        if not _timing_cfg_matches_hp_row(cfg, bs_hp, lr_hp, wd_hp, mom_hp, optimizer_ana):
                            continue
                        kp = _canonical_known_preset_from_cfg(cfg.get("dataset"), cfg.get("known_classes"))
                        if kp != preset_canon:
                            continue
                        d = cfg.get("dataset")
                        try:
                            ep = int(cfg.get("epochs_classifier"))
                        except (TypeError, ValueError):
                            continue
                        if (d, ep) not in columns_order:
                            continue
                        cm = str(cfg.get("method") or "").strip()
                        matched = None
                        for md in methods_list:
                            if str(_disk_method_to_cli_method(md, current_ws_ana)).strip() == cm:
                                matched = md
                                break
                        if matched is None:
                            continue
                        w = ev.get("wall_seconds")
                        if w is None:
                            continue
                        try:
                            cell_walls[(matched, d, ep)].append(float(w))
                        except (TypeError, ValueError):
                            pass
                    methods_order = sorted(methods_list, key=lambda m: _display_method_sort_key(_display_method(m, current_ws_ana)))
                    rows = []
                    for method in methods_order:
                        method_label = _display_method(method, current_ws_ana)
                        row = {"Method": method_label}
                        for (d, e) in columns_order:
                            col_label = f"{d} ({e})"
                            vals = cell_walls.get((method, d, e), [])
                            row[col_label] = _format_wall_cell_seconds(vals)
                            mean, _std, _n = rr.unpack_aggregate_seeds(vals)
                            if mean is not None:
                                avg_cells[(method_label, col_label)].append(float(mean))
                                _append_ordered(avg_row_order, method_label)
                                _append_ordered(avg_col_order, col_label)
                        rows.append(row)
                    has_data = any(row[k] != "—" for row in rows for k in row if k != "Method")
                    if has_data:
                        run_line = _format_run_line(
                            preset_canon, model_ana, lr_hp, bs_hp, optimizer_ana, weight_decay=wd_hp, momentum=mom_hp
                        )
                        st.markdown(run_line)
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                        any_shown = True
        if avg_row_order and avg_col_order:
            avg_row_order = sorted(avg_row_order, key=lambda v: _formatted_dim_sort_key("method", v))
            st.markdown("### Average Table")
            st.caption("Mean ± std over table-level wall-time means across all matching configuration blocks in this section.")
            avg_rows = []
            for rlbl in avg_row_order:
                row = {"Method": rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    row[clbl] = _format_wall_cell_seconds(vals)
                avg_rows.append(row)
            st.dataframe(pd.DataFrame(avg_rows), use_container_width=True, hide_index=True)

            st.markdown("### Extremes Table")
            st.caption("Cell-wise extremes over table-level wall-time means across all matching configuration blocks: max | min.")
            ex_rows = []
            for rlbl in avg_row_order:
                row = {"Method": rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    if vals:
                        row[clbl] = f"{_format_wall_cell_seconds([max(vals)])} | {_format_wall_cell_seconds([min(vals)])}"
                    else:
                        row[clbl] = "—"
                ex_rows.append(row)
            st.dataframe(pd.DataFrame(ex_rows), use_container_width=True, hide_index=True)
        if not any_shown:
            st.info(
                "No wall-time data matched the current filters and table layout. "
                "Widen sidebar filters or run timed queue jobs for these model/optimizer and HP settings."
            )

    def _render_timing_tables_pair(timing_events_rd, row_dim, col_dim):
        """Render timing tables for generic 2D layouts (row factor × column factor)."""
        st.caption(
            "Use **Apply filters** in the sidebar for Method, Dataset, Known set, Model, Optimizer, batch, LR, etc. "
            "Rows/columns follow this layout; remaining factors are shown above each table."
        )
        if not timing_events_rd:
            st.info("No wall-time rows found in `result_json` for this workspace `result_dir`.")
            return

        sel_dataset_order = {d: i for i, d in enumerate(_dataset_sel)}
        sel_model_order = {m: i for i, m in enumerate(ALL_MODELS_FIXED)}
        sel_opt_order = {o: i for i, o in enumerate(ALL_OPTS_FIXED)}
        # _model_opt_sel may hold non-canonical model ids from discovered config keys
        # (e.g., "resnet34"), while timing events use canonical labels (e.g., "ResNet34Custom").
        allowed_model_opt_pairs = {
            (_canonical_model_name(m), str(o))
            for (m, o) in _model_opt_sel
        }

        dim_label_map = {
            "method": "Method",
            "dataset": "Dataset",
            "known_count": "Known classes",
            "known_variant": "Known variant",
            "model": "Model",
            "optimizer": "Optimizer",
            "batch_size": "BS",
            "cd_lr": "LR",
            "weight_decay": "WD",
        }

        def _model_disp(m):
            cm = _canonical_model_name(m)
            return MODEL_DISPLAY_NAMES.get(cm, cm)

        def _fmt_float(x, fmt):
            if x is None:
                return "—"
            try:
                return format(float(x), fmt)
            except (TypeError, ValueError):
                return str(x)

        def _dim_to_cell_label(dim, value):
            if dim == "method":
                return _display_method(value, current_ws_ana)
            if dim == "model":
                return _model_disp(value)
            if dim == "known_count":
                return str(int(value)) if value is not None else "—"
            if dim == "known_variant":
                s = str(value)
                return s.replace("variant", "V") if s.startswith("variant") else s
            if dim == "cd_lr":
                return _fmt_float(value, ".2e")
            if dim == "weight_decay":
                return _fmt_float(value, ".2e")
            return str(value)

        def _dim_sort_key(dim, value):
            if dim == "method":
                    return _display_method_sort_key(_display_method(value, current_ws_ana))
            if dim == "model":
                cm = _canonical_model_name(value)
                return (sel_model_order.get(cm, 10**9), str(cm))
            if dim == "dataset":
                return (sel_dataset_order.get(value, 10**9), str(value))
            if dim == "known_count":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 10**9
            if dim == "known_variant":
                s = str(value)
                if s.startswith("variant"):
                    try:
                        return int(s.replace("variant", ""))
                    except ValueError:
                        return 10**9
                return 10**9
            if dim == "optimizer":
                return (sel_opt_order.get(value, 10**9), str(value))
            if dim == "batch_size":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 10**9
            if dim in {"cd_lr", "weight_decay"}:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return float("inf")
            return str(value)

        all_dims = ["method", "dataset", "known_count", "known_variant", "model", "optimizer", "batch_size", "cd_lr", "weight_decay"]
        context_dims = [d for d in all_dims if d not in {row_dim, col_dim}]
        row_title = dim_label_map[row_dim]

        tables = defaultdict(lambda: defaultdict(list))
        for ev in timing_events_rd:
            cfg = ev.get("config") or {}
            model = _canonical_model_name(cfg.get("model"))
            optimizer = cfg.get("optimizer")
            method_cli = str(cfg.get("method") or "").strip()
            dataset = cfg.get("dataset")
            try:
                batch_size = int(cfg.get("batch_size"))
            except (TypeError, ValueError):
                batch_size = cfg.get("batch_size")
            cd_lr = cfg.get("cd_lr")
            weight_decay = cfg.get("weight_decay")
            preset_canon = _canonical_known_preset_from_cfg(dataset, cfg.get("known_classes"))
            known_count = _n_known_from_folder(preset_canon) if preset_canon else None
            known_variant = _known_variant_from_folder(preset_canon) if preset_canon else None

            if (model, str(optimizer)) not in allowed_model_opt_pairs:
                continue
            if dataset not in _dataset_sel:
                continue
            if preset_canon not in _known_sel:
                continue
            if _bs_sel and batch_size not in _bs_sel:
                continue
            if _lr_sel and cd_lr not in _lr_sel:
                continue
            if _wd_sel and weight_decay not in _wd_sel:
                continue

            matched_method = None
            for m in all_methods_ana_disc:
                if str(_disk_method_to_cli_method(m, current_ws_ana)).strip() == method_cli:
                    if _method_matches_selection(m, _method_sel, current_ws_ana):
                        matched_method = m
                    break
            if matched_method is None:
                continue

            wall = ev.get("wall_seconds")
            try:
                wall_val = float(wall)
            except (TypeError, ValueError):
                continue

            dim_vals = {
                "method": matched_method,
                "dataset": dataset,
                "known_count": known_count,
                "known_variant": known_variant,
                "model": model,
                "optimizer": optimizer,
                "batch_size": batch_size,
                "cd_lr": cd_lr,
                "weight_decay": weight_decay,
            }
            row_val = dim_vals[row_dim]
            col_val = dim_vals[col_dim]
            context_key = tuple(dim_vals[d] for d in context_dims)
            tables[context_key][(row_val, col_val)].append(wall_val)

        shown = False
        payloads = []
        avg_cells = defaultdict(list)  # (row_label, col_label) -> [table_means...]
        avg_row_order = []
        avg_col_order = []

        def _append_ordered(target_list, value):
            if value not in target_list:
                target_list.append(value)

        for ctx_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
            cell_map = tables[ctx_key]
            row_vals = sorted({r for (r, _c) in cell_map.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
            col_vals = sorted({c for (_r, c) in cell_map.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
            if not row_vals or not col_vals:
                continue

            hdr_parts = []
            ctx_map = {d: v for d, v in zip(context_dims, ctx_key)}
            for d in context_dims:
                v = ctx_map[d]
                if d == "method":
                    disp = _display_method(v, current_ws_ana)
                elif d == "model":
                    disp = _model_disp(v)
                elif d in {"cd_lr", "weight_decay"}:
                    disp = _fmt_float(v, ".2e")
                elif d == "known_count":
                    disp = str(int(v)) if v is not None else "—"
                elif d == "known_variant":
                    sv = str(v)
                    disp = sv.replace("variant", "V") if sv.startswith("variant") else sv
                else:
                    disp = str(v)
                hdr_parts.append(f"{dim_label_map[d]}={disp}")
            header_line = " · ".join(hdr_parts)

            rows = []
            for rv in row_vals:
                rv_label = _dim_to_cell_label(row_dim, rv)
                row = {row_title: rv_label}
                _append_ordered(avg_row_order, rv_label)
                for cv in col_vals:
                    cv_label = _dim_to_cell_label(col_dim, cv)
                    _append_ordered(avg_col_order, cv_label)
                    vals = cell_map.get((rv, cv), [])
                    row[cv_label] = _format_wall_cell_seconds(vals)
                    mean, _std, _n = rr.unpack_aggregate_seeds(vals)
                    if mean is not None:
                        avg_cells[(rv_label, cv_label)].append(float(mean))
                rows.append(row)
            if rows:
                payloads.append((header_line, pd.DataFrame(rows)))
                shown = True

        if avg_row_order and avg_col_order:
            avg_row_order = sorted(avg_row_order, key=lambda v: _formatted_dim_sort_key(row_dim, v))
            avg_col_order = sorted(avg_col_order, key=lambda v: _formatted_dim_sort_key(col_dim, v))
            st.markdown("### Average Table")
            st.caption("Mean ± std over table-level wall-time means across all matching configuration blocks in this section.")
            avg_rows = []
            for rlbl in avg_row_order:
                row = {row_title: rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    row[clbl] = _format_wall_cell_seconds(vals)
                avg_rows.append(row)
            st.dataframe(pd.DataFrame(avg_rows), use_container_width=True, hide_index=True)

            st.markdown("### Extremes Table")
            st.caption("Cell-wise extremes over table-level wall-time means across all matching configuration blocks: max | min.")
            ex_rows = []
            for rlbl in avg_row_order:
                row = {row_title: rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    if vals:
                        row[clbl] = f"{_format_wall_cell_seconds([max(vals)])} | {_format_wall_cell_seconds([min(vals)])}"
                    else:
                        row[clbl] = "—"
                ex_rows.append(row)
            st.dataframe(pd.DataFrame(ex_rows), use_container_width=True, hide_index=True)

        if payloads:
            st.markdown("### Detailed Configuration Tables")
            st.caption("Configuration-specific timing tables for the current filters (one block per configuration context).")
        for header_line, df_out in payloads:
            st.markdown(header_line)
            st.dataframe(df_out, use_container_width=True, hide_index=True)

        if not shown:
            st.info("No wall-time rows matched the current filters for this table layout.")

    def _disk_method_to_neg_integration(disk_method):
        """Infer neg_integration from suffix on the disk method name."""
        s = str(disk_method or "").strip()
        if s.endswith("_kplus1"):
            return "kplus1"
        if s.endswith("_kk"):
            return "kk"
        if s.endswith("_contrastive"):
            return "contrastive"
        return "kplus1"

    def _known_folder_to_classes_str(dataset, known_folder):
        """Convert a result known_folder (e.g. '5_known/variant1/Known_0_2_4_6_8') to a comma-separated class string."""
        parts = str(known_folder).replace("\\", "/").split("/")
        for p in reversed(parts):
            if p.startswith("Known_"):
                indices = p[len("Known_"):].split("_")
                return ",".join(indices)
        preset_token = "/".join(parts[:2]) if len(parts) >= 2 else str(known_folder)
        if _resolve_known_classes is not None:
            resolved = _resolve_known_classes(dataset, preset_token)
            if resolved:
                return resolved
        return None

    def _missing_to_configs(missing_entries, seed_list):
        """Convert list of missing entries + seeds into full experiment config dicts for the runner."""
        configs = []
        for entry in missing_entries:
            cli_method = _disk_method_to_cli_method(entry["disk_method"], current_ws_ana)
            neg_int = _disk_method_to_neg_integration(entry["disk_method"])
            kc = _known_folder_to_classes_str(entry["dataset"], entry["known_folder"])
            if kc is None:
                continue
            for seed in seed_list:
                configs.append({
                    "init_seed": seed,
                    "dataset": entry["dataset"],
                    "known_classes": kc,
                    "method": cli_method,
                    "batch_size": entry["batch_size"],
                    "cd_lr": entry["cd_lr"],
                    "weight_decay": entry["weight_decay"],
                    "epochs_classifier": entry["epochs"],
                    "model": entry["model"],
                    "optimizer": entry["optimizer"],
                    "momentum": entry["momentum"],
                    "grid_size": 2,
                    "device": "cuda:0",
                    "datadir": "data",
                    "save_results": True,
                    "save_classifier": True,
                    "result_dir": result_dir,
                    "save_sample_images": False,
                    "neg_integration": neg_int,
                    "compute_bls_evt": True,
                    "num_known_classes": len(kc.split(",")),
                })
        return configs

    def _render_metric_tables(metric_key, metric_title, lower_is_better=False):
        """Render tables for a single metric. If lower_is_better (e.g. FPR95), bold minimum per column."""
        st.caption(
            "Use **Apply filters** in the sidebar for Method, Dataset, Known set, Model, Optimizer, batch, LR, etc. "
            "Each dataset uses a **fixed epoch** in tables (CIFAR-10 → 100; MNIST / FMNIST / SVHN → 20). "
            "When multiple seeds exist for a cell, values are **mean ± std (n=…)**."
        )
        if not ana_data or not ana_configs or not _model_opt_sel:
            st.caption("No data or select at least one Model and Optimizer in the **sidebar**.")
            return
        style_fn = (lambda df: _style_bold_min(df, id_col="Method")) if lower_is_better else (lambda df: _style_bold_max(df, id_col="Method"))
        table_payloads = []
        avg_cells = defaultdict(list)  # (row_label, col_label) -> [table_means...]
        avg_row_order = []
        avg_col_order = []

        def _append_ordered(target_list, value):
            if value not in target_list:
                target_list.append(value)

        for (model_ana, optimizer_ana) in _model_opt_sel:
            if (model_ana, optimizer_ana) not in ana_configs:
                continue
            methods_list = [m for m in ana_configs[(model_ana, optimizer_ana)]["methods"] if _method_matches_selection(m, _method_sel, current_ws_ana)]
            by_known = ana_configs[(model_ana, optimizer_ana)]["by_known"]
            hp_groups = _sorted_hp_groups(ana_data, model_ana, optimizer_ana, _bs_sel, _lr_sel, _wd_sel, _mom_sel)
            if not hp_groups:
                continue
            for (bs_hp, lr_hp, wd_hp, mom_hp) in hp_groups:
                for preset_canon in _known_sel:
                    kf_keys = [kf for kf in by_known if _canonical_known_preset_key(kf) == preset_canon]
                    if not kf_keys:
                        continue
                    columns_order = _columns_order_canonical(by_known, kf_keys, _dataset_sel, _epoch_sel)
                    if not columns_order:
                        continue
                    data_config_per_known = {}
                    for cfg_key, key_metrics in ana_data.items():
                        m, o, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                        if (m, o) != (model_ana, optimizer_ana):
                            continue
                        if (batch_size, cd_lr, weight_decay, momentum) != (bs_hp, lr_hp, wd_hp, mom_hp):
                            continue
                        if _bs_sel and batch_size not in _bs_sel:
                            continue
                        if _lr_sel and cd_lr not in _lr_sel:
                            continue
                        if _wd_sel and weight_decay not in _wd_sel:
                            continue
                        if optimizer_ana == "sgd" and _mom_sel and momentum not in _mom_sel:
                            continue
                        for (method, dataset, kf), metrics in key_metrics.items():
                            if (
                                _canonical_known_preset_key(kf) != preset_canon
                                or (not _method_matches_selection(method, _method_sel, current_ws_ana))
                                or (dataset, epochs) not in columns_order
                            ):
                                continue
                            key = (method, dataset, epochs)
                            if key not in data_config_per_known:
                                data_config_per_known[key] = {}
                            data_config_per_known[key].update(metrics)
                    methods_order = sorted(methods_list, key=lambda m: _display_method_sort_key(_display_method(m, current_ws_ana)))
                    rows = []
                    for method in methods_order:
                        row = {"Method": _display_method(method, current_ws_ana)}
                        for (d, e) in columns_order:
                            vals = data_config_per_known.get((method, d, e), {}).get(metric_key, [])
                            mean, std, n = rr.unpack_aggregate_seeds(vals)
                            row[f"{d} ({e})"] = _format_run_cell_mean_std(metric_key, mean, std, n)
                            if mean is not None:
                                rlbl = _display_method(method, current_ws_ana)
                                clbl = f"{d} ({e})"
                                avg_cells[(rlbl, clbl)].append(float(mean))
                                _append_ordered(avg_row_order, rlbl)
                                _append_ordered(avg_col_order, clbl)
                        rows.append(row)
                    if rows:
                        df_ana = pd.DataFrame(rows)
                        run_line = _format_run_line(
                            preset_canon, model_ana, lr_hp, bs_hp, optimizer_ana, weight_decay=wd_hp, momentum=mom_hp
                        )
                        table_payloads.append(
                            {
                                "df": df_ana,
                                "run_line": run_line,
                                "methods_order": methods_order,
                                "kf_keys": kf_keys,
                                "by_known": by_known,
                                "data_config_per_known": data_config_per_known,
                                "columns_order": columns_order,
                                "model_ana": model_ana,
                                "optimizer_ana": optimizer_ana,
                                "bs_hp": bs_hp,
                                "lr_hp": lr_hp,
                                "wd_hp": wd_hp,
                                "mom_hp": mom_hp,
                                "preset_canon": preset_canon,
                            }
                        )

        if avg_row_order and avg_col_order:
            avg_row_order = sorted(avg_row_order, key=lambda v: _formatted_dim_sort_key("method", v))
            st.markdown("### Average Table")
            st.caption("Mean ± std over table-level means across all matching configuration blocks in this section.")
            avg_rows = []
            for rlbl in avg_row_order:
                row = {"Method": rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    mean, std, n = rr.unpack_aggregate_seeds(vals)
                    row[clbl] = _format_run_cell_mean_std(metric_key, mean, std, n)
                avg_rows.append(row)
            st.dataframe(style_fn(pd.DataFrame(avg_rows)), use_container_width=True, hide_index=True)

            st.markdown("### Extremes Table")
            st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
            ex_rows = []
            _auroc_scale = 100.0 if metric_key == "auroc" or str(metric_key).startswith("pairwise_auroc_train_") else 1.0
            for rlbl in avg_row_order:
                row = {"Method": rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    if vals:
                        vmax = max(vals)
                        vmin = min(vals)
                        row[clbl] = f"{vmax * _auroc_scale:.2f} | {vmin * _auroc_scale:.2f}"
                    else:
                        row[clbl] = "—"
                ex_rows.append(row)
            st.dataframe(style_fn(pd.DataFrame(ex_rows)), use_container_width=True, hide_index=True)

        if table_payloads:
            st.markdown("### Detailed Configuration Tables")
            st.caption("Configuration-specific tables for the current filters (one block per configuration context).")

        for payload in table_payloads:
            df_ana = payload["df"]
            run_line = payload["run_line"]
            st.markdown(run_line)
            st.dataframe(style_fn(df_ana), use_container_width=True, hide_index=True)
            if queue_actions is not None:
                methods_order = payload["methods_order"]
                kf_keys = payload["kf_keys"]
                by_known = payload["by_known"]
                data_config_per_known = payload["data_config_per_known"]
                columns_order = payload["columns_order"]
                model_ana = payload["model_ana"]
                optimizer_ana = payload["optimizer_ana"]
                bs_hp = payload["bs_hp"]
                lr_hp = payload["lr_hp"]
                wd_hp = payload["wd_hp"]
                mom_hp = payload["mom_hp"]
                preset_canon = payload["preset_canon"]

                _EXCL_DS = {"cifar100", "tiny-imagenet"}
                table_missing = []
                full_grid_cols = []
                for d in sorted(set(d for k in kf_keys for d, _ in by_known[k]) | set(_dataset_sel)):
                    if d not in _dataset_sel or d in _EXCL_DS:
                        continue
                    ce = canonical_epoch_for_dataset(d)
                    if _epoch_sel and ce not in _epoch_sel:
                        continue
                    full_grid_cols.append((d, ce))
                if not full_grid_cols:
                    full_grid_cols = [(d, e) for d, e in columns_order if d not in _EXCL_DS]
                for method in methods_order:
                    for (d, e) in full_grid_cols:
                        entry = data_config_per_known.get((method, d, e), {})
                        has_any = any(entry.get(mk) for mk in ("cs_accuracy", "auroc", "os_accuracy", "fpr95", "aupr_in", "aupr_out", "oscr"))
                        if not has_any:
                            table_missing.append({
                                "disk_method": method,
                                "dataset": d,
                                "epochs": e,
                                "model": model_ana,
                                "optimizer": optimizer_ana,
                                "known_folder": preset_canon,
                                "batch_size": bs_hp,
                                "cd_lr": lr_hp,
                                "weight_decay": wd_hp,
                                "momentum": mom_hp,
                            })
                n_existing_seeds = {}
                for method in methods_order:
                    for (d, e) in full_grid_cols:
                        entry = data_config_per_known.get((method, d, e), {})
                        counts = [len(v) for v in entry.values() if isinstance(v, list) and v]
                        n_existing_seeds[(method, d, e)] = max(counts) if counts else 0
                incomplete_cells = [(method, d, e) for method in methods_order for (d, e) in full_grid_cols if 0 < n_existing_seeds.get((method, d, e), 0) < 3]
                has_issues = len(table_missing) > 0 or len(incomplete_cells) > 0
                tbl_id = f"{model_ana}_{optimizer_ana}_{bs_hp}_{lr_hp}_{wd_hp}_{mom_hp}_{preset_canon}_{metric_key}"
                tbl_key = f"qm_{hash(tbl_id) & 0xFFFFFFFF:08x}"
                if has_issues:
                    # Total runnable experiments if all seeds 1–3 are selected (matches dialog default).
                    n_missing_exp_total = 3 * len(table_missing) + sum(
                        3 - n_existing_seeds.get((m, d, ep), 0) for (m, d, ep) in incomplete_cells
                    )
                    if st.button(f"Queue missing ({n_missing_exp_total})", key=tbl_key, type="secondary"):
                        st.session_state["_qm_dialog_data"] = {
                            "table_missing": table_missing,
                            "incomplete_cells": incomplete_cells,
                            "n_existing_seeds": n_existing_seeds,
                            "run_line": run_line,
                            "tbl_ctx": {
                                "model": model_ana,
                                "optimizer": optimizer_ana,
                                "known_folder": preset_canon,
                                "batch_size": bs_hp,
                                "cd_lr": lr_hp,
                                "weight_decay": wd_hp,
                                "momentum": mom_hp,
                            },
                        }
                        st.session_state["_qm_dialog_open"] = True
                        st.rerun()

    def _render_metric_tables_pair(metric_key, metric_title, row_dim, col_dim, lower_is_better=False):
        """Render metric tables for generic 2D layouts (non-queueable)."""
        st.caption(
            "Use **Apply filters** in the sidebar for Method, Dataset, Known set, Model, Optimizer, batch, LR, etc. "
            "Rows/columns follow this layout; remaining factors are shown above each table."
        )
        if not ana_data or not ana_configs or not _model_opt_sel:
            st.caption("No data or select at least one Model and Optimizer in the **sidebar**.")
            return

        style_fn = (lambda df: _style_bold_min(df, id_col=row_title)) if lower_is_better else (lambda df: _style_bold_max(df, id_col=row_title))
        sel_dataset_order = {d: i for i, d in enumerate(_dataset_sel)}
        sel_model_order = {m: i for i, m in enumerate(ALL_MODELS_FIXED)}
        sel_opt_order = {o: i for i, o in enumerate(ALL_OPTS_FIXED)}

        def _model_disp(m):
            cm = _canonical_model_name(m)
            return MODEL_DISPLAY_NAMES.get(cm, cm)

        def _fmt_float(x, fmt):
            if x is None:
                return "—"
            try:
                return format(float(x), fmt)
            except (TypeError, ValueError):
                return str(x)

        dim_label_map = {
            "method": "Method",
            "dataset": "Dataset",
            "known_count": "Known classes",
            "known_variant": "Known variant",
            "model": "Model",
            "optimizer": "Optimizer",
            "epochs": "Epochs",
            "batch_size": "BS",
            "cd_lr": "LR",
            "weight_decay": "WD",
            "momentum": "Momentum",
        }

        def _dim_to_cell_label(dim, value):
            if dim == "method":
                return _display_method(value, current_ws_ana)
            if dim == "model":
                return _model_disp(value)
            if dim == "known_count":
                return str(int(value)) if value is not None else "—"
            if dim == "known_variant":
                s = str(value)
                return s.replace("variant", "V") if s.startswith("variant") else s
            if dim == "cd_lr":
                return _fmt_float(value, ".2e")
            if dim == "weight_decay":
                return _fmt_float(value, ".2e")
            if dim == "momentum":
                return _fmt_float(value, ".3g")
            return str(value)

        def _dim_sort_key(dim, value):
            if dim == "method":
                    return _display_method_sort_key(_display_method(value, current_ws_ana))
            if dim == "model":
                cm = _canonical_model_name(value)
                return (sel_model_order.get(cm, 10**9), str(cm))
            if dim == "dataset":
                return (sel_dataset_order.get(value, 10**9), str(value))
            if dim == "known_count":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 10**9
            if dim == "known_variant":
                s = str(value)
                if s.startswith("variant"):
                    try:
                        return int(s.replace("variant", ""))
                    except ValueError:
                        return 10**9
                return 10**9
            if dim == "optimizer":
                return (sel_opt_order.get(value, 10**9), str(value))
            if dim in {"epochs", "batch_size"}:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 10**9
            if dim in {"cd_lr", "weight_decay", "momentum"}:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return float("inf")
            if dim == "dataset":
                return (sel_dataset_order.get(value, 10**9), str(value))
            return str(value)

        all_dims = [
            "method",
            "dataset",
            "known_count",
            "known_variant",
            "model",
            "optimizer",
            "epochs",
            "batch_size",
            "cd_lr",
            "weight_decay",
        ]
        context_dims = [d for d in all_dims if d not in {row_dim, col_dim}]

        # context tuple -> ((row_value, col_value) -> metric values over seeds)
        tables = defaultdict(lambda: defaultdict(list))
        for cfg_key, key_metrics in ana_data.items():
            model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
            if (model, optimizer) not in _model_opt_sel:
                continue
            if _bs_sel and batch_size not in _bs_sel:
                continue
            if _lr_sel and cd_lr not in _lr_sel:
                continue
            if _wd_sel and weight_decay not in _wd_sel:
                continue
            if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                continue
            model_canon = _canonical_model_name(model)

            for (method, dataset, kf), metrics in key_metrics.items():
                preset_canon = _canonical_known_preset_key(kf)
                if preset_canon not in _known_sel:
                    continue
                if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel:
                    continue
                if _epoch_sel and int(epochs) not in set(_epoch_sel):
                    continue
                vals = metrics.get(metric_key, [])
                if not vals:
                    continue

                dim_vals = {
                    "method": method,
                    "dataset": dataset,
                    "known_count": _n_known_from_folder(kf),
                    "known_variant": _known_variant_from_folder(kf),
                    "model": model_canon,
                    "optimizer": optimizer,
                    "epochs": int(epochs),
                    "batch_size": batch_size,
                    "cd_lr": cd_lr,
                    "weight_decay": weight_decay,
                    "momentum": momentum if str(optimizer).lower() == "sgd" else None,
                }
                row_val = dim_vals[row_dim]
                col_val = dim_vals[col_dim]
                context_key = tuple(dim_vals[d] for d in context_dims)
                tables[context_key][(row_val, col_val)].extend(vals)

        shown = False
        payloads = []
        avg_cells = defaultdict(list)  # (row_label, col_label) -> [table_means...]
        avg_row_order = []
        avg_col_order = []
        row_title = dim_label_map[row_dim]
        col_title = dim_label_map[col_dim]

        def _append_ordered(target_list, value):
            if value not in target_list:
                target_list.append(value)

        for ctx_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
            cell_map = tables[ctx_key]
            row_vals = sorted({r for (r, _c) in cell_map.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
            col_vals = sorted({c for (_r, c) in cell_map.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
            if not row_vals or not col_vals:
                continue

            # Context line excludes factors represented by row/column dimensions.
            hdr_parts = []
            ctx_map = {d: v for d, v in zip(context_dims, ctx_key)}
            for d in context_dims:
                v = ctx_map[d]
                if d == "method":
                    disp = _display_method(v, current_ws_ana)
                elif d == "model":
                    disp = _model_disp(v)
                elif d in {"cd_lr", "weight_decay"}:
                    disp = _fmt_float(v, ".2e")
                elif d == "momentum":
                    disp = _fmt_float(v, ".3g")
                elif d == "known_count":
                    disp = str(int(v)) if v is not None else "—"
                elif d == "known_variant":
                    sv = str(v)
                    disp = sv.replace("variant", "V") if sv.startswith("variant") else sv
                else:
                    disp = str(v)
                hdr_parts.append(f"{dim_label_map[d]}={disp}")
            header_line = " · ".join(hdr_parts)
            rows = []
            for rv in row_vals:
                rv_label = _dim_to_cell_label(row_dim, rv)
                row = {row_title: rv_label}
                _append_ordered(avg_row_order, rv_label)
                for cv in col_vals:
                    cv_label = _dim_to_cell_label(col_dim, cv)
                    _append_ordered(avg_col_order, cv_label)
                    vals = cell_map.get((rv, cv), [])
                    mean, std, n = rr.unpack_aggregate_seeds(vals)
                    row[cv_label] = _format_run_cell_mean_std(metric_key, mean, std, n)
                    if mean is not None:
                        avg_cells[(rv_label, cv_label)].append(float(mean))
                rows.append(row)
            if rows:
                payloads.append((header_line, pd.DataFrame(rows)))
                shown = True

        if avg_row_order and avg_col_order:
            avg_row_order = sorted(avg_row_order, key=lambda v: _formatted_dim_sort_key(row_dim, v))
            avg_col_order = sorted(avg_col_order, key=lambda v: _formatted_dim_sort_key(col_dim, v))
            st.markdown("### Average Table")
            st.caption("Mean ± std over table-level means across all matching configuration blocks in this section.")
            avg_rows = []
            for rlbl in avg_row_order:
                row = {row_title: rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    mean, std, n = rr.unpack_aggregate_seeds(vals)
                    row[clbl] = _format_run_cell_mean_std(metric_key, mean, std, n)
                avg_rows.append(row)
            st.dataframe(style_fn(pd.DataFrame(avg_rows)), use_container_width=True, hide_index=True)

            st.markdown("### Extremes Table")
            st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
            ex_rows = []
            _pair_auroc_scale = 100.0 if metric_key == "auroc" or str(metric_key).startswith("pairwise_auroc_train_") else 1.0
            for rlbl in avg_row_order:
                row = {row_title: rlbl}
                for clbl in avg_col_order:
                    vals = avg_cells.get((rlbl, clbl), [])
                    if vals:
                        vmax = max(vals)
                        vmin = min(vals)
                        row[clbl] = f"{vmax * _pair_auroc_scale:.2f} | {vmin * _pair_auroc_scale:.2f}"
                    else:
                        row[clbl] = "—"
                ex_rows.append(row)
            st.dataframe(style_fn(pd.DataFrame(ex_rows)), use_container_width=True, hide_index=True)

        if payloads:
            st.markdown("### Detailed Configuration Tables")
            st.caption("Configuration-specific tables for the current filters (one block per configuration context).")

        for header_line, df_out in payloads:
            st.markdown(header_line)
            st.dataframe(style_fn(df_out), use_container_width=True, hide_index=True)

        if not shown:
            st.info("No rows matched the current filters for this table layout.")

    @_queue_missing_exp_dialog_decorator()
    def _queue_missing_dialog():
        dd = st.session_state.get("_qm_dialog_data")
        if not dd:
            st.warning("No table data.")
            return
        c_close, _ = st.columns([1, 4])
        with c_close:
            if st.button("Close", key="_qmd_close_header", help="Dismiss and clear this dialog"):
                _qm_dialog_clear_state()
                st.rerun()
        table_missing = dd["table_missing"]
        incomplete_cells = dd["incomplete_cells"]
        n_existing_seeds = dd["n_existing_seeds"]
        tbl_ctx = dd["tbl_ctx"]
        _, _, _t2a = _workspace_method_maps(current_ws_ana)

        st.caption(dd["run_line"])

        # -- build tree: seed → dataset → [entry_dicts] -----------------------
        tree = {}
        for me in table_missing:
            for seed in (1, 2, 3):
                tree.setdefault(seed, {}).setdefault(me["dataset"], []).append(me)
        for (method, d, e) in incomplete_cells:
            n_have = n_existing_seeds.get((method, d, e), 0)
            entry = {"disk_method": method, "dataset": d, "epochs": e, **tbl_ctx}
            for seed in range(n_have + 1, 4):
                tree.setdefault(seed, {}).setdefault(d, []).append(entry)
        if not tree:
            st.info("Nothing missing.")
            return

        # -- collect all checkbox keys & initialise ----------------------------
        all_cb_keys = []
        for seed in sorted(tree):
            for ds in sorted(tree[seed]):
                k = f"_qmd_cb_{seed}_{ds}"
                all_cb_keys.append(k)
                if k not in st.session_state:
                    st.session_state[k] = True

        # -- select / deselect all ---------------------------------------------
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Select all", key="_qmd_sel_all", use_container_width=True):
                for k in all_cb_keys:
                    st.session_state[k] = True
                st.rerun()
        with c2:
            if st.button("Deselect all", key="_qmd_desel_all", use_container_width=True):
                for k in all_cb_keys:
                    st.session_state[k] = False
                st.rerun()

        # -- render hierarchy --------------------------------------------------
        configs_to_queue = []
        for seed in sorted(tree):
            seed_ds = tree[seed]
            seed_cb_keys = [f"_qmd_cb_{seed}_{ds}" for ds in sorted(seed_ds)]
            seed_total = sum(len(v) for v in seed_ds.values())
            seed_all_on = all(st.session_state.get(k, True) for k in seed_cb_keys)

            with st.expander(f"Seed {seed}  ({seed_total} experiments)", expanded=True):
                if st.button(
                    "Deselect seed" if seed_all_on else "Select seed",
                    key=f"_qmd_stog_{seed}",
                    use_container_width=True,
                    type="secondary",
                ):
                    for k in seed_cb_keys:
                        st.session_state[k] = not seed_all_on
                    st.rerun()
                for ds in sorted(seed_ds):
                    entries = sorted(
                        seed_ds[ds],
                        key=lambda x: (str(x.get("disk_method")), x.get("epochs") or 0),
                    )
                    k = f"_qmd_cb_{seed}_{ds}"
                    d_disp = DATASET_DISPLAY_NAMES.get(ds, ds)
                    method_names = ", ".join(_qm_missing_entry_row_label(me, _t2a) for me in entries)
                    selected = st.checkbox(f"{d_disp}: {method_names}", key=k)
                    if selected:
                        for me in entries:
                            configs_to_queue.extend(_missing_to_configs([me], [seed]))

        # -- summary + queue picker --------------------------------------------
        st.markdown("---")
        st.markdown(f"**{len(configs_to_queue)} experiments** selected")

        q_opts = queue_actions.load_queue_options()
        q_ids = {q["name"]: q["id"] for q in q_opts}
        if q_opts:
            if "_qmd_queue_sel" not in st.session_state:
                st.session_state["_qmd_queue_sel"] = q_opts[0]["name"]
            st.caption("**Queue**")
            qcols = st.columns(len(q_opts))
            for qi, qo in enumerate(q_opts):
                is_sel = st.session_state.get("_qmd_queue_sel") == qo["name"]
                with qcols[qi]:
                    if st.button(
                        qo["name"].replace("Queue ", ""),
                        key=f"_qmd_qpill_{qi}",
                        type="primary" if is_sel else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["_qmd_queue_sel"] = qo["name"]
                        st.rerun()
            q_pick = st.session_state.get("_qmd_queue_sel")
        else:
            q_pick = None
            st.caption("No queues. Create them on the Home page.")

        if st.button(
            f"Add {len(configs_to_queue)} experiments to {(q_pick or '').replace('Queue ', '')}",
            key="_qmd_confirm",
            disabled=not configs_to_queue or not q_pick,
            type="primary",
            use_container_width=True,
        ):
            qid = q_ids.get(q_pick)
            if qid and configs_to_queue:
                ok, msg = queue_actions.enqueue_explicit_sweep(
                    qid, f"Missing ({len(configs_to_queue)})", configs_to_queue
                )
                if ok:
                    st.success(msg)
                    _qm_dialog_clear_state()
                else:
                    st.error(msg)

    if st.session_state.get("_qm_dialog_open") and st.session_state.get("_qm_dialog_data"):
        _queue_missing_dialog()

    _TABLE_DIMS = [
        ("method", "Method"),
        ("dataset", "Dataset"),
        ("known_count", "Known classes"),
        ("known_variant", "Known variant"),
        ("model", "Model"),
        ("optimizer", "Optimizer"),
        ("batch_size", "BS"),
        ("cd_lr", "LR"),
        ("weight_decay", "WD"),
    ]

    if selected_results_subpage == "Tables":

        def _render_metric_layout_tabs(metric_key, metric_title, lower_is_better=False):
            row_labels = [lbl for _, lbl in _TABLE_DIMS]
            row_label_to_dim = {lbl: dim for dim, lbl in _TABLE_DIMS}
            selected_row_label = st.radio(
                "Row factor",
                options=row_labels,
                key=f"res_row_dim_{metric_key}",
                horizontal=True,
            )
            row_dim = row_label_to_dim[selected_row_label]
            col_dims = [(d, lbl) for d, lbl in _TABLE_DIMS if d != row_dim]
            lvl2_tabs = st.tabs([lbl for _, lbl in col_dims])
            for j, (col_dim, _col_lbl) in enumerate(col_dims):
                with lvl2_tabs[j]:
                    if metric_key == "wall_time":
                        if _dash_data is None or not hasattr(_dash_data, "load_timing_events_flat"):
                            st.warning("Timing data is unavailable (dashboard data module not loaded).")
                            continue
                        if row_dim == "method" and col_dim == "dataset":
                            _render_timing_tables(_timing_events_workspace)
                        else:
                            _render_timing_tables_pair(_timing_events_workspace, row_dim=row_dim, col_dim=col_dim)
                    else:
                        # Keep queue-missing only in the original Method × Dataset layout.
                        if row_dim == "method" and col_dim == "dataset":
                            _render_metric_tables(metric_key, metric_title, lower_is_better=lower_is_better)
                        else:
                            _render_metric_tables_pair(
                                metric_key,
                                metric_title,
                                row_dim=row_dim,
                                col_dim=col_dim,
                                lower_is_better=lower_is_better,
                            )

        def _render_metric_layout_tabs_triplet(base_metric_key, metric_title):
            row_labels = [lbl for _, lbl in _TABLE_DIMS]
            row_label_to_dim = {lbl: dim for dim, lbl in _TABLE_DIMS}
            selected_row_label = st.radio(
                "Row factor",
                options=row_labels,
                key=f"res_row_dim_triplet_{base_metric_key}",
                horizontal=True,
            )
            row_dim = row_label_to_dim[selected_row_label]
            col_dims = [(d, lbl) for d, lbl in _TABLE_DIMS if d != row_dim]
            lvl2_tabs = st.tabs([lbl for _, lbl in col_dims])

            variant_specs = [("default", base_metric_key), ("BLS", f"{base_metric_key}_bls"), ("EVT", f"{base_metric_key}_evt")]

            def _render_default_layout():
                if not ana_data or not ana_configs or not _model_opt_sel:
                    st.caption("No data or select at least one Model and Optimizer in the sidebar.")
                    return
                st.caption(f"{metric_title}: each dataset column is split into default / BLS / EVT.")
                shown = False
                for (model_ana, optimizer_ana) in _model_opt_sel:
                    if (model_ana, optimizer_ana) not in ana_configs:
                        continue
                    methods_list = [m for m in ana_configs[(model_ana, optimizer_ana)]["methods"] if _method_matches_selection(m, _method_sel, current_ws_ana)]
                    if not methods_list:
                        continue
                    by_known = ana_configs[(model_ana, optimizer_ana)]["by_known"]
                    hp_groups = _sorted_hp_groups(ana_data, model_ana, optimizer_ana, _bs_sel, _lr_sel, _wd_sel, _mom_sel)
                    if not hp_groups:
                        continue
                    for (bs_hp, lr_hp, wd_hp, mom_hp) in hp_groups:
                        for preset_canon in _known_sel:
                            kf_keys = [kf for kf in by_known if _canonical_known_preset_key(kf) == preset_canon]
                            if not kf_keys:
                                continue
                            columns_order = _columns_order_canonical(by_known, kf_keys, _dataset_sel, _epoch_sel)
                            if not columns_order:
                                continue
                            data_config_per_known = {}
                            for cfg_key, key_metrics in ana_data.items():
                                m, o, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                                if (m, o) != (model_ana, optimizer_ana):
                                    continue
                                if (batch_size, cd_lr, weight_decay, momentum) != (bs_hp, lr_hp, wd_hp, mom_hp):
                                    continue
                                if _bs_sel and batch_size not in _bs_sel:
                                    continue
                                if _lr_sel and cd_lr not in _lr_sel:
                                    continue
                                if _wd_sel and weight_decay not in _wd_sel:
                                    continue
                                if optimizer_ana == "sgd" and _mom_sel and momentum not in _mom_sel:
                                    continue
                                for (method, dataset, kf), metrics in key_metrics.items():
                                    if (
                                        _canonical_known_preset_key(kf) != preset_canon
                                        or (not _method_matches_selection(method, _method_sel, current_ws_ana))
                                        or (dataset, epochs) not in columns_order
                                    ):
                                        continue
                                    key = (method, dataset, epochs)
                                    if key not in data_config_per_known:
                                        data_config_per_known[key] = {}
                                    data_config_per_known[key].update(metrics)
                            methods_order = sorted(methods_list, key=lambda m: _display_method_sort_key(_display_method(m, current_ws_ana)))
                            rows = []
                            for method in methods_order:
                                row = {("Method", ""): _display_method(method, current_ws_ana)}
                                for (d, e) in columns_order:
                                    base_col = f"{d} ({e})"
                                    cell_metrics = data_config_per_known.get((method, d, e), {})
                                    for disp, mk in variant_specs:
                                        vals = cell_metrics.get(mk, [])
                                        mean, std, n = rr.unpack_aggregate_seeds(vals)
                                        row[(base_col, disp)] = _format_run_cell_mean_std(mk, mean, std, n)
                                rows.append(row)
                            if rows:
                                shown = True
                                st.markdown(_format_run_line(preset_canon, model_ana, lr_hp, bs_hp, optimizer_ana, weight_decay=wd_hp, momentum=mom_hp))
                                df = pd.DataFrame(rows)
                                df.columns = pd.MultiIndex.from_tuples(df.columns)
                                st.dataframe(df, use_container_width=True, hide_index=True)
                if not shown:
                    st.info("No rows matched the current filters.")

            def _render_pair_layout(row_dim, col_dim):
                st.caption(f"{metric_title}: grouped columns (default / BLS / EVT).")
                if not ana_data or not ana_configs or not _model_opt_sel:
                    st.caption("No data or select at least one Model and Optimizer in the sidebar.")
                    return
                dim_label_map = {
                    "method": "Method",
                    "dataset": "Dataset",
                    "known_count": "Known classes",
                    "known_variant": "Known variant",
                    "model": "Model",
                    "optimizer": "Optimizer",
                    "epochs": "Epochs",
                    "batch_size": "BS",
                    "cd_lr": "LR",
                    "weight_decay": "WD",
                }
                all_dims = ["method", "dataset", "known_count", "known_variant", "model", "optimizer", "epochs", "batch_size", "cd_lr", "weight_decay"]
                context_dims = [d for d in all_dims if d not in {row_dim, col_dim}]
                tables = defaultdict(lambda: defaultdict(lambda: {mk: [] for _, mk in variant_specs}))

                for cfg_key, key_metrics in ana_data.items():
                    model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                    if (model, optimizer) not in _model_opt_sel:
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    if _wd_sel and weight_decay not in _wd_sel:
                        continue
                    if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                        continue
                    model_canon = _canonical_model_name(model)
                    for (method, dataset, kf), metrics in key_metrics.items():
                        preset_canon = _canonical_known_preset_key(kf)
                        if preset_canon not in _known_sel:
                            continue
                        if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel:
                            continue
                        if _epoch_sel and int(epochs) not in set(_epoch_sel):
                            continue
                        dim_vals = {
                            "method": method,
                            "dataset": dataset,
                            "known_count": _n_known_from_folder(kf),
                            "known_variant": _known_variant_from_folder(kf),
                            "model": model_canon,
                            "optimizer": optimizer,
                            "epochs": int(epochs),
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
                            "weight_decay": weight_decay,
                        }
                        row_val = dim_vals[row_dim]
                        col_val = dim_vals[col_dim]
                        context_key = tuple(dim_vals[d] for d in context_dims)
                        cell = tables[context_key][(row_val, col_val)]
                        for _disp, mk in variant_specs:
                            vals = metrics.get(mk, [])
                            if vals:
                                cell[mk].extend(vals)

                shown = False
                for ctx_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
                    cell_map = tables[ctx_key]
                    row_vals = sorted({r for (r, _c) in cell_map.keys()}, key=lambda v: str(v))
                    col_vals = sorted({c for (_r, c) in cell_map.keys()}, key=lambda v: str(v))
                    if not row_vals or not col_vals:
                        continue
                    ctx_map = {d: v for d, v in zip(context_dims, ctx_key)}
                    header_line = " · ".join(f"{dim_label_map[d]}={ctx_map[d]}" for d in context_dims)
                    rows = []
                    for rv in row_vals:
                        row = {(dim_label_map[row_dim], ""): rv}
                        for cv in col_vals:
                            base_col = str(cv)
                            cell = cell_map.get((rv, cv), {mk: [] for _, mk in variant_specs})
                            for disp, mk in variant_specs:
                                mean, std, n = rr.unpack_aggregate_seeds(cell.get(mk, []))
                                row[(base_col, disp)] = _format_run_cell_mean_std(mk, mean, std, n)
                        rows.append(row)
                    if rows:
                        shown = True
                        st.markdown(header_line)
                        df = pd.DataFrame(rows)
                        df.columns = pd.MultiIndex.from_tuples(df.columns)
                        st.dataframe(df, use_container_width=True, hide_index=True)
                if not shown:
                    st.info("No rows matched the current filters for this layout.")

            for j, (col_dim, _col_lbl) in enumerate(col_dims):
                with lvl2_tabs[j]:
                    if row_dim == "method" and col_dim == "dataset":
                        _render_default_layout()
                    else:
                        _render_pair_layout(row_dim=row_dim, col_dim=col_dim)

        def _render_metric_layout_tabs_dual(metric_a_key, metric_b_key, metric_title, sub_a_label="A", sub_b_label="B"):
            row_labels = [lbl for _, lbl in _TABLE_DIMS]
            row_label_to_dim = {lbl: dim for dim, lbl in _TABLE_DIMS}
            selected_row_label = st.radio(
                "Row factor",
                options=row_labels,
                key=f"res_row_dim_dual_{metric_a_key}_{metric_b_key}",
                horizontal=True,
            )
            row_dim = row_label_to_dim[selected_row_label]
            col_dims = [(d, lbl) for d, lbl in _TABLE_DIMS if d != row_dim]
            lvl2_tabs = st.tabs([lbl for _, lbl in col_dims])
            variant_specs = [(sub_a_label, metric_a_key), (sub_b_label, metric_b_key)]

            def _render_default_layout():
                if not ana_data or not ana_configs or not _model_opt_sel:
                    st.caption("No data or select at least one Model and Optimizer in the sidebar.")
                    return
                st.caption(f"{metric_title}: each dataset column is split into {sub_a_label} / {sub_b_label}.")
                shown = False
                for (model_ana, optimizer_ana) in _model_opt_sel:
                    if (model_ana, optimizer_ana) not in ana_configs:
                        continue
                    methods_list = [m for m in ana_configs[(model_ana, optimizer_ana)]["methods"] if _method_matches_selection(m, _method_sel, current_ws_ana)]
                    if not methods_list:
                        continue
                    by_known = ana_configs[(model_ana, optimizer_ana)]["by_known"]
                    hp_groups = _sorted_hp_groups(ana_data, model_ana, optimizer_ana, _bs_sel, _lr_sel, _wd_sel, _mom_sel)
                    if not hp_groups:
                        continue
                    for (bs_hp, lr_hp, wd_hp, mom_hp) in hp_groups:
                        for preset_canon in _known_sel:
                            kf_keys = [kf for kf in by_known if _canonical_known_preset_key(kf) == preset_canon]
                            if not kf_keys:
                                continue
                            columns_order = _columns_order_canonical(by_known, kf_keys, _dataset_sel, _epoch_sel)
                            if not columns_order:
                                continue
                            data_config_per_known = {}
                            for cfg_key, key_metrics in ana_data.items():
                                m, o, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                                if (m, o) != (model_ana, optimizer_ana):
                                    continue
                                if (batch_size, cd_lr, weight_decay, momentum) != (bs_hp, lr_hp, wd_hp, mom_hp):
                                    continue
                                if _bs_sel and batch_size not in _bs_sel:
                                    continue
                                if _lr_sel and cd_lr not in _lr_sel:
                                    continue
                                if _wd_sel and weight_decay not in _wd_sel:
                                    continue
                                if optimizer_ana == "sgd" and _mom_sel and momentum not in _mom_sel:
                                    continue
                                for (method, dataset, kf), metrics in key_metrics.items():
                                    if (
                                        _canonical_known_preset_key(kf) != preset_canon
                                        or (not _method_matches_selection(method, _method_sel, current_ws_ana))
                                        or (dataset, epochs) not in columns_order
                                    ):
                                        continue
                                    key = (method, dataset, epochs)
                                    if key not in data_config_per_known:
                                        data_config_per_known[key] = {}
                                    data_config_per_known[key].update(metrics)
                            methods_order = sorted(methods_list, key=lambda m: _display_method_sort_key(_display_method(m, current_ws_ana)))
                            rows = []
                            for method in methods_order:
                                row = {("Method", ""): _display_method(method, current_ws_ana)}
                                for (d, e) in columns_order:
                                    base_col = f"{d} ({e})"
                                    cell_metrics = data_config_per_known.get((method, d, e), {})
                                    for disp, mk in variant_specs:
                                        vals = cell_metrics.get(mk, [])
                                        mean, std, n = rr.unpack_aggregate_seeds(vals)
                                        row[(base_col, disp)] = _format_run_cell_mean_std(mk, mean, std, n)
                                rows.append(row)
                            if rows:
                                shown = True
                                st.markdown(_format_run_line(preset_canon, model_ana, lr_hp, bs_hp, optimizer_ana, weight_decay=wd_hp, momentum=mom_hp))
                                df = pd.DataFrame(rows)
                                df.columns = pd.MultiIndex.from_tuples(df.columns)
                                st.dataframe(df, use_container_width=True, hide_index=True)
                if not shown:
                    st.info("No rows matched the current filters.")

            def _render_pair_layout(row_dim, col_dim):
                st.caption(f"{metric_title}: grouped columns ({sub_a_label} / {sub_b_label}).")
                if not ana_data or not ana_configs or not _model_opt_sel:
                    st.caption("No data or select at least one Model and Optimizer in the sidebar.")
                    return
                dim_label_map = {
                    "method": "Method",
                    "dataset": "Dataset",
                    "known_count": "Known classes",
                    "known_variant": "Known variant",
                    "model": "Model",
                    "optimizer": "Optimizer",
                    "epochs": "Epochs",
                    "batch_size": "BS",
                    "cd_lr": "LR",
                    "weight_decay": "WD",
                }
                all_dims = ["method", "dataset", "known_count", "known_variant", "model", "optimizer", "epochs", "batch_size", "cd_lr", "weight_decay"]
                context_dims = [d for d in all_dims if d not in {row_dim, col_dim}]
                tables = defaultdict(lambda: defaultdict(lambda: {metric_a_key: [], metric_b_key: []}))
                for cfg_key, key_metrics in ana_data.items():
                    model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                    if (model, optimizer) not in _model_opt_sel:
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    if _wd_sel and weight_decay not in _wd_sel:
                        continue
                    if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                        continue
                    model_canon = _canonical_model_name(model)
                    for (method, dataset, kf), metrics in key_metrics.items():
                        preset_canon = _canonical_known_preset_key(kf)
                        if preset_canon not in _known_sel:
                            continue
                        if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel:
                            continue
                        if _epoch_sel and int(epochs) not in set(_epoch_sel):
                            continue
                        dim_vals = {
                            "method": method,
                            "dataset": dataset,
                            "known_count": _n_known_from_folder(kf),
                            "known_variant": _known_variant_from_folder(kf),
                            "model": model_canon,
                            "optimizer": optimizer,
                            "epochs": int(epochs),
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
                            "weight_decay": weight_decay,
                        }
                        row_val = dim_vals[row_dim]
                        col_val = dim_vals[col_dim]
                        context_key = tuple(dim_vals[d] for d in context_dims)
                        cell = tables[context_key][(row_val, col_val)]
                        va = metrics.get(metric_a_key, [])
                        vb = metrics.get(metric_b_key, [])
                        if va:
                            cell[metric_a_key].extend(va)
                        if vb:
                            cell[metric_b_key].extend(vb)
                shown = False
                for ctx_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
                    cell_map = tables[ctx_key]
                    row_vals = sorted({r for (r, _c) in cell_map.keys()}, key=lambda v: str(v))
                    col_vals = sorted({c for (_r, c) in cell_map.keys()}, key=lambda v: str(v))
                    if not row_vals or not col_vals:
                        continue
                    ctx_map = {d: v for d, v in zip(context_dims, ctx_key)}
                    header_line = " · ".join(f"{dim_label_map[d]}={ctx_map[d]}" for d in context_dims)
                    rows = []
                    for rv in row_vals:
                        row = {(dim_label_map[row_dim], ""): rv}
                        for cv in col_vals:
                            base_col = str(cv)
                            cell = cell_map.get((rv, cv), {metric_a_key: [], metric_b_key: []})
                            mean_a, std_a, n_a = rr.unpack_aggregate_seeds(cell.get(metric_a_key, []))
                            mean_b, std_b, n_b = rr.unpack_aggregate_seeds(cell.get(metric_b_key, []))
                            row[(base_col, sub_a_label)] = _format_run_cell_mean_std(metric_a_key, mean_a, std_a, n_a)
                            row[(base_col, sub_b_label)] = _format_run_cell_mean_std(metric_b_key, mean_b, std_b, n_b)
                        rows.append(row)
                    if rows:
                        shown = True
                        st.markdown(header_line)
                        df = pd.DataFrame(rows)
                        df.columns = pd.MultiIndex.from_tuples(df.columns)
                        st.dataframe(df, use_container_width=True, hide_index=True)
                if not shown:
                    st.info("No rows matched the current filters for this layout.")

            for j, (col_dim, _col_lbl) in enumerate(col_dims):
                with lvl2_tabs[j]:
                    if row_dim == "method" and col_dim == "dataset":
                        _render_default_layout()
                    else:
                        _render_pair_layout(row_dim=row_dim, col_dim=col_dim)

        def _render_posthoc_auroc_layout_tabs(metric_title="AUROC (%)", pairwise_classes=None):
            score_names = tuple(s for s in POSTHOC_SCORE_NAMES if s in set(_knownness_score_sel))
            score_name_labels = [POSTHOC_SCORE_LABELS[s] for s in score_names]
            if not score_names:
                st.info("Select at least one Knownness Score in the sidebar.")
                return
            table_dims = []
            for dim_spec in _TABLE_DIMS:
                if dim_spec[0] == "optimizer":
                    table_dims.append(("knownness_score", "Knownness Score"))
                table_dims.append(dim_spec)
            row_labels = [lbl for _, lbl in table_dims]
            row_label_to_dim = {lbl: dim for dim, lbl in table_dims}
            selected_row_label = st.radio(
                "Row factor",
                options=row_labels,
                key="res_row_dim_posthoc_auroc",
                horizontal=True,
            )
            row_dim = row_label_to_dim[selected_row_label]
            col_dims = [(d, lbl) for d, lbl in table_dims if d != row_dim]
            lvl2_tabs = st.tabs([lbl for _, lbl in col_dims])
            summary_cells = defaultdict(list)
            summary_row_order = []
            summary_col_order = []

            def _score_metric_values(metrics, score_name):
                if pairwise_classes is not None:
                    train_cls, test_cls = pairwise_classes
                    vals = metrics.get(rr.pairwise_auroc_posthoc_metric_key(score_name, train_cls, test_cls), [])
                    return vals if vals else []
                vals = metrics.get(f"auroc_{score_name}", [])
                return vals if vals else []

            def _average_score_metric_values(metrics):
                score_vals = [_score_metric_values(metrics, s) for s in score_names]
                score_vals = [list(v) for v in score_vals if v]
                if not score_vals:
                    return []
                averaged = []
                for i in range(max(len(v) for v in score_vals)):
                    vals_i = [float(v[i]) for v in score_vals if i < len(v)]
                    if vals_i:
                        averaged.append(float(np.mean(vals_i)))
                return averaged

            def _render(row_dim, col_dim):
                split_by_score = row_dim == "knownness_score" or col_dim == "knownness_score"
                score_list_txt = ", ".join(score_name_labels)
                if split_by_score:
                    st.caption(f"{metric_title} is split by post-hoc Knownness Score: {score_list_txt}.")
                else:
                    st.caption(f"{metric_title} shown here is the average of selected Knownness Scores: {score_list_txt}.")
                if not ana_data or not ana_configs or not _model_opt_sel:
                    st.caption("No data or select at least one Model and Optimizer in the sidebar.")
                    return
                sel_dataset_order = {d: i for i, d in enumerate(_dataset_sel)}
                sel_model_order = {m: i for i, m in enumerate(ALL_MODELS_FIXED)}
                sel_opt_order = {o: i for i, o in enumerate(ALL_OPTS_FIXED)}
                dim_label_map = {
                    "method": "Method",
                    "dataset": "Dataset",
                    "known_count": "Known classes",
                    "known_variant": "Known variant",
                    "model": "Model",
                    "optimizer": "Optimizer",
                    "epochs": "Epochs",
                    "batch_size": "BS",
                    "cd_lr": "LR",
                    "weight_decay": "WD",
                    "knownness_score": "Knownness Score",
                }

                def _fmt_float(x, fmt):
                    if x is None:
                        return "-"
                    try:
                        return format(float(x), fmt)
                    except (TypeError, ValueError):
                        return str(x)

                def _dim_to_cell_label(dim, value):
                    if dim == "method":
                        return _display_method(value, current_ws_ana)
                    if dim == "model":
                        cm = _canonical_model_name(value)
                        return MODEL_DISPLAY_NAMES.get(cm, cm)
                    if dim == "knownness_score":
                        return POSTHOC_SCORE_LABELS.get(str(value).lower(), str(value))
                    if dim == "known_count":
                        return str(int(value)) if value is not None else "-"
                    if dim == "known_variant":
                        s = str(value)
                        return s.replace("variant", "V") if s.startswith("variant") else s
                    if dim == "cd_lr":
                        return _fmt_float(value, ".2e")
                    if dim == "weight_decay":
                        return _fmt_float(value, ".2e")
                    return str(value)

                def _dim_sort_key(dim, value):
                    if dim == "method":
                        return _display_method_sort_key(_display_method(value, current_ws_ana))
                    if dim == "model":
                        cm = _canonical_model_name(value)
                        return (sel_model_order.get(cm, 10**9), str(cm))
                    if dim == "dataset":
                        return (sel_dataset_order.get(value, 10**9), str(value))
                    if dim == "knownness_score":
                        raw = str(value).lower()
                        return (score_names.index(raw) if raw in score_names else 10**9, str(value))
                    if dim == "known_count":
                        try:
                            return int(value)
                        except (TypeError, ValueError):
                            return 10**9
                    if dim == "known_variant":
                        s = str(value)
                        if s.startswith("variant"):
                            try:
                                return int(s.replace("variant", ""))
                            except ValueError:
                                return 10**9
                        return 10**9
                    if dim == "optimizer":
                        return (sel_opt_order.get(value, 10**9), str(value))
                    if dim in {"epochs", "batch_size"}:
                        try:
                            return int(value)
                        except (TypeError, ValueError):
                            return 10**9
                    if dim in {"cd_lr", "weight_decay"}:
                        try:
                            return float(value)
                        except (TypeError, ValueError):
                            return float("inf")
                    return str(value)

                all_dims = [
                    "method", "dataset", "known_count", "known_variant", "model", "optimizer",
                    "epochs", "batch_size", "cd_lr", "weight_decay",
                ]
                if split_by_score:
                    all_dims.append("knownness_score")
                context_dims = [d for d in all_dims if d not in {row_dim, col_dim}]
                tables = defaultdict(lambda: defaultdict(list))
                summary_cells = defaultdict(list)
                summary_row_order = []
                summary_col_order = []
                row_title = dim_label_map[row_dim]
                for cfg_key, key_metrics in ana_data.items():
                    model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                    if (model, optimizer) not in _model_opt_sel:
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    if _wd_sel and weight_decay not in _wd_sel:
                        continue
                    if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                        continue
                    model_canon = _canonical_model_name(model)
                    for (method, dataset, kf), metrics in key_metrics.items():
                        preset_canon = _canonical_known_preset_key(kf)
                        if preset_canon not in _known_sel:
                            continue
                        if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel:
                            continue
                        if _epoch_sel and int(epochs) not in set(_epoch_sel):
                            continue
                        base_dim_vals = {
                            "method": method,
                            "dataset": dataset,
                            "known_count": _n_known_from_folder(kf),
                            "known_variant": _known_variant_from_folder(kf),
                            "model": model_canon,
                            "optimizer": optimizer,
                            "epochs": int(epochs),
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
                            "weight_decay": weight_decay,
                        }
                        if split_by_score:
                            score_iter = [(score_name, _score_metric_values(metrics, score_name)) for score_name in score_names]
                        else:
                            score_iter = [(None, _average_score_metric_values(metrics))]
                        for score_name, vals in score_iter:
                            if not vals:
                                continue
                            dim_vals = dict(base_dim_vals)
                            if split_by_score:
                                dim_vals["knownness_score"] = POSTHOC_SCORE_LABELS.get(score_name, score_name)
                            row_val = dim_vals[row_dim]
                            col_val = dim_vals[col_dim]
                            context_key = tuple(dim_vals[d] for d in context_dims)
                            tables[context_key][(row_val, col_val)].extend(vals)

                shown = False
                for ctx_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
                    cell_map = tables[ctx_key]
                    row_vals = sorted({r for (r, _c) in cell_map.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
                    col_vals = sorted({c for (_r, c) in cell_map.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
                    if not row_vals or not col_vals:
                        continue
                    ctx_map = {d: v for d, v in zip(context_dims, ctx_key)}
                    header_line = " | ".join(f"{dim_label_map[d]}={_dim_to_cell_label(d, ctx_map[d])}" for d in context_dims)
                    rows = []
                    for rv in row_vals:
                        row = {row_title: _dim_to_cell_label(row_dim, rv)}
                        for cv in col_vals:
                            vals = cell_map.get((rv, cv), [])
                            mean, std, n = rr.unpack_aggregate_seeds(vals)
                            row[_dim_to_cell_label(col_dim, cv)] = _format_run_cell_mean_std("auroc", mean, std, n)
                            if mean is not None:
                                row_lbl = _dim_to_cell_label(row_dim, rv)
                                col_lbl = _dim_to_cell_label(col_dim, cv)
                                if row_lbl not in summary_row_order:
                                    summary_row_order.append(row_lbl)
                                if col_lbl not in summary_col_order:
                                    summary_col_order.append(col_lbl)
                                summary_cells[(row_lbl, col_lbl)].append(float(mean))
                        rows.append(row)
                    if rows:
                        shown = True
                        st.markdown(header_line)
                        df = pd.DataFrame(rows)
                        st.dataframe(_style_bold_max(df, id_col=row_title), use_container_width=True, hide_index=True)

                if summary_row_order and summary_col_order:
                    summary_row_order = sorted(summary_row_order, key=lambda v: _formatted_dim_sort_key(row_dim, v))
                    summary_col_order = sorted(summary_col_order, key=lambda v: _formatted_dim_sort_key(col_dim, v))
                    st.markdown("### Average Table")
                    st.caption("Mean ± std over table-level means across all matching configuration blocks in this section.")
                    avg_rows = []
                    avg_num_rows = []
                    for rlbl in summary_row_order:
                        row = {row_title: rlbl}
                        num_row = {row_title: rlbl}
                        for clbl in summary_col_order:
                            vals = summary_cells.get((rlbl, clbl), [])
                            if vals:
                                ser = pd.Series(vals, dtype=float)
                                mean = float(ser.mean())
                                std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                                n = int(len(ser))
                                row[clbl] = _format_run_cell_mean_std("auroc", mean, std, n)
                                num_row[clbl] = mean
                            else:
                                row[clbl] = "-"
                                num_row[clbl] = None
                        avg_rows.append(row)
                        avg_num_rows.append(num_row)
                    avg_df = pd.DataFrame(avg_rows)
                    avg_num_df = pd.DataFrame(avg_num_rows)
                    st.dataframe(_style_bold_max(avg_df, id_col=row_title, numeric_df=avg_num_df), use_container_width=True, hide_index=True)

                    st.markdown("### Extremes Table")
                    st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
                    ex_rows = []
                    ex_num_rows = []
                    for rlbl in summary_row_order:
                        row = {row_title: rlbl}
                        num_row = {row_title: rlbl}
                        for clbl in summary_col_order:
                            vals = summary_cells.get((rlbl, clbl), [])
                            if vals:
                                vmax = max(vals)
                                vmin = min(vals)
                                row[clbl] = f"{vmax * 100.0:.2f} | {vmin * 100.0:.2f}"
                                num_row[clbl] = vmax
                            else:
                                row[clbl] = "-"
                                num_row[clbl] = None
                        ex_rows.append(row)
                        ex_num_rows.append(num_row)
                    ex_df = pd.DataFrame(ex_rows)
                    ex_num_df = pd.DataFrame(ex_num_rows)
                    st.dataframe(_style_bold_max(ex_df, id_col=row_title, numeric_df=ex_num_df), use_container_width=True, hide_index=True)
                if not shown:
                    st.error("No AUROC rows matched this layout. The selected result JSONs may be missing required post-hoc knownness fields.")

            for j, (col_dim, _col_lbl) in enumerate(col_dims):
                with lvl2_tabs[j]:
                    _render(row_dim, col_dim)

        def _render_grouped_metric_df(df_in, value_cols, row_dim, col_dim):
            if df_in is None or df_in.empty:
                st.info("No rows match the current filters.")
                return
            work = df_in.copy()
            if "known_variant" not in work.columns and "known" in work.columns:
                work["known_variant"] = work["known"].map(_known_variant_from_folder)
            if "known_count" not in work.columns and "known" in work.columns:
                work["known_count"] = work["known"].map(_n_known_from_folder)
            keep_cols = [c for c in [row_dim, col_dim] + list(value_cols) if c in work.columns]
            if row_dim not in keep_cols or col_dim not in keep_cols:
                st.info("Selected factors are unavailable for this table.")
                return
            view = work[keep_cols].copy()
            metric_cols = [c for c in value_cols if c in view.columns]
            if not metric_cols:
                st.info("No metric columns available for this view.")
                return
            agg = (
                view.groupby([row_dim, col_dim], dropna=False)[metric_cols]
                .mean(numeric_only=True)
                .reset_index()
            )
            def _sort_value(dim, value):
                if dim == "method":
                    return _display_method_sort_key(_display_method(value, current_ws_ana))
                if dim == "model":
                    return _model_sort_key(value)
                return (0, str(value))

            agg["_sort_key"] = agg.apply(
                lambda r: (_sort_value(row_dim, r[row_dim]), _sort_value(col_dim, r[col_dim])),
                axis=1,
            )
            agg = agg.sort_values(by="_sort_key", kind="mergesort").drop(columns=["_sort_key"]).reset_index(drop=True)
            for c in metric_cols:
                agg[c] = pd.to_numeric(agg[c], errors="coerce").round(4)
            st.dataframe(agg, use_container_width=True, hide_index=True)

        def _factor_tabs():
            row_labels = [lbl for _, lbl in _TABLE_DIMS]
            row_label_to_dim = {lbl: dim for dim, lbl in _TABLE_DIMS}
            selected_row_label = st.radio(
                "Row factor",
                options=row_labels,
                key="res_row_dim_tables_advanced",
                horizontal=True,
            )
            row_dim = row_label_to_dim[selected_row_label]
            col_dims = [(d, lbl) for d, lbl in _TABLE_DIMS if d != row_dim]
            return row_dim, col_dims

        _TABLE_CATEGORIES = [
            "OSR",
            "Closed Set Accuracy",
            "Factor variation",
            "Geometric Analysis",
            "Target Relationships",
            "Circuit Analysis",
            "Time",
        ]
        selected_table_category = st.radio(
            "Table category",
            options=_TABLE_CATEGORIES,
            key="res_tables_category_selector",
            horizontal=True,
        )

        if selected_table_category == "OSR":
            def _available_pairwise_auroc_classes():
                train_classes = set()
                test_classes = set()
                if rr is None or not hasattr(rr, "parse_pairwise_auroc_metric_key"):
                    return [], []
                for _cfg_key, key_metrics in (ana_data or {}).items():
                    for _row_key, metrics in key_metrics.items():
                        for mk, vals in metrics.items():
                            if not vals:
                                continue
                            parsed = rr.parse_pairwise_auroc_metric_key(mk)
                            if parsed is None:
                                continue
                            if len(parsed) == 3:
                                _score_name, train_cls, test_cls = parsed
                            else:
                                train_cls, test_cls = parsed
                            train_classes.add(str(train_cls))
                            test_classes.add(str(test_cls))
                def _sort_key(v):
                    s = str(v)
                    if s.lower() == "all":
                        return (-1, s)
                    try:
                        return (0, int(s))
                    except Exception:
                        return (1, s)
                return sorted(train_classes, key=_sort_key), sorted(test_classes, key=_sort_key)

            _OSR_METRICS = {
                "AUROC": ("auroc", "AUROC (%)", False),
                "Pairwise AUROC": ("pairwise_auroc", "Pairwise AUROC (%)", False),
                "AUPR": ("aupr_dual", "AUPR", False),
                "FPR95": ("fpr95", "FPR95 (lower is better, [0,1])", True),
                "OSCR": ("oscr", "OSCR", False),
                "OS accuracy": ("os_accuracy_triplet", "OS accuracy (%)", False),
                "UK accuracy": ("unknown_accuracy_triplet", "UK accuracy (%)", False),
            }
            selected_metric_label = st.radio(
                "OSR metric",
                options=list(_OSR_METRICS.keys()),
                key="res_metric_selector_osr",
                horizontal=True,
            )
            _m_key, _m_title, _m_lower = _OSR_METRICS[selected_metric_label]
            if _m_key == "auroc":
                _render_posthoc_auroc_layout_tabs()
            elif _m_key == "os_accuracy_triplet":
                st.caption("OS accuracy table includes default, BLS, and EVT as grouped subcolumns.")
                _render_metric_layout_tabs_triplet("os_accuracy", _m_title)
            elif _m_key == "unknown_accuracy_triplet":
                st.caption("UK accuracy table includes default, BLS, and EVT as grouped subcolumns.")
                _render_metric_layout_tabs_triplet("unknown_accuracy", _m_title)
            elif _m_key == "aupr_dual":
                st.caption("AUPR table includes grouped subcolumns: in / out.")
                _render_metric_layout_tabs_dual("aupr_in", "aupr_out", _m_title, sub_a_label="in", sub_b_label="out")
            elif _m_key == "pairwise_auroc":
                train_classes, test_classes = _available_pairwise_auroc_classes()
                if not train_classes or not test_classes:
                    st.info("No `pairwise_auroc` matrix data found in the current result JSON files.")
                else:
                    c_train, c_test = st.columns(2)
                    with c_train:
                        train_cls = st.selectbox(
                            "Train class",
                            options=train_classes,
                            key="res_pairwise_auroc_train_class",
                            format_func=lambda c: "All known classes" if str(c).lower() == "all" else f"Class {c}",
                        )
                    with c_test:
                        def _same_pair(cls):
                            if str(train_cls).lower() == "all":
                                return False
                            try:
                                return int(cls) == int(train_cls)
                            except Exception:
                                return str(cls) == str(train_cls)

                        test_default_idx = next((i for i, cls in enumerate(test_classes) if not _same_pair(cls)), 0)
                        test_cls = st.selectbox(
                            "Test class",
                            options=test_classes,
                            index=test_default_idx,
                            key="res_pairwise_auroc_test_class",
                            format_func=lambda c: "All known classes" if str(c).lower() == "all" else f"Class {c}",
                        )
                    if str(train_cls).lower() != "all" and int(train_cls) == int(test_cls):
                        st.info("Same-class pairwise AUROC is undefined. Select a different test class.")
                    else:
                        metric_title = f"Pairwise AUROC (%) - train class {train_cls} vs test class {test_cls}"
                        _render_posthoc_auroc_layout_tabs(metric_title, pairwise_classes=(train_cls, test_cls))
            else:
                _render_metric_layout_tabs(_m_key, _m_title, lower_is_better=_m_lower)

        elif selected_table_category == "Closed Set Accuracy":
            _render_metric_layout_tabs("cs_accuracy", "CS accuracy (%)", lower_is_better=False)

        elif selected_table_category == "Time":
            _render_metric_layout_tabs("wall_time", "Wall time (queue wall-clock per run)", lower_is_better=False)

        elif selected_table_category == "Factor variation":
            st.caption(
                "Which hyperparameters move the chosen metric: pairwise mean difference across matched configurations "
                "(same everything except the factor being compared)."
            )
            _PAIR_METRIC_OPTIONS = {
                "AUROC": ("auroc", "AUROC (%)"),
                "CS accuracy": ("cs_accuracy", "CS accuracy (%)"),
                "OS accuracy": ("os_accuracy", "OS accuracy (%)"),
            }
            selected_pair_metric_label = st.radio(
                "Metric",
                options=list(_PAIR_METRIC_OPTIONS.keys()),
                horizontal=True,
                key="res_tables_factor_pair_metric",
            )
            pair_metric_key, pair_metric_title = _PAIR_METRIC_OPTIONS[selected_pair_metric_label]
            st.caption(
                f"Each cell (row A, col B) is **mean({pair_metric_title} at B − {pair_metric_title} at A)** over configurations "
                "that match on every other dimension. "
                "Transpose cells show the negated mean; diagonal is empty."
            )

            # Same factor order and labels as `_TABLE_DIMS` (Tables / OSR layouts); no epochs tab.
            _FACTOR_PAIR_DIMS = [
                ("method", "Method"),
                ("dataset", "Dataset"),
                ("known_count", "Known classes"),
                ("known_variant", "Known variant"),
                ("model", "Model"),
                ("optimizer", "Optimizer"),
                ("batch_size", "BS"),
                ("cd_lr", "LR"),
                ("weight_decay", "WD"),
            ]

            def _factor_level_value(dim: str, method, dataset, known_folder, cfg_tuple):
                model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = cfg_tuple
                if dim == "method":
                    return _display_method(method, current_ws_ana)
                if dim == "dataset":
                    return dataset
                if dim == "known_count":
                    return int(_n_known_from_folder(known_folder))
                if dim == "known_variant":
                    return _known_variant_from_folder(known_folder)
                if dim == "known_folder":
                    return known_folder
                if dim == "model":
                    return _canonical_model_name(model)
                if dim == "optimizer":
                    return str(optimizer).strip().lower()
                if dim == "batch_size":
                    return int(batch_size)
                if dim == "cd_lr":
                    return round(float(cd_lr), 12)
                if dim == "weight_decay":
                    return round(float(weight_decay), 12)
                if dim == "momentum":
                    return round(float(momentum), 12)
                if dim == "epochs":
                    return int(epochs)
                return None

            def _signature_without_factor(dim: str, method, dataset, known_folder, cfg_tuple):
                model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = cfg_tuple
                parts = {
                    "method": method,
                    "dataset": dataset,
                    "known_count": int(_n_known_from_folder(known_folder)),
                    "known_variant": _known_variant_from_folder(known_folder),
                    "model": _canonical_model_name(model),
                    "optimizer": str(optimizer).strip().lower(),
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "cd_lr": round(float(cd_lr), 12),
                    "weight_decay": round(float(weight_decay), 12),
                    "momentum": round(float(momentum), 12),
                }
                if dim not in parts:
                    raise KeyError(dim)
                del parts[dim]
                return tuple(sorted(parts.items()))

            def _render_factor_pair_matrix(factor_dim: str, factor_title: str):
                if not ana_data or not rr:
                    st.caption("No data.")
                    return
                level_metric = defaultdict(dict)
                dup_seen = False
                for cfg_key, key_metrics in ana_data.items():
                    model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                    if (model, optimizer) not in _model_opt_sel:
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    if _wd_sel and weight_decay not in _wd_sel:
                        continue
                    if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                        continue
                    if _epoch_sel and int(epochs) not in set(_epoch_sel):
                        continue
                    cfg_tuple = (model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum)
                    for (method, dataset, known_folder), metrics in key_metrics.items():
                        if (
                            not _method_matches_selection(method, _method_sel, current_ws_ana)
                            or dataset not in _dataset_sel
                            or _canonical_known_preset_key(known_folder) not in _known_sel
                        ):
                            continue
                        mean_m, _, _ = rr.unpack_aggregate_seeds(metrics.get(pair_metric_key, []))
                        if mean_m is None:
                            continue
                        fv = _factor_level_value(
                            factor_dim, method, dataset, known_folder, cfg_tuple
                        )
                        sig = _signature_without_factor(factor_dim, method, dataset, known_folder, cfg_tuple)
                        if fv in level_metric[sig]:
                            dup_seen = True
                        level_metric[sig][fv] = float(mean_m)

                if dup_seen:
                    st.caption("Note: duplicate signature+level rows were collapsed (last wins).")

                levels = sorted(
                    {fv for m in level_metric.values() for fv in m},
                    key=lambda v: (str(type(v)), str(v)),
                )
                if len(levels) < 2:
                    st.info(f"Need at least two distinct {factor_title} levels under current filters.")
                    return

                mat = []
                for row_lv in levels:
                    row_out = {"": str(row_lv)}
                    for col_lv in levels:
                        if row_lv == col_lv:
                            row_out[str(col_lv)] = "—"
                            continue
                        deltas = []
                        for _sig, fac_map in level_metric.items():
                            if row_lv in fac_map and col_lv in fac_map:
                                deltas.append(float(fac_map[col_lv]) - float(fac_map[row_lv]))
                        if not deltas:
                            row_out[str(col_lv)] = "—"
                        else:
                            mu = float(np.mean(deltas))
                            sd = float(np.std(deltas, ddof=0)) if len(deltas) > 1 else 0.0
                            if pair_metric_key == "auroc":
                                mu *= 100.0
                                sd *= 100.0
                            row_out[str(col_lv)] = f"{mu:.4f} ± {sd:.4f} (n={len(deltas)})"
                    mat.append(row_out)

                df_pair = pd.DataFrame(mat)
                st.markdown(f"#### {factor_title} pairwise Δ ({pair_metric_title})")
                # Per-column: bold header row; bold row-label column; highlight largest mean Δ in each numeric column.
                _pair_style = _style_bold_max(df_pair, id_col="").set_table_styles(
                    [
                        {"selector": "thead th", "props": [("font-weight", "bold")]},
                        {"selector": "tbody td:nth-child(1)", "props": [("font-weight", "bold")]},
                    ],
                    overwrite=False,
                )
                st.dataframe(_pair_style, use_container_width=True, hide_index=True)

            factor_tabs = st.tabs([lbl for _, lbl in _FACTOR_PAIR_DIMS])
            for ti, (fdim, flbl) in enumerate(_FACTOR_PAIR_DIMS):
                with factor_tabs[ti]:
                    _render_factor_pair_matrix(fdim, flbl)

        elif selected_table_category == "Target Relationships":
            st.caption("Cell value is Spearman rho and pairwise inversion rate between the selected target pair across matched configurations in each cell.")
            pair_options = {
                "AUROC x CS acc": ("auroc", "cs_accuracy"),
                "AUROC x OSCR": ("auroc", "oscr"),
                "AUROC x OS acc": ("auroc", "os_accuracy"),
            }
            pair_label = st.radio(
                "Target pair",
                options=list(pair_options.keys()),
                horizontal=True,
                key="res_tables_target_pair_selector",
            )
            left_metric, right_metric = pair_options[pair_label]

            rows_rel = []
            for cfg_key, key_metrics in (ana_data or {}).items():
                model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                if (model, optimizer) not in _model_opt_sel:
                    continue
                if _bs_sel and batch_size not in _bs_sel:
                    continue
                if _lr_sel and cd_lr not in _lr_sel:
                    continue
                if _wd_sel and weight_decay not in _wd_sel:
                    continue
                if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                    continue
                for (method, dataset, known_folder), metrics in key_metrics.items():
                    if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel or _canonical_known_preset_key(known_folder) not in _known_sel:
                        continue
                    v_left = rr.unpack_aggregate_seeds(metrics.get(left_metric, []))[0]
                    v_right = rr.unpack_aggregate_seeds(metrics.get(right_metric, []))[0]
                    if v_left is None or v_right is None:
                        continue
                    rows_rel.append(
                        {
                            "method": _display_method(method, current_ws_ana),
                            "dataset": dataset,
                            "known_count": _n_known_from_folder(known_folder),
                            "known_variant": _known_variant_from_folder(known_folder),
                            "model": _canonical_model_name(model),
                            "optimizer": optimizer,
                            "epochs": epochs,
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
                            "weight_decay": weight_decay,
                            "auroc": float(v_left) if left_metric == "auroc" else float(rr.unpack_aggregate_seeds(metrics.get("auroc", []))[0] or np.nan),
                            left_metric: float(v_left),
                            right_metric: float(v_right),
                        }
                    )
            if not rows_rel:
                st.info("No target relationship rows found under current filters.")
            else:
                rel_df = pd.DataFrame(rows_rel)
                if "known_variant" not in rel_df.columns:
                    rel_df["known_variant"] = "default"
                row_dim, col_dims = _factor_tabs()

                def _spearman_relaxed(x: pd.Series, y: pd.Series):
                    xv = pd.to_numeric(x, errors="coerce")
                    yv = pd.to_numeric(y, errors="coerce")
                    sub = pd.DataFrame({"x": xv, "y": yv}).dropna()
                    n = int(len(sub))
                    if n < 2 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
                        return np.nan, np.nan, n
                    rho, p_val = _insights._safe_pair_corr(sub["x"], sub["y"], "spearman")
                    return rho, p_val, n

                def _inversion_rate(x: pd.Series, y: pd.Series):
                    xv = pd.to_numeric(x, errors="coerce")
                    yv = pd.to_numeric(y, errors="coerce")
                    sub = pd.DataFrame({"x": xv, "y": yv}).dropna()
                    if len(sub) < 2:
                        return np.nan, 0
                    xs = sub["x"].to_numpy(dtype=float)
                    ys = sub["y"].to_numpy(dtype=float)
                    discordant = 0
                    comparable = 0
                    for i in range(len(sub) - 1):
                        dx = xs[i] - xs[i + 1:]
                        dy = ys[i] - ys[i + 1:]
                        prod = dx * dy
                        valid = prod != 0
                        comparable += int(valid.sum())
                        discordant += int((prod < 0).sum())
                    if comparable == 0:
                        return np.nan, 0
                    return float(discordant / comparable), comparable

                def _fmt_rel_cell(rho, p_val, n):
                    if not np.isfinite(rho) or n < 2:
                        return "?"
                    warn = "*" if n < 4 else ""
                    p_txt = f", p={p_val:.3g}" if np.isfinite(p_val) else ""
                    return f"{rho:.3f} (n={n}{warn}{p_txt})"

                def _fmt_inv_cell(rate, n):
                    if not np.isfinite(rate) or n < 1:
                        return "?"
                    return f"{rate:.3f} (n={n})"

                def _style_target_spearman(df_in, id_col):
                    def _parse_rho(cell):
                        if pd.isna(cell):
                            return None
                        s = str(cell).strip()
                        if s in {"", "?"}:
                            return None
                        try:
                            return float(s.split()[0])
                        except Exception:
                            return None

                    num = pd.DataFrame(index=df_in.index)
                    for c in df_in.columns:
                        if c == id_col:
                            continue
                        num[c] = df_in[c].map(_parse_rho)

                    abs_num = num.abs()
                    col_best = {c: abs_num[c].max(skipna=True) for c in abs_num.columns}
                    styles = pd.DataFrame("", index=df_in.index, columns=df_in.columns)
                    for c in num.columns:
                        best_abs = col_best.get(c)
                        if best_abs is None or not np.isfinite(best_abs):
                            continue
                        for idx in df_in.index:
                            val = num.at[idx, c]
                            if val is None or not np.isfinite(val):
                                continue
                            parts = []
                            if abs(val) == best_abs:
                                parts.append("font-weight:700")
                            if val > 0:
                                parts.append("color:#16a34a")
                            elif val < 0:
                                parts.append("color:#dc2626")
                            styles.at[idx, c] = "; ".join(parts)
                    return styles

                low_n_seen = False
                col_tabs = st.tabs([lbl for _, lbl in col_dims])
                for i, (col_dim, _col_lbl) in enumerate(col_dims):
                    with col_tabs[i]:
                        row_vals = sorted(rel_df[row_dim].dropna().unique().tolist(), key=lambda v: str(v))
                        col_vals = sorted(rel_df[col_dim].dropna().unique().tolist(), key=lambda v: str(v))
                        if not row_vals or not col_vals:
                            st.info("No rows matched this layout.")
                            continue

                        rho_rows = []
                        inv_rows = []
                        valid_cells = 0
                        for rv in row_vals:
                            rho_row = {row_dim: str(rv)}
                            inv_row = {row_dim: str(rv)}
                            for cv in col_vals:
                                sub = rel_df[(rel_df[row_dim] == rv) & (rel_df[col_dim] == cv)]
                                rho, p_val, n = _spearman_relaxed(sub[left_metric], sub[right_metric])
                                inv_rate, inv_n = _inversion_rate(sub[left_metric], sub[right_metric])
                                clbl = str(cv)
                                rho_row[clbl] = _fmt_rel_cell(rho, p_val, n)
                                inv_row[clbl] = _fmt_inv_cell(inv_rate, inv_n)
                                if n and n < 4:
                                    low_n_seen = True
                                if np.isfinite(rho):
                                    valid_cells += 1
                            rho_rows.append(rho_row)
                            inv_rows.append(inv_row)

                        if valid_cells == 0:
                            st.info("No cells had enough paired variation for this layout.")
                            continue

                        st.markdown("### Spearman Table")
                        rho_df = pd.DataFrame(rho_rows)
                        st.dataframe(rho_df.style.apply(_style_target_spearman, axis=None, id_col=row_dim), use_container_width=True, hide_index=True)

                        st.markdown("### Pairwise inversion rate")
                        inv_df = pd.DataFrame(inv_rows)
                        st.dataframe(inv_df, use_container_width=True, hide_index=True)

                if low_n_seen:
                    st.warning("Some cells use low sample count (n<4, marked with *). Spearman is still computed but may be unstable.")

        elif selected_table_category == "Circuit Analysis":
            cdf = _build_circuit_layer_df(
                result_dir=result_dir,
                method_sel=_method_sel,
                dataset_sel=_dataset_sel,
                known_sel=_known_sel,
                model_opt_sel=_model_opt_sel,
                epoch_sel=_epoch_sel,
                workspace_key=current_ws_ana,
            )
            if cdf is None or cdf.empty:
                st.info("No circuit analysis rows found. Run `run_circuit.bat` (or `circuit_analysis.py`) first.")
            else:
                row_dim, col_dims = _factor_tabs()
                col_tabs = st.tabs([lbl for _, lbl in col_dims])
                for i, (col_dim, _col_lbl) in enumerate(col_dims):
                    with col_tabs[i]:
                        layer_ids = sorted(
                            [int(v) for v in cdf["layer_index"].dropna().unique().tolist() if str(v).isdigit()]
                        )
                        if not layer_ids:
                            st.info("No layer-wise circuit rows for current filters.")
                            continue
                        layer_tabs = st.tabs([f"Layer {li}" for li in layer_ids])
                        metric_cols = [
                            "known_test_mean_similarity_to_dense",
                            "unknown_test_mean_similarity_to_dense",
                            "known_minus_unknown_mean_gap",
                            "num_dense_clusters",
                            "num_clusters",
                            "noise_points",
                            "gate_dim",
                        ]
                        for j, lid in enumerate(layer_ids):
                            with layer_tabs[j]:
                                ldf = cdf[cdf["layer_index"] == lid].copy()
                                _render_grouped_metric_df(ldf, metric_cols, row_dim=row_dim, col_dim=col_dim)

        elif selected_table_category == "Geometric Analysis":
            gdf, gerr = _build_geometry_analytics_df(
                result_dir,
                ana_data,
                _method_sel,
                _dataset_sel,
                _known_sel,
                _model_opt_sel,
                _epoch_sel,
                _bs_sel,
                _lr_sel,
                _wd_sel,
                _mom_sel,
                current_ws_ana,
            )
            if gerr:
                st.warning(gerr)
            elif gdf is None or gdf.empty:
                st.info("No geometric rows found for the current filters.")
            else:
                row_dim, col_dims = _factor_tabs()
                col_tabs = st.tabs([lbl for _, lbl in col_dims])
                pen_cols = [c for c in gdf.columns if c.startswith("penultimate__")]
                log_cols = [c for c in gdf.columns if c.startswith("logits__")]
                dino_cols = [c for c in gdf.columns if c.startswith("dino__") and not c.startswith("dino_penultimate__")]
                dino_pen_cols = [c for c in gdf.columns if c.startswith("dino_penultimate__")]
                for i, (col_dim, _col_lbl) in enumerate(col_dims):
                    with col_tabs[i]:
                        space_tabs = st.tabs(["Penultimate", "Logits", "DINO", "DINO/Penultimate"])
                        with space_tabs[0]:
                            _render_grouped_metric_df(gdf, pen_cols, row_dim=row_dim, col_dim=col_dim)
                        with space_tabs[1]:
                            _render_grouped_metric_df(gdf, log_cols, row_dim=row_dim, col_dim=col_dim)
                        with space_tabs[2]:
                            _render_grouped_metric_df(gdf, dino_cols, row_dim=row_dim, col_dim=col_dim)
                        with space_tabs[3]:
                            _render_grouped_metric_df(gdf, dino_pen_cols, row_dim=row_dim, col_dim=col_dim)

    if selected_results_subpage == "Graphs":
        filtered = [
            e
            for e in graph_entries
            if _method_matches_selection(e[0], _method_sel, current_ws_ana)
            and e[1] in _dataset_sel
            and _canonical_known_preset_key(e[2]) in _known_sel
            and (e[3], e[4]) in _model_opt_sel
            and _epoch_sel_matches_canonical(e[1], e[5], _epoch_sel)
        ]
        filtered = [e for e in filtered if e[8] is not None]

        _GRAPH_FACTOR_OPTIONS = {
            "Method": "method",
            "Dataset": "dataset",
            "Known preset": "known",
            "Model": "model",
            "Optimizer": "optimizer",
            "Batch size": "batch_size",
            "Learning rate": "cd_lr",
            "Weight decay": "weight_decay",
        }
        st.markdown("#### Graph comparison grouping")
        graph_sort_label = st.radio(
            "Compare by factor",
            options=list(_GRAPH_FACTOR_OPTIONS.keys()),
            key="results_graphs_sort_by",
            horizontal=True,
        )
        _graph_factor_key = _GRAPH_FACTOR_OPTIONS[graph_sort_label]
        show_graph_debug = st.checkbox(
            "Show graph grouping debug",
            value=False,
            key="results_graphs_show_debug",
            help="Display grouped factor values per subsection to verify grouping behavior.",
        )
        sub_loss_val, sub_cm, sub_ku_auroc, sub_trend = st.tabs([
            "Loss & validation",
            "Confusion matrix",
            "Known/Unknown AUROC matrix",
            "Result trend",
        ])

        _graph_hp_cache = {}

        def _fmt_graph_hp(v, kind):
            if v is None:
                return "NA"
            try:
                if kind == "cd_lr":
                    return f"{float(v):.2e}"
                if kind in ("weight_decay", "momentum"):
                    return f"{float(v):.3g}"
            except Exception:
                return str(v)
            return str(v)

        def _hp_tokens_from_run_path(run_root: Path):
            """
            Parse HP segments from saved run layout:
              .../hparams/batch_size_64/lr_0.01/weight_decay_0/...
            Prefer path tokens over JSON when both exist (path is unique per run directory).
            """
            out = {"batch_size": None, "cd_lr": None, "weight_decay": None}
            try:
                for part in run_root.parts:
                    if part.startswith("batch_size_"):
                        m = re.match(r"^batch_size_(\d+)$", part)
                        if m:
                            out["batch_size"] = int(m.group(1))
                    elif part.startswith("lr_") and not part.startswith("ssl_lr_"):
                        raw = part[3:]
                        if raw:
                            try:
                                out["cd_lr"] = float(raw)
                            except ValueError:
                                out["cd_lr"] = raw
                    elif part.startswith("weight_decay_"):
                        raw = part[len("weight_decay_") :]
                        if raw:
                            try:
                                out["weight_decay"] = float(raw)
                            except ValueError:
                                out["weight_decay"] = raw
            except Exception:
                pass
            return out

        def _sort_scalar(v):
            if v is None:
                return (1, "")
            try:
                return (0, float(v))
            except Exception:
                return (0, str(v))

        def _read_graph_hp(entry):
            seed = entry[6]
            artifact = Path(entry[7] or entry[8]) if (entry[7] or entry[8]) else None
            if artifact is None:
                return {"batch_size": None, "cd_lr": None, "weight_decay": None, "momentum": None}
            run_root = artifact.parent.parent
            cache_key = (str(run_root.resolve()), int(seed))
            if cache_key in _graph_hp_cache:
                return _graph_hp_cache[cache_key]
            hp_path = _hp_tokens_from_run_path(run_root)
            hp = {"batch_size": None, "cd_lr": None, "weight_decay": None, "momentum": None}
            hp.update(hp_path)
            try:
                result_json_path = run_root / "result_json" / f"results_seed_{seed}.json"
                if result_json_path.is_file():
                    with open(result_json_path, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    for k in ("batch_size", "cd_lr", "weight_decay", "momentum"):
                        if hp.get(k) is None and payload.get(k) is not None:
                            hp[k] = payload.get(k)
            except Exception:
                pass
            _graph_hp_cache[cache_key] = hp
            return hp

        def _entry_field(entry, key):
            if key == "method":
                return entry[0]
            if key == "dataset":
                return entry[1]
            if key == "known":
                return entry[2]
            if key == "model":
                return entry[3]
            if key == "optimizer":
                return entry[4]
            if key == "epochs":
                return entry[5]
            if key == "seed":
                return entry[6]
            hp = _read_graph_hp(entry)
            return hp.get(key)

        _all_graph_dims = [
            "method",
            "dataset",
            "known",
            "model",
            "optimizer",
            "batch_size",
            "cd_lr",
            "weight_decay",
        ]
        _group_base_dims = [
            "method",
            "dataset",
            "known",
            "model",
            "optimizer",
            "batch_size",
            "cd_lr",
            "weight_decay",
        ]

        def _group_graph_entries(entries):
            fixed_dims = [d for d in _group_base_dims if d != _graph_factor_key]
            grouped = defaultdict(list)
            for e in entries:
                gk = tuple(_entry_field(e, d) for d in fixed_dims)
                grouped[gk].append(e)
            sorted_group_keys = sorted(grouped.keys(), key=lambda gk: tuple(str(v) for v in gk))
            out = []
            for gk in sorted_group_keys:
                rows = sorted(
                    grouped[gk],
                    key=lambda e: (
                        _sort_scalar(_entry_field(e, _graph_factor_key)),
                        _sort_scalar(_entry_field(e, "method")),
                        _sort_scalar(_entry_field(e, "dataset")),
                        _sort_scalar(_entry_field(e, "known")),
                        _sort_scalar(_entry_field(e, "model")),
                        _sort_scalar(_entry_field(e, "optimizer")),
                        _sort_scalar(_entry_field(e, "epochs")),
                        _sort_scalar(_entry_field(e, "seed")),
                    ),
                )
                out.append((fixed_dims, gk, rows))
            return out

        def _group_header(fixed_dims, gk):
            kv = dict(zip(fixed_dims, gk))
            return (
                f"{kv.get('method')} | {kv.get('dataset')} | {kv.get('known')} | "
                f"{kv.get('model')}/{kv.get('optimizer')} | bs={kv.get('batch_size')} | "
                f"lr={_fmt_graph_hp(kv.get('cd_lr'), 'cd_lr')} | wd={_fmt_graph_hp(kv.get('weight_decay'), 'weight_decay')}"
            )

        with sub_loss_val:
            st.caption("Train loss + validation curves are in the same PNG. Use **sidebar** filters.")
            if not filtered:
                st.info("No loss/validation PNG graphs found for the selected filters.")
            else:
                grouped_loss = _group_graph_entries(filtered)
                if show_graph_debug:
                    vals = sorted(
                        {
                            _fmt_graph_hp(_entry_field(e, _graph_factor_key), _graph_factor_key)
                            for e in filtered
                        }
                    )
                    lr_raw = [_entry_field(e, "cd_lr") for e in filtered]
                    bs_raw = [_entry_field(e, "batch_size") for e in filtered]
                    lr_counts = Counter(lr_raw)
                    bs_counts = Counter(bs_raw)
                    st.info(
                        f"[Debug] Loss/validation: {len(filtered)} graph(s), {len(grouped_loss)} subsection(s), "
                        f"factor={graph_sort_label}, values={vals} | "
                        f"lr_counts={dict(sorted(lr_counts.items(), key=lambda kv: str(kv[0])))} | "
                        f"bs_counts={dict(sorted(bs_counts.items(), key=lambda kv: str(kv[0])))}"
                    )
                for gi, (fixed_dims, gk, rows) in enumerate(grouped_loss, start=1):
                    st.markdown(f"### Subsection {gi}: {_group_header(fixed_dims, gk)}")
                    st.caption(f"Varying factor: **{graph_sort_label}**")
                    if show_graph_debug:
                        sec_vals = [
                            _fmt_graph_hp(_entry_field(e, _graph_factor_key), _graph_factor_key)
                            for e in rows
                        ]
                        st.caption(f"[Debug] Subsection {gi} values: {sec_vals}")
                    for entry in rows:
                        method, dataset, known, model, optimizer, epochs, seed, json_path, png_path = entry
                        factor_val = _entry_field(entry, _graph_factor_key)
                        factor_txt = _fmt_graph_hp(factor_val, _graph_factor_key)
                        path = png_path
                        st.markdown(
                            f"**{graph_sort_label}={factor_txt}** | {method} | {dataset} | {known} | "
                            f"{model}/{optimizer} | epochs_{epochs} | seed {seed}"
                        )
                        try:
                            st.image(path, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")
        with sub_cm:
            st.caption("Confusion matrix PNGs use **sidebar** filters.")
            filtered_cm = [
                e
                for e in cm_entries
                if _method_matches_selection(e[0], _method_sel, current_ws_ana)
                and e[1] in _dataset_sel
                and _canonical_known_preset_key(e[2]) in _known_sel
                and (e[3], e[4]) in _model_opt_sel
                and _epoch_sel_matches_canonical(e[1], e[5], _epoch_sel)
            ]
            filtered_cm = [e for e in filtered_cm if e[8] is not None]
            if not filtered_cm:
                st.info("No confusion matrix PNGs found for the selected filters.")
            else:
                grouped_cm = _group_graph_entries(filtered_cm)
                if show_graph_debug:
                    vals = sorted(
                        {
                            _fmt_graph_hp(_entry_field(e, _graph_factor_key), _graph_factor_key)
                            for e in filtered_cm
                        }
                    )
                    lr_raw = [_entry_field(e, "cd_lr") for e in filtered_cm]
                    bs_raw = [_entry_field(e, "batch_size") for e in filtered_cm]
                    lr_counts = Counter(lr_raw)
                    bs_counts = Counter(bs_raw)
                    st.info(
                        f"[Debug] Confusion matrix: {len(filtered_cm)} graph(s), {len(grouped_cm)} subsection(s), "
                        f"factor={graph_sort_label}, values={vals} | "
                        f"lr_counts={dict(sorted(lr_counts.items(), key=lambda kv: str(kv[0])))} | "
                        f"bs_counts={dict(sorted(bs_counts.items(), key=lambda kv: str(kv[0])))}"
                    )
                for gi, (fixed_dims, gk, rows) in enumerate(grouped_cm, start=1):
                    st.markdown(f"### Subsection {gi}: {_group_header(fixed_dims, gk)}")
                    st.caption(f"Varying factor: **{graph_sort_label}**")
                    if show_graph_debug:
                        sec_vals = [
                            _fmt_graph_hp(_entry_field(e, _graph_factor_key), _graph_factor_key)
                            for e in rows
                        ]
                        st.caption(f"[Debug] Subsection {gi} values: {sec_vals}")
                    for entry in rows:
                        method, dataset, known, model, optimizer, epochs, seed, json_path, png_path = entry
                        factor_val = _entry_field(entry, _graph_factor_key)
                        factor_txt = _fmt_graph_hp(factor_val, _graph_factor_key)
                        path = png_path
                        st.markdown(
                            f"**{graph_sort_label}={factor_txt}** | {method} | {dataset} | {known} | "
                            f"{model}/{optimizer} | epochs_{epochs} | seed {seed}"
                        )
                        try:
                            st.image(path, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")
        with sub_ku_auroc:
            st.caption("Known/Unknown AUROC matrix PNGs use **sidebar** filters.")
            filtered_ku = [
                e
                for e in ku_auroc_entries
                if _method_matches_selection(e[0], _method_sel, current_ws_ana)
                and e[1] in _dataset_sel
                and _canonical_known_preset_key(e[2]) in _known_sel
                and (e[3], e[4]) in _model_opt_sel
                and _epoch_sel_matches_canonical(e[1], e[5], _epoch_sel)
            ]
            filtered_ku = [e for e in filtered_ku if e[8] is not None]
            if not filtered_ku:
                st.info("No Known/Unknown AUROC matrix PNGs found for the selected filters.")
            else:
                grouped_ku = _group_graph_entries(filtered_ku)
                if show_graph_debug:
                    vals = sorted(
                        {
                            _fmt_graph_hp(_entry_field(e, _graph_factor_key), _graph_factor_key)
                            for e in filtered_ku
                        }
                    )
                    lr_raw = [_entry_field(e, "cd_lr") for e in filtered_ku]
                    bs_raw = [_entry_field(e, "batch_size") for e in filtered_ku]
                    lr_counts = Counter(lr_raw)
                    bs_counts = Counter(bs_raw)
                    st.info(
                        f"[Debug] Known/Unknown AUROC matrix: {len(filtered_ku)} graph(s), "
                        f"{len(grouped_ku)} subsection(s), factor={graph_sort_label}, values={vals} | "
                        f"lr_counts={dict(sorted(lr_counts.items(), key=lambda kv: str(kv[0])))} | "
                        f"bs_counts={dict(sorted(bs_counts.items(), key=lambda kv: str(kv[0])))}"
                    )
                for gi, (fixed_dims, gk, rows) in enumerate(grouped_ku, start=1):
                    st.markdown(f"### Subsection {gi}: {_group_header(fixed_dims, gk)}")
                    st.caption(f"Varying factor: **{graph_sort_label}**")
                    if show_graph_debug:
                        sec_vals = [
                            _fmt_graph_hp(_entry_field(e, _graph_factor_key), _graph_factor_key)
                            for e in rows
                        ]
                        st.caption(f"[Debug] Subsection {gi} values: {sec_vals}")
                    for entry in rows:
                        method, dataset, known, model, optimizer, epochs, seed, json_path, png_path = entry
                        factor_val = _entry_field(entry, _graph_factor_key)
                        factor_txt = _fmt_graph_hp(factor_val, _graph_factor_key)
                        path = png_path
                        st.markdown(
                            f"**{graph_sort_label}={factor_txt}** | {method} | {dataset} | {known} | "
                            f"{model}/{optimizer} | epochs_{epochs} | seed {seed}"
                        )
                        try:
                            st.image(path, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")
        with sub_trend:
            st.caption("Results trend uses **sidebar** filters. One curve per (method, dataset). X = number of known classes, Y = metric.")
            if not ana_data or not ana_configs or go is None:
                st.caption("No data or Plotly not available.")
            elif not _model_opt_sel or not _epoch_sel:
                st.caption("Select at least one Model and Optimizer in the **sidebar**, then **Apply filters**.")
            else:
                model_trend, opt_trend = _model_opt_sel[0]
                if _dataset_sel:
                    ep_trend = canonical_epoch_for_dataset(sorted(_dataset_sel)[0])
                else:
                    ep_trend = _epoch_sel[0] if _epoch_sel else None
                key_trend = None
                if ep_trend is not None:
                    for ck in ana_data:
                        m, o, ep, *_rest = _unpack_result_cfg_key(ck)
                        if m is None:
                            continue
                        if (m, o) == (model_trend, opt_trend) and int(ep) == int(ep_trend):
                            key_trend = ck
                            break
                if key_trend and key_trend in ana_data:
                    key_metrics = ana_data[key_trend]
                    acc_points = defaultdict(list)
                    auroc_points = defaultdict(list)
                    for (method, dataset, known_folder), metrics in key_metrics.items():
                        if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel or _canonical_known_preset_key(known_folder) not in _known_sel:
                            continue
                        n_known = _n_known_from_folder(known_folder)
                        vals_acc = metrics.get("cs_accuracy", [])
                        vals_auroc = metrics.get("auroc", [])
                        mean_acc, _, _ = rr.unpack_aggregate_seeds(vals_acc) if rr else (None, None, 0)
                        mean_auroc, _, _ = rr.unpack_aggregate_seeds(vals_auroc) if rr else (None, None, 0)
                        if mean_acc is not None:
                            acc_points[(method, dataset)].append((n_known, mean_acc))
                        if mean_auroc is not None:
                            auroc_points[(method, dataset)].append((n_known, mean_auroc))
                    colors = ["#4a9eff", "#2ecc71", "#e74c3c", "#9b59b6", "#1abc9c", "#f39c12", "#e91e63", "#00bcd4"]
                    fig_acc = go.Figure()
                    fig_auroc = go.Figure()
                    for idx, (method, dataset) in enumerate(sorted(acc_points.keys(), key=lambda x: (x[0], x[1]))):
                        pts = sorted(acc_points[(method, dataset)], key=lambda p: p[0])
                        if pts:
                            fig_acc.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=f"{method} | {dataset}", line=dict(color=colors[idx % len(colors)])))
                        pts_auroc = sorted(auroc_points.get((method, dataset), []), key=lambda p: p[0])
                        if pts_auroc:
                            fig_auroc.add_trace(
                                go.Scatter(
                                    x=[p[0] for p in pts_auroc],
                                    y=[p[1] * 100.0 for p in pts_auroc],
                                    mode="lines+markers",
                                    name=f"{method} | {dataset}",
                                    line=dict(color=colors[idx % len(colors)]),
                                )
                            )
                    fig_acc.update_layout(title="CS accuracy (%) vs number of known classes", xaxis_title="Number of known classes", yaxis_title="CS accuracy (%)", template="plotly_dark", height=420, margin=dict(t=50, b=50))
                    fig_auroc.update_layout(title="AUROC (%) vs number of known classes", xaxis_title="Number of known classes", yaxis_title="AUROC (%)", template="plotly_dark", height=420, margin=dict(t=50, b=50))
                    if fig_acc.data:
                        st.plotly_chart(fig_acc, use_container_width=True)
                    else:
                        st.caption("No CS-accuracy points for selected sidebar filters.")
                    if fig_auroc.data:
                        st.plotly_chart(fig_auroc, use_container_width=True)
                    else:
                        st.caption("No AUROC points for selected sidebar filters.")
                    st.caption(f"Trend for **{model_trend} / {opt_trend}** at **epochs_{ep_trend}**. Change Model or Optimizer in the sidebar to see others.")
                else:
                    st.caption("No data for the first selected Model, Optimizer, and Epoch. Adjust **sidebar** selection.")
    if selected_results_subpage == "Insights":
        insights_views = [
            "Experimental Relationships",
            "Geometric Relationships",
            "Circuit Relationships",
        ]
        selected_insights_view = st.radio(
            "Insights subpage",
            options=insights_views,
            horizontal=True,
            key="results_insights_subpage_selector",
        )
        st.caption(
            "**Insight targets** are limited to **AUROC**, **CS accuracy**, and **OS accuracy**; use **Tables** for AUPR, FPR95, OSCR, UK acc, etc."
        )
        if selected_insights_view == "Experimental Relationships":
            st.caption(
                "Experimental relationships use **sidebar** filters (Method, Dataset, Known set, Model, Optimizer)."
            )
            if not ana_data or not ana_configs:
                st.caption("No data.")
            else:
                rows_flat = []
                for cfg_key, key_metrics in ana_data.items():
                    model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = _unpack_result_cfg_key(cfg_key)
                    if (model, optimizer) not in _model_opt_sel:
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    if _wd_sel and weight_decay not in _wd_sel:
                        continue
                    if optimizer == "sgd" and _mom_sel and momentum not in _mom_sel:
                        continue
                    for (method, dataset, known_folder), metrics in key_metrics.items():
                        if (not _method_matches_selection(method, _method_sel, current_ws_ana)) or dataset not in _dataset_sel or _canonical_known_preset_key(known_folder) not in _known_sel:
                            continue
                        for metric_key_insights in _insights.INSIGHTS_CORE_METRIC_KEYS:
                            vals = metrics.get(metric_key_insights, [])
                            if not vals:
                                continue
                            mean, std, n = rr.unpack_aggregate_seeds(vals)
                            if mean is None:
                                continue
                            rows_flat.append(
                                {
                                    "method": _display_method(method, current_ws_ana),
                                    "dataset": dataset,
                                    "known": known_folder,
                                    "known_count": _n_known_from_folder(known_folder),
                                    "model": model,
                                    "optimizer": optimizer,
                                    "epochs": epochs,
                                    "batch_size": batch_size,
                                    "cd_lr": cd_lr,
                                    "weight_decay": weight_decay,
                                    "momentum": momentum,
                                    "metric": metric_key_insights,
                                    "mean": mean,
                                    "std": std,
                                    "n_seeds": n,
                                }
                            )
                if not rows_flat:
                    st.caption("No metric values for selected filters.")
                else:
                    df_s = pd.DataFrame(rows_flat)
                    runs_df_all = _build_long_runs_df(
                        result_path=result_path,
                        method_sel=_method_sel,
                        dataset_sel=_dataset_sel,
                        known_sel=_known_sel,
                        model_opt_sel=_model_opt_sel,
                        epoch_sel=_epoch_sel,
                        batch_sel=_bs_sel if _bs_sel else None,
                        lr_sel=_lr_sel if _lr_sel else None,
                        workspace_key=current_ws_ana,
                    )
                    _insights.render_main_rankings_content(df_s, runs_df_all)

        elif selected_insights_view == "Geometric Relationships":
            st.caption(
                "Geometric relationships link saved latent-space metrics to result targets under the current sidebar filters."
            )
            geo_df = _build_filtered_geometric_df(
                result_dir=result_dir,
                method_sel=_method_sel,
                dataset_sel=_dataset_sel,
                known_sel=_known_sel,
                model_opt_sel=_model_opt_sel,
                epoch_sel=_epoch_sel,
                workspace_key=current_ws_ana,
            )
            _insights.render_geometric_relationships(geo_df)
        elif selected_insights_view == "Circuit Relationships":
            st.caption(
                "Circuit relationships link saved circuit metrics to result targets under the current sidebar filters."
            )
            geo_df = _build_filtered_geometric_df(
                result_dir=result_dir,
                method_sel=_method_sel,
                dataset_sel=_dataset_sel,
                known_sel=_known_sel,
                model_opt_sel=_model_opt_sel,
                epoch_sel=_epoch_sel,
                workspace_key=current_ws_ana,
            )
            _insights.render_circuit_relationships(geo_df)


