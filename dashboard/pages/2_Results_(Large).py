import json
import hashlib
import re
import sys
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import result_reader as rr
except ImportError:
    rr = None

try:
    from experiments.known_layouts import describe_known_classes as _describe_known_classes
    from experiments.known_layouts import describe_class_name as _describe_class_name
except ImportError:
    _describe_known_classes = None
    _describe_class_name = None

from dashboard.analytics_common import (
    DATASET_DISPLAY_NAMES,
    LARGE_DATASETS_FIXED,
    METHOD_DISPLAY_ORDER as SHARED_METHOD_DISPLAY_ORDER,
    MODEL_DISPLAY_ORDER,
    format_lr_value,
    format_metric_value,
    format_run_cell_mean_std,
    metric_direction_word,
    metric_is_lower_better,
    sort_key_for_order,
)
from experiments.workspaces import MAIN_ABLATION_TO_TRAIN_METHOD, MAIN_METHOD_ALIAS_TO_ABLATION
from dashboard.similarity_ui import discover_custom_model_runs, load_class_similarity_cache

st.set_page_config(page_title="Results (Large) - OSR Dashboard", layout="wide", initial_sidebar_state="expanded")
st.title("Results (Large)")
st.caption(
    "Large-dataset analytics for CIFAR10+100 and MNIST+EMNIST letters. "
    "This page mirrors the small-results workflow, but replaces known-class factors with pool and pool variant."
)

RESULT_DIR_DEFAULT = "results/main_experiments/large"
LARGE_WORKSPACE_CONFIGS = {
    "main_experiments": {
        "label": "Main Experiments",
        "result_dirs": [RESULT_DIR_DEFAULT],
    },
    "hp_ablation": {
        "label": "HP Ablation",
        "result_dirs": ["results/hp_ablation/large"],
    },
    "negative_ablation": {
        "label": "Negative Ablation",
        "result_dirs": ["results/negative_ablation/large"],
    },
    "positive_ablation": {
        "label": "Positive Ablation",
        "result_dirs": ["results/positive_ablation/large"],
    },
}

METRIC_SPECS = [
    ("auroc", "AUROC"),
    ("cs_accuracy", "CS accuracy"),
    ("os_accuracy", "OS accuracy"),
    ("unknown_accuracy", "Unknown accuracy"),
    ("aupr_in", "AUPR In"),
    ("aupr_out", "AUPR Out"),
    ("oscr", "OSCR"),
    ("fpr95", "FPR95"),
    ("os_accuracy_bls", "OS accuracy BLS"),
    ("os_accuracy_evt", "OS accuracy EVT"),
    ("unknown_accuracy_bls", "Unknown accuracy BLS"),
    ("unknown_accuracy_evt", "Unknown accuracy EVT"),
    ("wall_time_seconds", "Wall time"),
]
METRIC_LABELS = {k: v for k, v in METRIC_SPECS}
POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")
POSTHOC_SCORE_LABELS = {"mls": "MLS", "msp": "MSP", "energy": "Energy", "mds": "MDS"}
POSTHOC_SCORE_DEFAULTS = {"mls": True, "msp": True, "energy": True, "mds": False}
POSTHOC_METRIC_KEYS = [f"{base}_{score}" for base in ("auroc", "fpr95", "aupr_in", "aupr_out") for score in POSTHOC_SCORE_NAMES]
CUSTOM_DIVERSITY_RESULT_ROOT = PROJECT_ROOT / "diversity_results"
LARGE_POOL_INSIGHT_CACHE_VERSION = "large_pool_insights_v1"
LARGE_POOL_INSIGHT_CACHE_ROOT = CUSTOM_DIVERSITY_RESULT_ROOT / "derived_insights_cache" / "large_pool_insights"
SEMANTIC_INTER_CACHE_VERSION = "classifier_weight_projection_v3"
SEMANTIC_WITHIN_CACHE_VERSION = "within_pairwise_v1"
SEMANTIC_PAIRWISE_TARGET_SAMPLES = 250
SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES = 500
SEMANTIC_PAIRWISE_RNG_SEED = 0
INTER_CLASS_DIVERSITY_METRICS = {
    "Centroid Euclidean": {"score_col": "euclidean_distance", "lower_is_closer": True, "column": "centroid Euclidean"},
    "Centroid angular": {"score_col": "angular_distance", "lower_is_closer": True, "column": "centroid angular"},
    "Centroid projection score": {"score_col": "centroid_projection_score", "lower_is_closer": False, "column": "centroid projection"},
    "Classifier weight projection": {"score_col": "classifier_weight_projection_score", "lower_is_closer": False, "column": "classifier weight projection"},
}
INTRA_POOL_DINO_METRICS = {
    "Pairwise projection": {"score_col": "pairwise_projection_score", "column": "Within-known inter-class pairwise projection"},
    "Pairwise Euclidean": {"score_col": "pairwise_euclidean_distance", "column": "Within-known inter-class pairwise Euclidean"},
    "Pairwise angular": {"score_col": "pairwise_angular_distance", "column": "Within-known inter-class pairwise angular"},
}
WITHIN_CLASS_DINO_METRICS = {
    "Pairwise projection": {"metric_key": "semantic_pairwise_projection", "column": "Within-known intra-class/pool pairwise projection"},
    "Pairwise Euclidean": {"metric_key": "semantic_pairwise_euclidean", "column": "Within-known intra-class/pool pairwise Euclidean"},
    "Pairwise angular": {"metric_key": "semantic_pairwise_angular", "column": "Within-known intra-class/pool pairwise angular"},
    "Centroid Euclidean": {"metric_key": "semantic_euclidean_to_centroid", "column": "Within-known intra-class/pool centroid Euclidean"},
    "Centroid angular": {"metric_key": "semantic_angular_to_centroid", "column": "Within-known intra-class/pool centroid angular"},
}

CIFAR10_100_POOL_CLASSES = {
    "A": {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "B": {2, 3, 4, 5, 6, 7},
    "C": {0, 1, 8, 9},
    "D": {1, 5, 9},
    "E": {0, 1, 5},
    "F": {3, 5, 9},
    "G": {4, 7, 9},
    "H": {3, 5},
    "I": {4, 7},
    "J": {0, 5},
    "K": {6, 8},
    "L": {1, 9},
    "M": {0, 1},
}
CIFAR10_100_POOL_FAMILIES = {
    "All pools": tuple(CIFAR10_100_POOL_CLASSES.keys()),
    "Vehicle-heavy": ("C", "L", "M"),
    "Animal-heavy": ("B", "H", "I"),
    "Mixed dog": ("D", "E", "F", "J"),
}
POOL_EFFECT_COMPARISONS = [
    ("L", "D", "add dog", "dog", "{automobile, truck} -> {automobile, dog, truck}"),
    ("M", "E", "add dog", "dog", "{airplane, automobile} -> {airplane, automobile, dog}"),
    ("H", "F", "add truck", "truck", "{cat, dog} -> {cat, dog, truck}"),
    ("I", "G", "add truck", "truck", "{deer, horse} -> {deer, horse, truck}"),
    ("J", "E", "add automobile", "automobile", "{airplane, dog} -> {airplane, automobile, dog}"),
]

POOL_SWAP_COMPARISONS = [
    ("D", "F", "automobile -> cat", "replace automobile with cat", "{automobile, dog, truck} -> {cat, dog, truck}"),
    ("L", "M", "truck -> airplane", "replace truck with airplane", "{automobile, truck} -> {airplane, automobile}"),
    ("D", "E", "truck -> airplane", "replace truck with airplane", "{automobile, dog, truck} -> {airplane, automobile, dog}"),
    ("J", "M", "dog -> automobile", "replace dog with automobile", "{airplane, dog} -> {airplane, automobile}"),
    ("H", "J", "cat -> airplane", "replace cat with airplane", "{cat, dog} -> {airplane, dog}"),
]
EFFECT_OVERVIEW_GROUPS = [
    ("add dog", (("L", "D"), ("M", "E"))),
    ("add truck", (("H", "F"), ("I", "G"))),
    ("add automobile", (("J", "E"),)),
    ("swap automobile -> cat", (("D", "F"),)),
    ("swap truck -> airplane", (("L", "M"), ("D", "E"))),
    ("swap dog -> automobile", (("J", "M"),)),
    ("swap cat -> airplane", (("H", "J"),)),
]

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
CLI_MODEL_FOLDER_TO_CANONICAL = {
    "vgg11": "VGG11BN",
    "vgg13": "VGG13BN",
    "vgg16": "VGG16BN",
    "resnet18": "ResNet18Custom",
    "resnet34": "ResNet34Custom",
    "resnet50": "ResNet50Custom",
}

METHOD_DISPLAY_ORDER = list(SHARED_METHOD_DISPLAY_ORDER)
METHOD_ALIAS_TO_ABLATION = MAIN_METHOD_ALIAS_TO_ABLATION
ABLATION_TO_TRAIN_METHOD = MAIN_ABLATION_TO_TRAIN_METHOD

TABLE_DIMS = [
    ("method_display", "Method"),
    ("dataset", "Dataset"),
    ("pool_base", "Pool"),
    ("pool_variant", "Pool variant"),
    ("model_display", "Model"),
    ("optimizer", "Optimizer"),
    ("batch_size", "BS"),
    ("cd_lr", "LR"),
    ("weight_decay", "WD"),
]
TABLE_DIM_LABELS = {k: v for k, v in TABLE_DIMS}

GRAPH_FACTOR_DIMS = [
    ("method_display", "Method"),
    ("dataset", "Dataset"),
    ("pool_base", "Pool"),
    ("pool_variant", "Pool variant"),
    ("model_display", "Model"),
    ("optimizer", "Optimizer"),
    ("epochs", "Epochs"),
    ("batch_size", "BS"),
    ("cd_lr", "LR"),
    ("weight_decay", "WD"),
    ("momentum", "Momentum"),
    ("seed", "Seed"),
]
GRAPH_DIM_LABELS = {k: v for k, v in GRAPH_FACTOR_DIMS}
_HAS_ST_PILLS = getattr(st, "pills", None) is not None


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clamp_form_selection_list(form_key, options, legacy_prefix):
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
    for form_key, legacy_prefix, all_options in snapshots:
        raw = st.session_state.get(form_key)
        if raw is None:
            continue
        sel = raw if isinstance(raw, list) else ([raw] if raw is not None else [])
        for opt in all_options:
            st.session_state[f"{legacy_prefix}{opt}"] = any(opt == x for x in sel)


def _filter_checkbox_grid(options, key_prefix, labels=None, cols=4):
    labels = labels or {}
    if not options:
        return
    ncols = max(1, int(cols))
    rows = [options[i:i + ncols] for i in range(0, len(options), ncols)]
    for row in rows:
        cols_row = st.columns(len(row))
        for i, opt in enumerate(row):
            key = f"{key_prefix}{opt}"
            st.session_state.setdefault(key, True)
            cols_row[i].checkbox(labels.get(opt, str(opt)), key=key)


def _pills_multi_row(label, options, form_key, legacy_prefix, labels_map=None):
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


def _canonical_model_name(name):
    if name is None:
        return ""
    s = str(name).strip()
    if not s:
        return ""
    low = s.lower()
    if low in CLI_MODEL_FOLDER_TO_CANONICAL:
        return CLI_MODEL_FOLDER_TO_CANONICAL[low]
    return s


def _display_model(name):
    canon = _canonical_model_name(name)
    return MODEL_DISPLAY_NAMES.get(canon, canon or str(name or ""))


def _model_display_sort_key(name):
    canon = MODEL_DISPLAY_TO_CANONICAL.get(str(name), _canonical_model_name(name))
    return sort_key_for_order(canon, MODEL_DISPLAY_ORDER)


def _workspace_method_maps():
    train_to_alias = {}
    for alias in METHOD_DISPLAY_ORDER:
        if alias not in METHOD_ALIAS_TO_ABLATION:
            continue
        ablation = METHOD_ALIAS_TO_ABLATION[alias]
        train = ABLATION_TO_TRAIN_METHOD.get(ablation, ablation)
        train_to_alias[train] = alias
        train_to_alias[ablation] = alias
    for alias, ablation in METHOD_ALIAS_TO_ABLATION.items():
        train = ABLATION_TO_TRAIN_METHOD.get(ablation, ablation)
        train_to_alias.setdefault(train, alias)
        train_to_alias.setdefault(ablation, alias)
    return train_to_alias


def _display_method_sort_key(method_label):
    return sort_key_for_order(method_label, METHOD_DISPLAY_ORDER)


TRAIN_TO_ALIAS = _workspace_method_maps()


def _display_method(method_raw):
    base = str(method_raw or "").strip()
    if not base:
        return ""
    if rr is not None and hasattr(rr, "_normalize_method_folder_for_layout"):
        base = rr._normalize_method_folder_for_layout(base, RESULT_DIR_DEFAULT)
    return TRAIN_TO_ALIAS.get(base, base)


def _resolve_large_roots(workspace_key: str):
    """Resolve all filesystem roots for a selected large-results workspace."""
    ws_cfg = LARGE_WORKSPACE_CONFIGS.get(workspace_key) or LARGE_WORKSPACE_CONFIGS["main_experiments"]
    candidates = [PROJECT_ROOT / rel for rel in ws_cfg.get("result_dirs", [])]
    roots: list[Path] = []
    seen: set[Path] = set()
    for c in candidates:
        p = c.resolve()
        if p.is_dir() and p not in seen:
            seen.add(p)
            roots.append(p)
    return roots


def _pool_sort_key(pool_base):
    s = str(pool_base or "")
    s = s.strip().upper()
    if s == "FULL":
        s = "A"
    order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7, "I": 8, "J": 9, "K": 10, "L": 11, "M": 12}
    if s in order:
        return (0, order[s], s)
    return (1, s)


def _ordered_pool_labels(labels):
    return sorted(labels, key=lambda v: _pool_sort_key(v))


def _pool_variant_label(version, max_per_class):
    variant = str(version or "").strip()
    if variant:
        return variant
    raise ValueError("Missing pool_version for large result row")


def _pool_variant_sort_key(label):
    s = str(label or "").strip()
    if s.isdigit():
        return (0, int(s))
    return (1, s)


def _parse_pool_folder_token(known_folder):
    token = str(known_folder or "").replace("\\", "/").split("/", 1)[0]
    m = re.match(r"^pool_(Full|[A-Ma-m])([1-9]\d*)$", token)
    if not m:
        return None, None
    pool_base = m.group(1)
    if pool_base.lower() == "full":
        pool_base = "A"
    else:
        pool_base = pool_base.upper()
    version = m.group(2)
    return pool_base, version


def _resolve_pool_metadata(dataset, known_folder, payload):
    pool_base = str(payload.get("pool") or "").strip()
    if pool_base.lower() == "full":
        pool_base = "A"
    elif len(pool_base) == 1:
        pool_base = pool_base.upper()
    pool_version = str(payload.get("pool_version") or "").strip()
    max_per_class = _safe_int(payload.get("max_train_samples_per_known_class")) or 0
    if not pool_base or not pool_version:
        path_pool, path_version = _parse_pool_folder_token(known_folder)
        if not pool_base:
            pool_base = path_pool
        if not pool_version:
            pool_version = path_version
    if not pool_base or not pool_version:
        raise ValueError(
            f"Large result is missing pool metadata: dataset={dataset}, known_folder={known_folder}, "
            f"pool={payload.get('pool')!r}, pool_version={payload.get('pool_version')!r}"
        )
    pool_variant = _pool_variant_label(pool_version, max_per_class)
    pool_label = f"{pool_base} ({pool_variant})"
    return {
        "pool_base": pool_base,
        "pool_version": pool_version or pool_variant,
        "pool_variant": pool_variant,
        "pool_label": pool_label,
        "max_train_samples_per_known_class": max_per_class,
    }


def _known_classes_csv(payload):
    known_raw = payload.get("known_classes", []) or []
    if isinstance(known_raw, list):
        try:
            vals = sorted(int(x) for x in known_raw)
        except (TypeError, ValueError):
            vals = [str(x) for x in known_raw]
        return ",".join(str(x) for x in vals)
    try:
        vals = sorted(int(x.strip()) for x in str(known_raw).split(",") if str(x).strip())
        return ",".join(str(x) for x in vals)
    except (TypeError, ValueError):
        return str(known_raw or "")


def _result_base_dir_from_json(json_path: Path):
    return json_path.parent.parent


def _graph_png_path(base_dir: Path, seed):
    path = base_dir / "graphs" / f"loss_and_scores_seed_{seed}.png"
    return str(path) if path.is_file() else None


def _confusion_png_path(base_dir: Path, seed):
    path = base_dir / "confusion_matrix" / f"confusion_matrix_seed_{seed}.png"
    return str(path) if path.is_file() else None


def _confusion_json_path(base_dir: Path, seed):
    path = base_dir / "confusion_matrix" / f"confusion_matrix_seed_{seed}.json"
    return str(path) if path.is_file() else None


def _known_unknown_auroc_matrix_png_path(base_dir: Path, seed):
    path = base_dir / "known_unknown_auroc_matrix" / f"known_unknown_auroc_matrix_seed_{seed}.png"
    return str(path) if path.is_file() else None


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


@st.cache_data(show_spinner=False)
def _load_large_runs(workspace_key: str):
    if rr is None:
        return pd.DataFrame(), []
    roots = _resolve_large_roots(workspace_key)
    rows = []
    for root in roots:
        if not root.is_dir():
            continue
        for json_path in sorted(root.rglob("result_json/results_seed_*.json")):
            try:
                rel = json_path.relative_to(root).parts
                parsed = rr._parse_result_rel_parts(rel) if hasattr(rr, "_parse_result_rel_parts") else None
                if parsed is None:
                    continue
                method, dataset, known_folder, model, optimizer, epochs_folder = parsed
                try:
                    epochs = int(str(epochs_folder).replace("epochs_", ""))
                except ValueError:
                    continue
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                hp = rr._extract_hparams_from_rel_parts(rel) if hasattr(rr, "_extract_hparams_from_rel_parts") else {}
                seed = _safe_int(payload.get("seed"))
                if seed is None:
                    m_seed = re.search(r"results_seed_(\d+)\.json$", json_path.name)
                    seed = int(m_seed.group(1)) if m_seed else 0
                model_canon = _canonical_model_name(payload.get("model", model))
                pool_meta = _resolve_pool_metadata(dataset, known_folder, payload)
                base_dir = _result_base_dir_from_json(json_path)
                row = {
                    "result_root": str(root),
                    "json_path": str(json_path),
                    "method": str(method),
                    "method_display": _display_method(method),
                    "dataset": str(payload.get("dataset", dataset)),
                    "known_folder": str(known_folder),
                    "known_classes": _known_classes_csv(payload),
                    "model": model_canon,
                    "model_display": _display_model(model_canon),
                    "optimizer": str(payload.get("optimizer", optimizer)),
                    "epochs": epochs,
                    "batch_size": _safe_int(payload.get("batch_size", hp.get("batch_size"))),
                    "cd_lr": _safe_float(payload.get("cd_lr", hp.get("cd_lr"))),
                    "weight_decay": _safe_float(payload.get("weight_decay", hp.get("weight_decay"))),
                    "momentum": _safe_float(payload.get("momentum", hp.get("momentum"))),
                    "seed": seed,
                    "wall_time_seconds": _safe_float(payload.get("wall_time_seconds")),
                    "graph_path": _graph_png_path(base_dir, seed),
                    "confusion_path": _confusion_png_path(base_dir, seed),
                    "confusion_json_path": _confusion_json_path(base_dir, seed),
                    "known_unknown_auroc_matrix_path": _known_unknown_auroc_matrix_png_path(base_dir, seed),
                    "pairwise_auroc": payload.get("pairwise_auroc", {}) or {},
                    "pairwise_auroc_train_all": payload.get("pairwise_auroc_train_all", {}) or {},
                    "pairwise_auroc_posthoc": payload.get("pairwise_auroc_posthoc", {}) or {},
                    "pairwise_auroc_posthoc_train_all": payload.get("pairwise_auroc_posthoc_train_all", {}) or {},
                    **pool_meta,
                }
                metric_keys_to_load = [metric_key for metric_key, _metric_label in METRIC_SPECS] + POSTHOC_METRIC_KEYS
                for metric_key in metric_keys_to_load:
                    if metric_key == "wall_time_seconds":
                        continue
                    row[metric_key] = (
                        rr.metric_value_from_result_json(payload, metric_key)
                        if hasattr(rr, "metric_value_from_result_json")
                        else _safe_float(payload.get(metric_key))
                    )
                rows.append(row)
            except Exception as e:
                raise RuntimeError(f"Could not load expected large result JSON: {json_path}") from e
    if not rows:
        return pd.DataFrame(), roots
    return pd.DataFrame(rows), roots


def _select_large_workspace():
    ws_keys = list(LARGE_WORKSPACE_CONFIGS.keys())
    if st.session_state.get("res_large_workspace") not in ws_keys:
        st.session_state["res_large_workspace"] = "main_experiments"
    with st.sidebar:
        if _HAS_ST_PILLS:
            st.pills(
                "Workspace",
                options=ws_keys,
                selection_mode="single",
                key="res_large_workspace",
                format_func=lambda k: LARGE_WORKSPACE_CONFIGS[k]["label"],
            )
        else:
            st.caption("Results workspace")
            cols = st.columns(len(ws_keys))
            current_ws = st.session_state["res_large_workspace"]
            for i, ws_key in enumerate(ws_keys):
                label = LARGE_WORKSPACE_CONFIGS[ws_key]["label"]
                btn_label = f"✓ {label}" if ws_key == current_ws else label
                if cols[i].button(
                    btn_label,
                    key=f"res_large_ws_btn_{ws_key}",
                    type="primary" if ws_key == current_ws else "secondary",
                ):
                    if ws_key != current_ws:
                        st.session_state["res_large_workspace"] = ws_key
                        st.rerun()
        st.divider()
    return st.session_state["res_large_workspace"]


def _format_dim_value(dim, value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if dim == "dataset":
        return DATASET_DISPLAY_NAMES.get(value, str(value))
    if dim == "cd_lr":
        return format_lr_value(value)
    if dim in {"weight_decay", "momentum"}:
        try:
            return f"{float(value):.3g}"
        except (TypeError, ValueError):
            return str(value)
    if dim == "knownness_score":
        return POSTHOC_SCORE_LABELS.get(str(value).lower(), str(value))
    return str(value)


def _dim_sort_key(dim, value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return (9, "")
    if dim == "dataset":
        order = {d: i for i, d in enumerate(LARGE_DATASETS_FIXED)}
        return (0, order.get(value, 999), str(value))
    if dim == "method_display":
        return (0,) + sort_key_for_order(value, METHOD_DISPLAY_ORDER)
    if dim == "model_display":
        return (0,) + _model_display_sort_key(value)
    if dim == "pool_base":
        return _pool_sort_key(value)
    if dim == "pool_variant":
        return (_pool_variant_sort_key(value), str(value))
    if dim == "knownness_score":
        raw = str(value).lower()
        return (POSTHOC_SCORE_NAMES.index(raw) if raw in POSTHOC_SCORE_NAMES else 999, str(value))
    if dim in {"epochs", "batch_size", "seed"}:
        return (0, int(value))
    if dim in {"cd_lr", "weight_decay", "momentum"}:
        return (0, float(value))
    return (0, str(value))


def _formatted_dim_sort_key(dim, label):
    if dim == "method_display":
        return sort_key_for_order(label, METHOD_DISPLAY_ORDER)
    if dim == "model_display":
        return _model_display_sort_key(label)
    if dim == "pool_base":
        return _pool_sort_key(label)
    if dim == "pool_variant":
        return (_pool_variant_sort_key(label), str(label))
    return (0, str(label))


def _metric_scale_for_display(metric_key, value):
    if value is None or pd.isna(value):
        return None
    return format_metric_value(metric_key, value)


def _display_metric_key(metric_key):
    return metric_key


def _pairwise_auroc_value(payload, train_class, test_class):
    if not isinstance(payload, dict):
        return None
    train_classes = [str(x) for x in (payload.get("train_classes") or [])]
    test_classes = [str(x) for x in (payload.get("test_classes") or [])]
    matrix = payload.get("matrix") or []
    train_token = str(train_class)
    test_token = str(test_class)
    if train_token not in train_classes or test_token not in test_classes:
        return None
    row_idx = test_classes.index(test_token)
    col_idx = train_classes.index(train_token)
    if row_idx >= len(matrix) or not isinstance(matrix[row_idx], list) or col_idx >= len(matrix[row_idx]):
        return None
    return _safe_float(matrix[row_idx][col_idx])


def _pairwise_auroc_posthoc_value(row, score_name, train_class, test_class):
    payload = row.get("pairwise_auroc_posthoc")
    if isinstance(payload, dict) and isinstance(payload.get(score_name), dict):
        val = _pairwise_auroc_value(payload.get(score_name), train_class, test_class)
        if val is not None:
            return val
    payload_all = row.get("pairwise_auroc_posthoc_train_all")
    if isinstance(payload_all, dict) and isinstance(payload_all.get(score_name), dict):
        return _pairwise_auroc_value(payload_all.get(score_name), train_class, test_class)
    return None


def _available_pairwise_auroc_classes(df):
    train_classes = set()
    test_classes = set()
    for col_name in ("pairwise_auroc_posthoc", "pairwise_auroc_posthoc_train_all"):
        for posthoc in df.get(col_name, []):
            if not isinstance(posthoc, dict):
                continue
            for score_payload in posthoc.values():
                if not isinstance(score_payload, dict):
                    continue
                train_classes.update(str(x) for x in (score_payload.get("train_classes") or []))
                test_classes.update(str(x) for x in (score_payload.get("test_classes") or []))
    return (
        sorted(
            train_classes,
            key=lambda x: (0 if str(x).lower() == "all" else 1, _safe_int(x) if _safe_int(x) is not None else str(x)),
        ),
        sorted(
            test_classes,
            key=lambda x: (0 if str(x).lower() == "all" else 1, _safe_int(x) if _safe_int(x) is not None else str(x)),
        ),
    )
@st.cache_data(show_spinner=False)
def _try_torchvision_cifar100_names():
    try:
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root=str(PROJECT_ROOT / "data"), train=True, download=False)
        return list(getattr(ds, "classes", []) or [])
    except Exception:
        return []


def _class_label_for_dataset(dataset, class_id):
    cls_int = _safe_int(class_id)
    cls_token = str(class_id)
    if _describe_class_name is not None and cls_int is not None:
        try:
            name = str(_describe_class_name(dataset, cls_int) or "").strip()
            if name and name != str(cls_int):
                return name
        except Exception:
            pass
    ds_key = str(dataset or "").lower()
    if ds_key == "cifar10-100" and cls_int is not None and cls_int >= 10:
        c100_names = _try_torchvision_cifar100_names()
        c100_idx = cls_int - 10
        if 0 <= c100_idx < len(c100_names):
            return f"{c100_names[c100_idx]} ({cls_int})"
    if _describe_known_classes is not None and cls_int is not None:
        try:
            name = str(_describe_known_classes(dataset, [cls_int]) or "").strip()
            if name and name != str(cls_int):
                return f"{name} ({cls_int})"
        except Exception:
            pass
    return cls_token


def _auroc_option_label(option, datasets):
    if str(option).lower() == "all":
        return "All known classes"
    if option == "Overall":
        return "Overall"
    ds_list = [str(x) for x in datasets if str(x)]
    if len(ds_list) == 1:
        return _class_label_for_dataset(ds_list[0], option)
    return f"Class {option}"


def _format_wall_time_cell(mean, std, n):
    if mean is None or pd.isna(mean):
        return "-"

    def _fmt(seconds):
        try:
            s = float(seconds)
        except (TypeError, ValueError):
            return "-"
        if s < 60:
            return f"{s:.1f} s"
        if s < 3600:
            m = int(s // 60)
            rem = s - 60 * m
            return f"{m}m {rem:.1f}s" if rem >= 0.05 else f"{m}m"
        h = int(s // 3600)
        rem_min = (s % 3600) / 60.0
        return f"{h}h {rem_min:.1f}m" if rem_min >= 0.05 else f"{h}h"

    if n and n > 1:
        return f"{_fmt(mean)} +/- {_fmt(std or 0.0)} (n={n})"
    return _fmt(mean)


def _style_bold_max(df, id_col="Method", numeric_df=None):
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("-", ""):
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
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("-", ""):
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


def _build_metric_tables(df, metric_key, row_dim, col_dim):
    work = df.copy()
    if metric_key == "wall_time_seconds":
        work = work[work["wall_time_seconds"].notna()].copy()
    else:
        work = work[work[metric_key].notna()].copy()
    if work.empty:
        return []
    display_metric_key = _display_metric_key(metric_key)

    context_dims = [d for d, _ in TABLE_DIMS if d not in {row_dim, col_dim}]
    tables = defaultdict(lambda: defaultdict(list))
    for row in work.to_dict("records"):
        context_key = tuple(row.get(dim) for dim in context_dims)
        row_val = row.get(row_dim)
        col_val = row.get(col_dim)
        tables[context_key][(row_val, col_val)].append(row.get(metric_key))

    out = []
    for context_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
        cell_map = tables[context_key]
        row_vals = sorted({rk for rk, _ in cell_map.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
        col_vals = sorted({ck for _, ck in cell_map.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
        rows = []
        num_rows = []
        for row_val in row_vals:
            row_obj = {TABLE_DIM_LABELS[row_dim]: _format_dim_value(row_dim, row_val)}
            num_row = {TABLE_DIM_LABELS[row_dim]: _format_dim_value(row_dim, row_val)}
            for col_val in col_vals:
                col_label = _format_dim_value(col_dim, col_val)
                vals = [v for v in cell_map.get((row_val, col_val), []) if v is not None and not pd.isna(v)]
                if not vals:
                    row_obj[col_label] = "-"
                    num_row[col_label] = None
                    continue
                ser = pd.Series(vals, dtype=float)
                mean = float(ser.mean()) if not ser.empty else None
                std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                n = int(len(ser))
                if metric_key == "wall_time_seconds":
                    row_obj[col_label] = _format_wall_time_cell(mean, std, n)
                else:
                    row_obj[col_label] = format_run_cell_mean_std(display_metric_key, mean, std, n)
                num_row[col_label] = mean
            rows.append(row_obj)
            num_rows.append(num_row)
        ctx_map = {dim: value for dim, value in zip(context_dims, context_key)}
        out.append((ctx_map, pd.DataFrame(rows), pd.DataFrame(num_rows)))
    return out


def _build_variant_metric_tables(df, variant_specs, row_dim, col_dim):
    work = df.copy()
    keep_rows = pd.Series(False, index=work.index)
    for _disp, mk in variant_specs:
        if mk in work.columns:
            keep_rows = keep_rows | work[mk].notna()
    work = work[keep_rows].copy()
    if work.empty:
        return []

    context_dims = [d for d, _ in TABLE_DIMS if d not in {row_dim, col_dim}]
    tables = defaultdict(lambda: defaultdict(lambda: {mk: [] for _, mk in variant_specs}))
    for row in work.to_dict("records"):
        context_key = tuple(row.get(dim) for dim in context_dims)
        row_val = row.get(row_dim)
        col_val = row.get(col_dim)
        cell = tables[context_key][(row_val, col_val)]
        for _disp, mk in variant_specs:
            val = row.get(mk)
            if val is not None and not pd.isna(val):
                cell[mk].append(val)

    out = []
    for context_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
        cell_map = tables[context_key]
        row_vals = sorted({rk for rk, _ in cell_map.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
        col_vals = sorted({ck for _, ck in cell_map.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
        rows = []
        num_rows = []
        for row_val in row_vals:
            row_obj = {(TABLE_DIM_LABELS[row_dim], ""): _format_dim_value(row_dim, row_val)}
            num_row = {(TABLE_DIM_LABELS[row_dim], ""): _format_dim_value(row_dim, row_val)}
            for col_val in col_vals:
                base_col = _format_dim_value(col_dim, col_val)
                cell = cell_map.get((row_val, col_val), {mk: [] for _, mk in variant_specs})
                for disp, mk in variant_specs:
                    vals = [v for v in cell.get(mk, []) if v is not None and not pd.isna(v)]
                    if not vals:
                        row_obj[(base_col, disp)] = "-"
                        num_row[(base_col, disp)] = None
                        continue
                    ser = pd.Series(vals, dtype=float)
                    mean = float(ser.mean()) if not ser.empty else None
                    std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                    n = int(len(ser))
                    row_obj[(base_col, disp)] = format_run_cell_mean_std(mk, mean, std, n)
                    num_row[(base_col, disp)] = mean
            rows.append(row_obj)
            num_rows.append(num_row)
        ctx_map = {dim: value for dim, value in zip(context_dims, context_key)}
        df_out = pd.DataFrame(rows)
        num_df_out = pd.DataFrame(num_rows)
        if not df_out.empty:
            df_out.columns = pd.MultiIndex.from_tuples(df_out.columns)
        if not num_df_out.empty:
            num_df_out.columns = pd.MultiIndex.from_tuples(num_df_out.columns)
        out.append((ctx_map, df_out, num_df_out))
    return out


def _context_header(ctx_map):
    parts = []
    for dim, label in TABLE_DIMS:
        if dim not in ctx_map:
            continue
        parts.append(f"{label}={_format_dim_value(dim, ctx_map[dim])}")
    return " | ".join(parts)


def _geometry_factor_tabs(key_suffix):
    row_labels = [lbl for _, lbl in TABLE_DIMS]
    row_label_to_dim = {lbl: dim for dim, lbl in TABLE_DIMS}
    selected_row_label = st.radio(
        "Row factor",
        options=row_labels,
        horizontal=True,
        key=f"large_geom_row_factor_{key_suffix}",
    )
    row_dim = row_label_to_dim[selected_row_label]
    col_dims = [(d, lbl) for d, lbl in TABLE_DIMS if d != row_dim]
    return row_dim, col_dims


def _render_average_and_extremes_simple(df, metric_key, row_dim, col_dim, style_fn):
    work = df.copy()
    value_col = "wall_time_seconds" if metric_key == "wall_time_seconds" else metric_key
    work = work[work[value_col].notna()].copy()
    if work.empty:
        return
    display_metric_key = _display_metric_key(metric_key)
    row_title = TABLE_DIM_LABELS[row_dim]
    avg_cells = defaultdict(list)
    row_order = []
    col_order = []
    context_dims = [d for d, _ in TABLE_DIMS if d not in {row_dim, col_dim}]

    def _append_ordered(target, value):
        if value not in target:
            target.append(value)

    grouped = defaultdict(lambda: defaultdict(list))
    for row in work.to_dict("records"):
        ctx = tuple(row.get(dim) for dim in context_dims)
        grouped[ctx][(row.get(row_dim), row.get(col_dim))].append(row.get(value_col))

    for cell_map in grouped.values():
        for (row_val, col_val), vals in cell_map.items():
            vals = [v for v in vals if v is not None and not pd.isna(v)]
            if not vals:
                continue
            rlbl = _format_dim_value(row_dim, row_val)
            clbl = _format_dim_value(col_dim, col_val)
            _append_ordered(row_order, rlbl)
            _append_ordered(col_order, clbl)
            avg_cells[(rlbl, clbl)].append(float(pd.Series(vals, dtype=float).mean()))

    if not row_order or not col_order:
        return
    row_order = sorted(row_order, key=lambda v: _formatted_dim_sort_key(row_dim, v))
    col_order = sorted(col_order, key=lambda v: _formatted_dim_sort_key(col_dim, v))

    st.markdown("### Average Table")
    st.caption("Mean +/- std over table-level means across all matching configuration blocks in this section.")
    avg_rows = []
    avg_num_rows = []
    for rlbl in row_order:
        row = {row_title: rlbl}
        num_row = {row_title: rlbl}
        for clbl in col_order:
            vals = avg_cells.get((rlbl, clbl), [])
            if vals:
                ser = pd.Series(vals, dtype=float)
                mean = float(ser.mean())
                std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                n = int(len(ser))
                row[clbl] = _format_wall_time_cell(mean, std, n) if metric_key == "wall_time_seconds" else format_run_cell_mean_std(display_metric_key, mean, std, n)
                num_row[clbl] = mean
            else:
                row[clbl] = "-"
                num_row[clbl] = None
        avg_rows.append(row)
        avg_num_rows.append(num_row)
    avg_df = pd.DataFrame(avg_rows)
    avg_num_df = pd.DataFrame(avg_num_rows)
    st.dataframe(style_fn(avg_df, id_col=row_title, numeric_df=avg_num_df), use_container_width=True, hide_index=True)

    st.markdown("### Extremes Table")
    st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
    ex_rows = []
    ex_num_rows = []
    scale = 100.0 if display_metric_key == "auroc" else 1.0
    for rlbl in row_order:
        row = {row_title: rlbl}
        num_row = {row_title: rlbl}
        for clbl in col_order:
            vals = avg_cells.get((rlbl, clbl), [])
            if vals:
                vmax = max(vals)
                vmin = min(vals)
                if metric_key == "wall_time_seconds":
                    row[clbl] = f"{_format_wall_time_cell(vmax, 0.0, 1)} | {_format_wall_time_cell(vmin, 0.0, 1)}"
                else:
                    row[clbl] = f"{vmax * scale:.2f} | {vmin * scale:.2f}"
                num_row[clbl] = vmax if style_fn is _style_bold_max else vmin
            else:
                row[clbl] = "-"
                num_row[clbl] = None
        ex_rows.append(row)
        ex_num_rows.append(num_row)
    ex_df = pd.DataFrame(ex_rows)
    ex_num_df = pd.DataFrame(ex_num_rows)
    st.dataframe(style_fn(ex_df, id_col=row_title, numeric_df=ex_num_df), use_container_width=True, hide_index=True)


def _render_average_and_extremes_variant(df, row_dim, col_dim, variant_specs):
    work = df.copy()
    keep_rows = pd.Series(False, index=work.index)
    for _disp, mk in variant_specs:
        if mk in work.columns:
            keep_rows = keep_rows | work[mk].notna()
    work = work[keep_rows].copy()
    if work.empty:
        return
    row_title = TABLE_DIM_LABELS[row_dim]
    avg_cells = defaultdict(list)
    row_order = []
    col_order = []
    context_dims = [d for d, _ in TABLE_DIMS if d not in {row_dim, col_dim}]

    def _append_ordered(target, value):
        if value not in target:
            target.append(value)

    grouped = defaultdict(lambda: defaultdict(lambda: {mk: [] for _, mk in variant_specs}))
    for row in work.to_dict("records"):
        ctx = tuple(row.get(dim) for dim in context_dims)
        cell = grouped[ctx][(row.get(row_dim), row.get(col_dim))]
        for _disp, mk in variant_specs:
            val = row.get(mk)
            if val is not None and not pd.isna(val):
                cell[mk].append(val)

    for cell_map in grouped.values():
        for (row_val, col_val), metric_map in cell_map.items():
            rlbl = _format_dim_value(row_dim, row_val)
            base_col = _format_dim_value(col_dim, col_val)
            _append_ordered(row_order, rlbl)
            for disp, mk in variant_specs:
                vals = [v for v in metric_map.get(mk, []) if v is not None and not pd.isna(v)]
                if not vals:
                    continue
                col_key = (base_col, disp)
                _append_ordered(col_order, col_key)
                avg_cells[(rlbl, col_key)].append(float(pd.Series(vals, dtype=float).mean()))

    if not row_order or not col_order:
        return
    row_order = sorted(row_order, key=lambda v: _formatted_dim_sort_key(row_dim, v))
    if col_dim == "pool_base":
        base_order = _ordered_pool_labels(sorted({c[0] for c in col_order}))
        disp_order = {disp: i for i, (disp, _mk) in enumerate(variant_specs)}
        col_order = sorted(col_order, key=lambda c: (base_order.index(c[0]), disp_order.get(c[1], 999)))
    else:
        disp_order = {disp: i for i, (disp, _mk) in enumerate(variant_specs)}
        col_order = sorted(col_order, key=lambda c: (_formatted_dim_sort_key(col_dim, c[0]), disp_order.get(c[1], 999)))

    st.markdown("### Average Table")
    st.caption("Mean +/- std over table-level means across all matching configuration blocks in this section.")
    avg_rows = []
    avg_num_rows = []
    disp_to_metric = {disp: mk for disp, mk in variant_specs}
    for rlbl in row_order:
        row = {(row_title, ""): rlbl}
        num_row = {(row_title, ""): rlbl}
        for clbl in col_order:
            vals = avg_cells.get((rlbl, clbl), [])
            if vals:
                ser = pd.Series(vals, dtype=float)
                mean = float(ser.mean())
                std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                n = int(len(ser))
                metric_key = disp_to_metric.get(clbl[1], disp_to_metric.get(str(clbl[1]), "os_accuracy"))
                row[clbl] = format_run_cell_mean_std(metric_key, mean, std, n)
                num_row[clbl] = mean
            else:
                row[clbl] = "-"
                num_row[clbl] = None
        avg_rows.append(row)
        avg_num_rows.append(num_row)
    avg_df = pd.DataFrame(avg_rows)
    avg_num_df = pd.DataFrame(avg_num_rows)
    if not avg_df.empty:
        avg_df.columns = pd.MultiIndex.from_tuples(avg_df.columns)
        avg_num_df.columns = pd.MultiIndex.from_tuples(avg_num_df.columns)
    st.dataframe(_style_bold_max(avg_df, id_col=(row_title, ""), numeric_df=avg_num_df), use_container_width=True, hide_index=True)

    st.markdown("### Extremes Table")
    st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
    ex_rows = []
    ex_num_rows = []
    for rlbl in row_order:
        row = {(row_title, ""): rlbl}
        num_row = {(row_title, ""): rlbl}
        for clbl in col_order:
            vals = avg_cells.get((rlbl, clbl), [])
            if vals:
                vmax = max(vals)
                vmin = min(vals)
                metric_key = disp_to_metric.get(clbl[1], disp_to_metric.get(str(clbl[1]), "os_accuracy"))
                scale = 100.0 if metric_key == "auroc" else 1.0
                row[clbl] = f"{vmax * scale:.2f} | {vmin * scale:.2f}"
                num_row[clbl] = vmax
            else:
                row[clbl] = "-"
                num_row[clbl] = None
        ex_rows.append(row)
        ex_num_rows.append(num_row)
    ex_df = pd.DataFrame(ex_rows)
    ex_num_df = pd.DataFrame(ex_num_rows)
    if not ex_df.empty:
        ex_df.columns = pd.MultiIndex.from_tuples(ex_df.columns)
        ex_num_df.columns = pd.MultiIndex.from_tuples(ex_num_df.columns)
    st.dataframe(_style_bold_max(ex_df, id_col=(row_title, ""), numeric_df=ex_num_df), use_container_width=True, hide_index=True)


def _group_graph_rows(df, factor_dim, image_col):
    work = df[df[image_col].notna()].copy()
    if work.empty:
        return []
    fixed_dims = [dim for dim, _ in GRAPH_FACTOR_DIMS if dim != factor_dim]
    groups = defaultdict(list)
    for row in work.to_dict("records"):
        groups[tuple(row.get(dim) for dim in fixed_dims)].append(row)
    out = []
    for key in sorted(groups.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(fixed_dims, x))):
        rows = sorted(groups[key], key=lambda r: _dim_sort_key(factor_dim, r.get(factor_dim)))
        out.append((fixed_dims, key, rows))
    return out


def _graph_group_header(fixed_dims, key):
    parts = []
    for dim, value in zip(fixed_dims, key):
        parts.append(f"{GRAPH_DIM_LABELS[dim]}={_format_dim_value(dim, value)}")
    return " | ".join(parts)


def _run_display_label(row, factor_dim):
    factor_val = _format_dim_value(factor_dim, row.get(factor_dim))
    return (
        f"{GRAPH_DIM_LABELS[factor_dim]}={factor_val} | "
        f"{DATASET_DISPLAY_NAMES.get(row.get('dataset'), row.get('dataset'))} | "
        f"{row.get('pool_base')} | {row.get('pool_variant')} | {row.get('method_display')} | "
        f"{row.get('model_display')} | {row.get('optimizer')} | ep{row.get('epochs')} | seed {row.get('seed')}"
    )


def _render_sidebar_filters(df):
    with st.sidebar:
        st.markdown("### Filters")
        st.caption("Use the arrow above to collapse this panel.")
        dataset_opts = sorted(set(LARGE_DATASETS_FIXED) | set(df["dataset"].dropna().unique().tolist()))
        pool_opts = sorted(df["pool_base"].dropna().unique().tolist(), key=lambda v: _dim_sort_key("pool_base", v))
        pool_variant_opts = sorted(
            df["pool_variant"].dropna().unique().tolist(),
            key=lambda v: _dim_sort_key("pool_variant", v),
        )
        method_opts = sorted(
            df["method_display"].dropna().unique().tolist(),
            key=lambda v: _dim_sort_key("method_display", v),
        )
        model_opts = sorted(
            df["model_display"].dropna().unique().tolist(),
            key=lambda v: _dim_sort_key("model_display", v),
        )
        opt_opts = sorted(df["optimizer"].dropna().unique().tolist())
        epoch_opts = sorted({_safe_int(v) for v in df["epochs"].dropna().tolist() if _safe_int(v) is not None})
        bs_opts = sorted({_safe_int(v) for v in df["batch_size"].dropna().tolist() if _safe_int(v) is not None})
        lr_opts = sorted({_safe_float(v) for v in df["cd_lr"].dropna().tolist() if _safe_float(v) is not None})
        wd_opts = sorted({_safe_float(v) for v in df["weight_decay"].dropna().tolist() if _safe_float(v) is not None})
        mom_opts = sorted({_safe_float(v) for v in df["momentum"].dropna().tolist() if _safe_float(v) is not None})
        mom_sidebar_opts = list(mom_opts)
        if df["momentum"].isna().any():
            mom_sidebar_opts.append("NA")

        for _opts, _pfx in (
            (method_opts, "res_large_method_"),
            (dataset_opts, "res_large_dataset_"),
            (pool_opts, "res_large_pool_"),
            (pool_variant_opts, "res_large_pool_variant_"),
            (model_opts, "res_large_model_"),
            (list(POSTHOC_SCORE_NAMES), "res_large_knownness_score_"),
            (opt_opts, "res_large_opt_"),
            (epoch_opts, "res_large_epoch_"),
            (bs_opts, "res_large_bs_"),
            (lr_opts, "res_large_lr_"),
            (wd_opts, "res_large_wd_"),
            (mom_sidebar_opts, "res_large_mom_"),
        ):
            for _opt in _opts:
                default_value = POSTHOC_SCORE_DEFAULTS.get(_opt, True) if _pfx == "res_large_knownness_score_" else True
                st.session_state.setdefault(f"{_pfx}{_opt}", default_value)

        st.caption(
            "Use the same workflow as the small-results page: adjust sidebar filters and click **Apply filters**. "
            "Large results replace known-class factors with **Pool** and **Pool variant**."
        )
        with st.form("res_large_filters_form", clear_on_submit=False):
            if _HAS_ST_PILLS:
                _pills_multi_row("Method", method_opts, "res_large_form_methods", "res_large_method_")
            else:
                st.write("**Method**")
                _filter_checkbox_grid(method_opts, "res_large_method_", cols=4)

            ds_labels = {d: DATASET_DISPLAY_NAMES.get(d, d) for d in dataset_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Dataset", dataset_opts, "res_large_form_datasets", "res_large_dataset_", ds_labels)
            else:
                st.write("**Dataset**")
                _filter_checkbox_grid(dataset_opts, "res_large_dataset_", labels=ds_labels, cols=max(1, len(dataset_opts)))

            pool_labels = {p: str(p) for p in pool_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Pool", pool_opts, "res_large_form_pools", "res_large_pool_", pool_labels)
            else:
                st.write("**Pool**")
                _filter_checkbox_grid(pool_opts, "res_large_pool_", labels=pool_labels, cols=min(6, max(1, len(pool_opts))))

            pv_labels = {pv: str(pv) for pv in pool_variant_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Pool variant", pool_variant_opts, "res_large_form_pool_variants", "res_large_pool_variant_", pv_labels)
            else:
                st.write("**Pool variant**")
                _filter_checkbox_grid(pool_variant_opts, "res_large_pool_variant_", labels=pv_labels, cols=max(1, len(pool_variant_opts)))

            model_labels = {m: m for m in model_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Model", model_opts, "res_large_form_models", "res_large_model_", model_labels)
            else:
                st.write("**Model**")
                _filter_checkbox_grid(model_opts, "res_large_model_", labels=model_labels, cols=4)

            score_labels = POSTHOC_SCORE_LABELS
            if _HAS_ST_PILLS:
                _pills_multi_row("Knownness Score", list(POSTHOC_SCORE_NAMES), "res_large_form_knownness_scores", "res_large_knownness_score_", score_labels)
            else:
                st.write("**Knownness Score**")
                _filter_checkbox_grid(list(POSTHOC_SCORE_NAMES), "res_large_knownness_score_", labels=score_labels, cols=len(POSTHOC_SCORE_NAMES))

            if _HAS_ST_PILLS:
                _pills_multi_row("Optimizer", opt_opts, "res_large_form_opts", "res_large_opt_")
            else:
                st.write("**Optimizer**")
                _filter_checkbox_grid(opt_opts, "res_large_opt_", cols=max(1, len(opt_opts)))

            epoch_labels = {e: str(int(e)) for e in epoch_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Epochs", epoch_opts, "res_large_form_epochs", "res_large_epoch_", epoch_labels)
            else:
                st.write("**Epochs**")
                _filter_checkbox_grid(epoch_opts, "res_large_epoch_", labels=epoch_labels, cols=min(6, max(1, len(epoch_opts))))

            bs_labels = {b: str(int(b)) for b in bs_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Batch size", bs_opts, "res_large_form_bs", "res_large_bs_", bs_labels)
            else:
                st.write("**Batch size**")
                _filter_checkbox_grid(bs_opts, "res_large_bs_", labels=bs_labels, cols=min(6, max(1, len(bs_opts))))

            lr_labels = {lr: (str(lr) if float(lr) >= 0.01 else f"{float(lr):.4f}") for lr in lr_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Learning rate", lr_opts, "res_large_form_lr", "res_large_lr_", lr_labels)
            else:
                st.write("**Learning rate**")
                _filter_checkbox_grid(lr_opts, "res_large_lr_", labels=lr_labels, cols=min(6, max(1, len(lr_opts))))

            wd_labels = {wd: "0" if abs(float(wd)) < 1e-15 else f"{float(wd):.0e}" for wd in wd_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Weight decay", wd_opts, "res_large_form_wd", "res_large_wd_", wd_labels)
            else:
                st.write("**Weight decay**")
                _filter_checkbox_grid(wd_opts, "res_large_wd_", labels=wd_labels, cols=min(6, max(1, len(wd_opts))))

            mom_labels = {mom: ("NA" if mom == "NA" else f"{float(mom):.3g}") for mom in mom_sidebar_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Momentum", mom_sidebar_opts, "res_large_form_mom", "res_large_mom_", mom_labels)
            else:
                st.write("**Momentum**")
                _filter_checkbox_grid(mom_sidebar_opts, "res_large_mom_", labels=mom_labels, cols=min(6, max(1, len(mom_sidebar_opts))))

            submitted = st.form_submit_button("Apply filters", type="primary", use_container_width=True)

    if submitted and _HAS_ST_PILLS:
        _sync_pills_form_to_legacy_pickers(
            [
                ("res_large_form_methods", "res_large_method_", method_opts),
                ("res_large_form_datasets", "res_large_dataset_", dataset_opts),
                ("res_large_form_pools", "res_large_pool_", pool_opts),
                ("res_large_form_pool_variants", "res_large_pool_variant_", pool_variant_opts),
                ("res_large_form_models", "res_large_model_", model_opts),
                ("res_large_form_knownness_scores", "res_large_knownness_score_", list(POSTHOC_SCORE_NAMES)),
                ("res_large_form_opts", "res_large_opt_", opt_opts),
                ("res_large_form_epochs", "res_large_epoch_", epoch_opts),
                ("res_large_form_bs", "res_large_bs_", bs_opts),
                ("res_large_form_lr", "res_large_lr_", lr_opts),
                ("res_large_form_wd", "res_large_wd_", wd_opts),
                ("res_large_form_mom", "res_large_mom_", mom_sidebar_opts),
            ]
        )

    selected_datasets = [d for d in dataset_opts if st.session_state.get(f"res_large_dataset_{d}", True)]
    selected_pools = [p for p in pool_opts if st.session_state.get(f"res_large_pool_{p}", True)]
    selected_pool_variants = [pv for pv in pool_variant_opts if st.session_state.get(f"res_large_pool_variant_{pv}", True)]
    selected_methods = [m for m in method_opts if st.session_state.get(f"res_large_method_{m}", True)]
    selected_models = [m for m in model_opts if st.session_state.get(f"res_large_model_{m}", True)]
    selected_opts = [o for o in opt_opts if st.session_state.get(f"res_large_opt_{o}", True)]
    selected_epochs = [e for e in epoch_opts if st.session_state.get(f"res_large_epoch_{e}", True)]
    selected_bs = [b for b in bs_opts if st.session_state.get(f"res_large_bs_{b}", True)]
    selected_lr = [lr for lr in lr_opts if st.session_state.get(f"res_large_lr_{lr}", True)]
    selected_wd = [wd for wd in wd_opts if st.session_state.get(f"res_large_wd_{wd}", True)]
    selected_mom = [mom for mom in mom_sidebar_opts if st.session_state.get(f"res_large_mom_{mom}", True)]

    mom_numeric = [v for v in selected_mom if v != "NA"]
    mom_mask = df["momentum"].isin(mom_numeric)
    if "NA" in selected_mom:
        mom_mask = mom_mask | df["momentum"].isna()
    mask = (
        df["dataset"].isin(selected_datasets)
        & df["pool_base"].isin(selected_pools)
        & df["pool_variant"].isin(selected_pool_variants)
        & df["method_display"].isin(selected_methods)
        & df["model_display"].isin(selected_models)
        & df["optimizer"].isin(selected_opts)
        & df["epochs"].isin(selected_epochs)
        & df["batch_size"].isin(selected_bs)
        & df["cd_lr"].isin(selected_lr)
        & df["weight_decay"].isin(selected_wd)
        & mom_mask
    )
    return df.loc[mask].copy()


def _render_tables(df):
    def _aggregate_config_metrics(source_df, metric_keys):
        cfg_dims = [dim for dim, _ in TABLE_DIMS]
        keep_cols = cfg_dims + [k for k in metric_keys if k in source_df.columns]
        work = source_df[keep_cols].copy()
        if work.empty:
            return work
        agg = work.groupby(cfg_dims, dropna=False)[[k for k in metric_keys if k in work.columns]].mean().reset_index()
        return agg

    def _factor_tabs(key_suffix):
        row_labels = [lbl for _, lbl in TABLE_DIMS]
        row_label_to_dim = {lbl: dim for dim, lbl in TABLE_DIMS}
        selected_row_label = st.radio(
            "Row factor",
            options=row_labels,
            horizontal=True,
            key=f"large_row_factor_{key_suffix}",
        )
        row_dim = row_label_to_dim[selected_row_label]
        col_dims = [(d, lbl) for d, lbl in TABLE_DIMS if d != row_dim]
        return row_dim, col_dims

    def _render_simple_metric(metric_key, metric_title, key_suffix, lower_is_better=False, source_df=None):
        metric_df = source_df if source_df is not None else df
        row_dim, col_dims = _factor_tabs(key_suffix)
        col_tabs = st.tabs([lbl for _, lbl in col_dims])
        style_fn = _style_bold_min if lower_is_better else _style_bold_max
        for idx, (col_dim, _col_lbl) in enumerate(col_dims):
            with col_tabs[idx]:
                st.caption(f"{metric_title}: rows = {TABLE_DIM_LABELS[row_dim].lower()}, columns = {TABLE_DIM_LABELS[col_dim].lower()}.")
                tables = _build_metric_tables(metric_df, metric_key, row_dim, col_dim)
                if not tables:
                    st.info("No rows matched the current filters for this layout.")
                    continue
                _render_average_and_extremes_simple(metric_df, metric_key, row_dim, col_dim, style_fn)
                st.markdown("### Detailed Configuration Tables")
                st.caption("Configuration-specific tables for the current filters (one block per configuration context).")
                for ctx_map, table_df, numeric_df in tables:
                    st.markdown(_context_header(ctx_map))
                    st.dataframe(
                        style_fn(table_df, id_col=TABLE_DIM_LABELS[row_dim], numeric_df=numeric_df),
                        use_container_width=True,
                        hide_index=True,
                    )

    def _render_variant_metric(variant_specs, metric_title, key_suffix):
        row_dim, col_dims = _factor_tabs(key_suffix)
        col_tabs = st.tabs([lbl for _, lbl in col_dims])
        for idx, (col_dim, _col_lbl) in enumerate(col_dims):
            with col_tabs[idx]:
                sublabels = " / ".join(disp for disp, _mk in variant_specs)
                st.caption(f"{metric_title}: grouped columns ({sublabels}).")
                tables = _build_variant_metric_tables(df, variant_specs, row_dim, col_dim)
                if not tables:
                    st.info("No rows matched the current filters for this layout.")
                    continue
                _render_average_and_extremes_variant(df, row_dim, col_dim, variant_specs)
                st.markdown("### Detailed Configuration Tables")
                st.caption("Configuration-specific tables for the current filters (one block per configuration context).")
                for ctx_map, table_df, numeric_df in tables:
                    st.markdown(_context_header(ctx_map))
                    st.dataframe(
                        _style_bold_max(table_df, id_col=(TABLE_DIM_LABELS[row_dim], ""), numeric_df=numeric_df),
                        use_container_width=True,
                        hide_index=True,
                    )

    def _render_posthoc_auroc(metric_title="AUROC (%)", pairwise_classes=None):
        selected_scores = [s for s in POSTHOC_SCORE_NAMES if st.session_state.get(f"res_large_knownness_score_{s}", POSTHOC_SCORE_DEFAULTS.get(s, True))]
        if not selected_scores:
            st.info("Select at least one Knownness Score in the sidebar.")
            return
        selected_score_labels = [POSTHOC_SCORE_LABELS[s] for s in selected_scores]

        dims = []
        for dim_spec in TABLE_DIMS:
            if dim_spec[0] == "optimizer":
                dims.append(("knownness_score", "Knownness Score"))
            dims.append(dim_spec)
        labels = {k: v for k, v in dims}
        row_labels = [lbl for _, lbl in dims]
        row_label_to_dim = {lbl: dim for dim, lbl in dims}
        selected_row_label = st.radio(
            "Row factor",
            options=row_labels,
            horizontal=True,
            key="large_row_factor_posthoc_auroc",
        )
        row_dim = row_label_to_dim[selected_row_label]
        col_dims = [(d, lbl) for d, lbl in dims if d != row_dim]
        col_tabs = st.tabs([lbl for _, lbl in col_dims])

        def _score_value(row, score_name):
            if pairwise_classes is not None:
                return _pairwise_auroc_posthoc_value(row, score_name, pairwise_classes[0], pairwise_classes[1])
            return row.get(f"auroc_{score_name}")

        split_by_score = row_dim == "knownness_score"
        score_list_txt = ", ".join(selected_score_labels)

        def _build_score_df(col_dim):
            split = split_by_score or col_dim == "knownness_score"
            rows = []
            for row in df.to_dict("records"):
                if split:
                    for score_name in selected_scores:
                        val = _score_value(row, score_name)
                        if val is None or pd.isna(val):
                            continue
                        out = dict(row)
                        out["knownness_score"] = POSTHOC_SCORE_LABELS.get(score_name, score_name)
                        out["posthoc_auroc"] = val
                        rows.append(out)
                    continue
                vals = []
                for score_name in selected_scores:
                    val = _score_value(row, score_name)
                    if val is not None and not pd.isna(val):
                        vals.append(float(val))
                if not vals:
                    continue
                out = dict(row)
                out["posthoc_auroc"] = float(pd.Series(vals, dtype=float).mean())
                rows.append(out)
            return pd.DataFrame(rows), split

        def _build(row_dim, col_dim):
            score_df, split = _build_score_df(col_dim)
            if score_df.empty:
                return [], split
            active_dims = list(dims) if split else [d for d in dims if d[0] != "knownness_score"]
            context_dims = [d for d, _ in active_dims if d not in {row_dim, col_dim}]
            tables = defaultdict(lambda: defaultdict(list))
            for row in score_df.to_dict("records"):
                context_key = tuple(row.get(dim) for dim in context_dims)
                tables[context_key][(row.get(row_dim), row.get(col_dim))].append(row.get("posthoc_auroc"))
            out = []
            for context_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
                cell_map = tables[context_key]
                row_vals = sorted({rk for rk, _ in cell_map.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
                col_vals = sorted({ck for _, ck in cell_map.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
                rows_out, num_rows = [], []
                for row_val in row_vals:
                    row_obj = {labels[row_dim]: _format_dim_value(row_dim, row_val)}
                    num_row = {labels[row_dim]: _format_dim_value(row_dim, row_val)}
                    for col_val in col_vals:
                        col_label = _format_dim_value(col_dim, col_val)
                        vals = [v for v in cell_map.get((row_val, col_val), []) if v is not None and not pd.isna(v)]
                        if not vals:
                            row_obj[col_label] = "-"
                            num_row[col_label] = None
                            continue
                        ser = pd.Series(vals, dtype=float)
                        mean = float(ser.mean())
                        std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                        n = int(len(ser))
                        row_obj[col_label] = format_run_cell_mean_std("auroc", mean, std, n)
                        num_row[col_label] = mean
                    rows_out.append(row_obj)
                    num_rows.append(num_row)
                ctx_map = {dim: value for dim, value in zip(context_dims, context_key)}
                out.append((ctx_map, pd.DataFrame(rows_out), pd.DataFrame(num_rows)))
            return out, split

        def _ctx_header(ctx_map):
            return " | ".join(
                f"{labels[dim]}={_format_dim_value(dim, value)}"
                for dim, value in ctx_map.items()
                if dim in labels
            )

        def _render_summary_tables(tables):
            summary_cells = defaultdict(list)
            summary_row_order = []
            summary_col_order = []
            row_title = labels[row_dim]
            for _ctx_map, table_df, numeric_df in tables:
                if table_df.empty or numeric_df.empty:
                    continue
                col_names = [c for c in numeric_df.columns if c != row_title]
                for idx_row, row in numeric_df.iterrows():
                    row_lbl = table_df.iloc[idx_row][row_title]
                    if row_lbl not in summary_row_order:
                        summary_row_order.append(row_lbl)
                    for col_lbl in col_names:
                        val = row.get(col_lbl)
                        if val is None or pd.isna(val):
                            continue
                        if col_lbl not in summary_col_order:
                            summary_col_order.append(col_lbl)
                        summary_cells[(row_lbl, col_lbl)].append(float(val))
            if not summary_row_order or not summary_col_order:
                return
            summary_row_order = sorted(summary_row_order, key=lambda v: _formatted_dim_sort_key(row_dim, v))
            summary_col_order = sorted(summary_col_order, key=lambda v: _formatted_dim_sort_key(col_dim, v))
            st.markdown("### Average Table")
            st.caption("Mean +/- std over table-level means across all matching configuration blocks in this section.")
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
                        row[clbl] = format_run_cell_mean_std("auroc", mean, std, n)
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

        for idx, (col_dim, _col_lbl) in enumerate(col_dims):
            with col_tabs[idx]:
                tables, split = _build(row_dim, col_dim)
                if split:
                    st.caption(f"{metric_title} is split by post-hoc Knownness Score: {score_list_txt}.")
                else:
                    st.caption(f"{metric_title} shown here is the average of selected Knownness Scores: {score_list_txt}.")
                if not tables:
                    st.error("No rows matched this layout. The selected result JSONs may be missing required post-hoc knownness fields.")
                    continue
                _render_summary_tables(tables)
                st.markdown("### Detailed Configuration Tables")
                st.caption("Configuration-specific tables for the current filters (one block per configuration context).")
                for ctx_map, table_df, numeric_df in tables:
                    st.markdown(_ctx_header(ctx_map))
                    st.dataframe(
                        _style_bold_max(table_df, id_col=labels[row_dim], numeric_df=numeric_df),
                        use_container_width=True,
                        hide_index=True,
                    )

    def _render_factor_variation():
        metric_options = {
            "AUROC": ("auroc", "AUROC (%)"),
            "CS accuracy": ("cs_accuracy", "CS accuracy (%)"),
            "OS accuracy": ("os_accuracy", "OS accuracy (%)"),
        }
        selected_metric_label = st.radio(
            "Metric",
            options=list(metric_options.keys()),
            horizontal=True,
            key="large_factor_variation_metric",
        )
        metric_key, metric_title = metric_options[selected_metric_label]
        st.caption(
            "Each cell is the mean difference for the selected metric between two factor levels, "
            "computed on matched configurations that differ only in that factor."
        )
        cfg_df = _aggregate_config_metrics(df, [metric_key])
        if cfg_df.empty or cfg_df[metric_key].dropna().empty:
            st.info("No rows available for the selected metric.")
            return

        def _factor_level_value(dim, row):
            return row.get(dim)

        def _signature_without_factor(dim, row):
            return tuple((k, row.get(k)) for k in cfg_df.columns if k in dict(TABLE_DIMS) and k != dim)

        factor_tabs = st.tabs([lbl for _, lbl in TABLE_DIMS])
        for ti, (factor_dim, factor_label) in enumerate(TABLE_DIMS):
            with factor_tabs[ti]:
                level_metric = defaultdict(dict)
                for _, row in cfg_df.iterrows():
                    sig = _signature_without_factor(factor_dim, row)
                    fv = _factor_level_value(factor_dim, row)
                    level_metric[sig][fv] = row.get(metric_key)

                levels = sorted(
                    {fv for sig_map in level_metric.values() for fv in sig_map.keys()},
                    key=lambda v: _dim_sort_key(factor_dim, v),
                )
                if len(levels) < 2:
                    st.info(f"Need at least two distinct {factor_label} levels under current filters.")
                    continue

                rows_out = []
                for row_lv in levels:
                    row_out = {factor_label: _format_dim_value(factor_dim, row_lv)}
                    for col_lv in levels:
                        if row_lv == col_lv:
                            row_out[_format_dim_value(factor_dim, col_lv)] = "—"
                            continue
                        deltas = []
                        for sig_map in level_metric.values():
                            if row_lv in sig_map and col_lv in sig_map:
                                deltas.append(float(sig_map[col_lv]) - float(sig_map[row_lv]))
                        if not deltas:
                            row_out[_format_dim_value(factor_dim, col_lv)] = "—"
                            continue
                        ser = pd.Series(deltas, dtype=float)
                        mean = float(ser.mean())
                        std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                        n = int(len(ser))
                        if metric_key == "auroc":
                            mean *= 100.0
                            std *= 100.0
                        row_out[_format_dim_value(factor_dim, col_lv)] = f"{mean:.4f} ± {std:.4f} (n={n})"
                    rows_out.append(row_out)

                st.markdown(f"#### {factor_label} pairwise Δ ({metric_title})")
                pair_df = pd.DataFrame(rows_out)
                if pair_df.empty:
                    st.info("No factor variation rows available.")
                    continue
                styled = _style_bold_max(pair_df, id_col=factor_label).set_table_styles(
                    [
                        {"selector": "thead th", "props": [("font-weight", "bold")]},
                        {"selector": "tbody td:nth-child(1)", "props": [("font-weight", "bold")]},
                    ],
                    overwrite=False,
                )
                st.dataframe(styled, use_container_width=True, hide_index=True)

    def _render_target_relationships():
        st.caption(
            "Spearman relationship and pairwise inversion rate between AUROC and CS accuracy across matched "
            "configurations in each factor cell."
        )
        cfg_df = _aggregate_config_metrics(df, ["auroc", "cs_accuracy"])
        if cfg_df.empty or cfg_df["auroc"].dropna().empty or cfg_df["cs_accuracy"].dropna().empty:
            st.info("No rows available for AUROC / CS accuracy relationship analysis.")
            return

        row_labels = [lbl for _, lbl in TABLE_DIMS]
        row_label_to_dim = {lbl: dim for dim, lbl in TABLE_DIMS}
        selected_row_label = st.radio(
            "Row factor",
            options=row_labels,
            key="large_target_row_factor",
            horizontal=True,
        )
        row_dim = row_label_to_dim[selected_row_label]
        col_dims = [(d, lbl) for d, lbl in TABLE_DIMS if d != row_dim]
        col_tabs = st.tabs([lbl for _, lbl in col_dims])

        def _rho_cell(x: pd.Series, y: pd.Series):
            sub = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
            n = int(len(sub))
            if n < 2 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
                return None, n
            rho = sub["x"].corr(sub["y"], method="spearman")
            if pd.isna(rho):
                return None, n
            return float(rho), n

        def _inversion_rate_cell(x: pd.Series, y: pd.Series):
            sub = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
            if len(sub) < 2:
                return None, 0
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
                return None, 0
            return float(discordant / comparable), comparable

        for ti, (col_dim, _col_label) in enumerate(col_dims):
            with col_tabs[ti]:
                context_dims = [d for d, _ in TABLE_DIMS if d not in {row_dim, col_dim}]
                table_map = defaultdict(lambda: defaultdict(list))
                for _, row in cfg_df.iterrows():
                    key = tuple(row.get(dim) for dim in context_dims)
                    table_map[key][(row.get(row_dim), row.get(col_dim))].append((row.get("auroc"), row.get("cs_accuracy")))

                rows_out = []
                inv_rows_out = []
                row_values = sorted({rk for ctx in table_map.values() for rk, _ in ctx.keys()}, key=lambda v: _dim_sort_key(row_dim, v))
                col_values = sorted({ck for ctx in table_map.values() for _, ck in ctx.keys()}, key=lambda v: _dim_sort_key(col_dim, v))
                for row_lv in row_values:
                    rho_row = {selected_row_label: _format_dim_value(row_dim, row_lv)}
                    inv_row = {selected_row_label: _format_dim_value(row_dim, row_lv)}
                    for col_lv in col_values:
                        cell_label = _format_dim_value(col_dim, col_lv)
                        if row_lv == col_lv:
                            rho_row[cell_label] = "-"
                            inv_row[cell_label] = "-"
                            continue
                        all_a = []
                        all_b = []
                        for _ctx_key, cell_map in table_map.items():
                            if (row_lv, col_lv) not in cell_map:
                                continue
                            for a_val, b_val in cell_map[(row_lv, col_lv)]:
                                if a_val is not None and b_val is not None:
                                    all_a.append(a_val)
                                    all_b.append(b_val)
                        rho, n = _rho_cell(pd.Series(all_a), pd.Series(all_b))
                        inv_rate, comparable = _inversion_rate_cell(pd.Series(all_a), pd.Series(all_b))
                        rho_row[cell_label] = "-" if rho is None else f"{rho:.3f} (n={n})"
                        inv_row[cell_label] = "-" if inv_rate is None else f"{inv_rate:.3f} (n={comparable})"
                    rows_out.append(rho_row)
                    inv_rows_out.append(inv_row)

                st.markdown("### Spearman Table")
                rel_df = pd.DataFrame(rows_out)
                if rel_df.empty:
                    st.info("No relationship rows available.")
                    return
                st.dataframe(rel_df, use_container_width=True, hide_index=True)

                st.markdown("### Pairwise inversion rate")
                inv_df = pd.DataFrame(inv_rows_out)
                if inv_df.empty:
                    st.info("No inversion rows available.")
                    return
                st.dataframe(
                    _style_bold_min(inv_df, id_col=selected_row_label),
                    use_container_width=True,
                    hide_index=True,
                )

    table_categories = [
        "OSR",
        "Closed Set Accuracy",
        "Factor variation",
        "Geometric Analysis",
        "Target Relationships",
        "Time",
    ]
    selected_table_category = st.radio(
        "Table category",
        options=table_categories,
        horizontal=True,
        key="large_tables_category_selector",
    )

    if selected_table_category == "OSR":
        osr_metrics = {
            "AUROC": ("simple", "auroc", "AUROC (%)"),
            "Pairwise AUROC": ("pairwise", "pairwise_auroc", "Pairwise AUROC (%)"),
            "AUPR": ("dual", ("aupr_in", "aupr_out"), "AUPR"),
            "FPR95": ("simple", "fpr95", "FPR95 (lower is better, [0,1])"),
            "OSCR": ("simple", "oscr", "OSCR"),
            "OS accuracy": ("triplet", "os_accuracy", "OS accuracy (%)"),
            "UK accuracy": ("triplet", "unknown_accuracy", "UK accuracy (%)"),
        }
        selected_metric_label = st.radio(
            "OSR metric",
            options=list(osr_metrics.keys()),
            horizontal=True,
            key="large_metric_selector_osr",
        )
        kind, metric_payload, title = osr_metrics[selected_metric_label]
        if kind == "simple" and metric_payload == "auroc":
            _render_posthoc_auroc()
        elif kind == "triplet":
            st.caption(f"{title} table includes default, BLS, and EVT as grouped subcolumns.")
            _render_variant_metric(
                [("default", metric_payload), ("BLS", f"{metric_payload}_bls"), ("EVT", f"{metric_payload}_evt")],
                title,
                f"triplet_{metric_payload}",
            )
        elif kind == "dual":
            st.caption("AUPR table includes grouped subcolumns: in / out.")
            mk_a, mk_b = metric_payload
            _render_variant_metric(
                [("in", mk_a), ("out", mk_b)],
                title,
                f"dual_{mk_a}_{mk_b}",
            )
        elif kind == "pairwise":
            train_classes, test_classes = _available_pairwise_auroc_classes(df)
            if not train_classes or not test_classes:
                st.info("No `pairwise_auroc` matrix data found in the current result JSON files.")
            else:
                c_train, c_test = st.columns(2)
                datasets_for_labels = sorted(df["dataset"].dropna().astype(str).unique().tolist())
                with c_train:
                    train_cls = st.selectbox(
                        "Train class",
                        options=train_classes,
                        key="large_pairwise_auroc_train_class",
                        format_func=lambda x: _auroc_option_label(x, datasets_for_labels),
                    )
                with c_test:
                    test_default_idx = next(
                        (i for i, cls in enumerate(test_classes) if str(cls) != str(train_cls)),
                        0,
                    )
                    test_cls = st.selectbox(
                        "Test class",
                        options=test_classes,
                        index=test_default_idx,
                        key="large_pairwise_auroc_test_class",
                        format_func=lambda x: _auroc_option_label(x, datasets_for_labels),
                    )
                if str(train_cls).lower() != "all" and str(train_cls) == str(test_cls):
                    st.info("Same-class pairwise AUROC is undefined. Select a different test class.")
                else:
                    metric_title = f"Pairwise AUROC (%) - train class {train_cls} vs test class {test_cls}"
                    _render_posthoc_auroc(metric_title=metric_title, pairwise_classes=(train_cls, test_cls))
        else:
            metric_df = df
            metric_key = metric_payload
            metric_title = title
            _render_simple_metric(
                metric_key,
                metric_title,
                f"simple_{metric_payload}",
                lower_is_better=(metric_payload == "fpr95"),
                source_df=metric_df,
            )
    elif selected_table_category == "Closed Set Accuracy":
        _render_simple_metric("cs_accuracy", "CS accuracy (%)", "cs_accuracy")
    elif selected_table_category == "Factor variation":
        _render_factor_variation()
    elif selected_table_category == "Geometric Analysis":
        _render_geometry_analysis(df)
    elif selected_table_category == "Target Relationships":
        _render_target_relationships()
    else:
        _render_simple_metric("wall_time_seconds", "Wall time (queue wall-clock per run)", "wall_time")


def _render_graph_gallery(df, image_col, section_title, factor_dim, key_prefix):
    grouped = _group_graph_rows(df, factor_dim, image_col)
    if not grouped:
        st.info(f"No {section_title.lower()} found for the current filters.")
        return
    for gi, (fixed_dims, key, rows) in enumerate(grouped):
        if gi > 0:
            st.markdown("---")
        st.markdown(_graph_group_header(fixed_dims, key))
        st.caption(f"{len(rows)} run(s) varying {GRAPH_DIM_LABELS[factor_dim].lower()}.")
        for row in rows:
            st.markdown(_run_display_label(row, factor_dim))
            st.image(row[image_col], use_container_width=True)


def _render_graphs(df):
    factor_label = st.radio("Comparison factor", options=[label for _, label in GRAPH_FACTOR_DIMS], horizontal=True)
    factor_dim = next(dim for dim, label in GRAPH_FACTOR_DIMS if label == factor_label)
    subpages = ["Loss and scores", "Confusion matrix", "Known/Unknown AUROC matrix"]
    selected_subpage = st.radio("Graph view", options=subpages, horizontal=True)
    if selected_subpage == "Loss and scores":
        st.caption("Saved training loss / validation graphs under `graphs/loss_and_scores_seed_*.png`.")
        _render_graph_gallery(df, "graph_path", "Loss and scores", factor_dim, "loss_gallery")
    elif selected_subpage == "Confusion matrix":
        st.caption("Saved confusion matrices under `confusion_matrix/confusion_matrix_seed_*.png`.")
        _render_graph_gallery(df, "confusion_path", "Confusion matrix", factor_dim, "cm_gallery")
    else:
        st.caption("Saved pairwise matrices under `known_unknown_auroc_matrix/known_unknown_auroc_matrix_seed_*.png`.")
        _render_graph_gallery(
            df,
            "known_unknown_auroc_matrix_path",
            "Known/Unknown AUROC matrix",
            factor_dim,
            "ku_auroc_gallery",
        )


def _target_auroc_value(row, target):
    if target == "Overall":
        return _safe_float(row.get("auroc"))
    val = _pairwise_auroc_value(row.get("pairwise_auroc_train_all"), "all", target)
    return val


def _available_target_options(df):
    targets = set()
    for payload in df.get("pairwise_auroc_train_all", []):
        if not isinstance(payload, dict):
            continue
        targets.update(str(x) for x in (payload.get("test_classes") or []))
    numeric_targets = []
    for t in targets:
        ti = _safe_int(t)
        if ti is not None and ti >= 10:
            numeric_targets.append(str(ti))
    return ["Overall"] + sorted(numeric_targets, key=lambda x: int(x))


def _target_label(target, df):
    if target == "Overall":
        return "Overall unknown set"
    datasets = sorted(df["dataset"].dropna().astype(str).unique().tolist()) if "dataset" in df.columns else []
    return _auroc_option_label(target, datasets)


def _target_context_key(row):
    return (
        row.get("method_display"),
        row.get("dataset"),
        row.get("pool_variant"),
        row.get("model_display"),
        row.get("optimizer"),
        row.get("epochs"),
        row.get("batch_size"),
        row.get("cd_lr"),
        row.get("weight_decay"),
        row.get("momentum"),
        row.get("seed"),
    )


def _target_pool_values(df, target):
    values = defaultdict(list)
    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        val = _target_auroc_value(row, target)
        if val is None or pd.isna(val):
            continue
        values[(pool, _target_context_key(row))].append(float(val) * 100.0)
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in values.items() if v}


def _pool_context_metric_values(df, metric_col):
    values = defaultdict(list)
    if metric_col not in df.columns:
        return {}
    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        val = _safe_float(row.get(metric_col))
        if val is None or pd.isna(val):
            continue
        values[(pool, _target_context_key(row))].append(float(val))
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in values.items() if v}


def _summarize_deltas(deltas):
    vals = [float(x) for x in deltas if x is not None and not pd.isna(x)]
    if not vals:
        return None
    ser = pd.Series(vals, dtype=float)
    pos = int((ser > 0).sum())
    neg = int((ser < 0).sum())
    n = int(len(ser))
    support = max(pos, neg) / n if n else 0.0
    return {
        "mean": float(ser.mean()),
        "median": float(ser.median()),
        "std": float(ser.std(ddof=0)) if n > 1 else 0.0,
        "n": n,
        "pos": pos,
        "neg": neg,
        "support": support,
        "direction": "helps" if pos >= neg else "hurts",
    }


def _effect_strength_label(summary, min_effect=1.0, min_support=0.75, min_directional_support=0.60):
    if not summary:
        return "no data"
    direction = summary["direction"]
    if summary["support"] < min_directional_support:
        return f"very weak {direction}"
    if abs(summary["mean"]) < min_effect or summary["support"] < min_support:
        return f"weak {direction}"
    return f"consistent {direction}"


def _summary_support_label(summary):
    if not summary:
        return "-"
    return f"{max(summary['pos'], summary['neg'])}/{summary['n']}"


def _pool_effect_rows_for_target(df, target):
    values = _target_pool_values(df, target)
    rows = []
    for start_pool, end_pool, effect_label, class_label, comparison in POOL_EFFECT_COMPARISONS:
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas = [values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts]
        summary = _summarize_deltas(deltas)
        if not summary:
            continue
        rows.append({
            "Intervention": effect_label,
            "Class": class_label,
            "Comparison": comparison,
            "Mean delta": summary["mean"],
            "Median delta": summary["median"],
            "Support": f"{max(summary['pos'], summary['neg'])}/{summary['n']}",
            "Direction": summary["direction"],
            "Signal": _effect_strength_label(summary),
            "_support_ratio": summary["support"],
        })
    return rows


def _pool_swap_rows_for_target(df, target):
    values = _target_pool_values(df, target)
    rows = []
    for start_pool, end_pool, swap_label, effect_label, comparison in POOL_SWAP_COMPARISONS:
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas = [values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts]
        summary = _summarize_deltas(deltas)
        if not summary:
            continue
        rows.append({
            "Swap": swap_label,
            "Intervention": effect_label,
            "Comparison": comparison,
            "Mean delta": summary["mean"],
            "Median delta": summary["median"],
            "Support": f"{max(summary['pos'], summary['neg'])}/{summary['n']}",
            "Direction": summary["direction"],
            "Signal": _effect_strength_label(summary),
            "_support_ratio": summary["support"],
        })
    return rows


def _target_pool_rank_rows(df, target):
    values = _target_pool_values(df, target)
    by_pool = defaultdict(list)
    for (pool, _ctx), val in values.items():
        by_pool[pool].append(val)
    rows = []
    for pool, vals in by_pool.items():
        ser = pd.Series(vals, dtype=float)
        rows.append({
            "Pool": pool,
            "Classes": ", ".join(_class_label_for_dataset("cifar10-100", c).split(" (", 1)[0] for c in sorted(CIFAR10_100_POOL_CLASSES[pool])),
            "Mean AUROC": float(ser.mean()),
            "Std": float(ser.std(ddof=0)) if len(ser) > 1 else 0.0,
            "Runs": int(len(ser)),
        })
    rows.sort(key=lambda r: (-r["Mean AUROC"], _pool_sort_key(r["Pool"])))
    return rows


def _target_family_comparison_rows(df, target):
    values = _target_pool_values(df, target)
    rows = []
    for family, pools in CIFAR10_100_POOL_FAMILIES.items():
        if family == "All pools":
            continue
        vals = [val for (pool, _ctx), val in values.items() if pool in set(pools)]
        if not vals:
            continue
        ser = pd.Series(vals, dtype=float)
        rows.append({
            "Family": family,
            "Pools": ", ".join(pools),
            "Mean AUROC": float(ser.mean()),
            "Std": float(ser.std(ddof=0)) if len(ser) > 1 else 0.0,
            "Runs": int(len(ser)),
        })
    rows.sort(key=lambda r: -r["Mean AUROC"])
    return rows


def _target_effect_guide_rows(df, targets):
    rows = []
    for target in targets:
        if target == "Overall":
            continue
        interventions = _pool_effect_rows_for_target(df, target)
        if not interventions:
            continue
        best = max(interventions, key=lambda r: abs(r["Mean delta"]) * float(r["_support_ratio"]))
        strong = [r for r in interventions if str(r["Signal"]).startswith("consistent ")]
        weak = [r for r in interventions if not str(r["Signal"]).startswith("consistent ")]
        rows.append({
            "Target": _target_label(target, df),
            "Strongest intervention": best["Intervention"],
            "Class": best["Class"],
            "Mean delta": best["Mean delta"],
            "Support": best["Support"],
            "Signal score": abs(best["Mean delta"]) * float(best["_support_ratio"]),
            "Consistent add tests": len(strong),
            "Weak / mixed add tests": len(weak),
        })
    rows.sort(key=lambda r: -r["Signal score"])
    return rows


def _signal_score_from_row(row):
    support_token = str(row.get("Support") or "0/0").split("/", 1)
    try:
        support = float(support_token[0]) / float(support_token[1])
    except (TypeError, ValueError, ZeroDivisionError):
        support = 0.0
    try:
        delta = abs(float(row.get("Mean delta")))
    except (TypeError, ValueError):
        delta = 0.0
    return delta * support


def _comparison_group_summary(df, target, comparisons):
    values = _target_pool_values(df, target)
    deltas = []
    for start_pool, end_pool in comparisons:
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas.extend(values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts)
    return _summarize_deltas(deltas)


@st.cache_data(show_spinner=False)
def _known_class_rates_from_confusion(confusion_json_path):
    path = Path(str(confusion_json_path or ""))
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}
    cm = payload.get("confusion_matrix") or []
    row_labels = payload.get("confusion_matrix_row_labels") or []
    col_labels = payload.get("confusion_matrix_col_labels") or []
    if not cm or not row_labels or not col_labels:
        return {}
    rates = {}
    unknown_idx = col_labels.index("unknown") if "unknown" in col_labels else None
    for row_idx, row_label in enumerate(row_labels):
        label = str(row_label)
        if not label.startswith("known_"):
            continue
        try:
            cls = int(label.split("_", 1)[1])
        except (TypeError, ValueError):
            continue
        if row_idx >= len(cm):
            continue
        row = cm[row_idx]
        total = float(sum(row))
        if total <= 0:
            continue
        correct_idx = col_labels.index(label) if label in col_labels else None
        correct = float(row[correct_idx]) if correct_idx is not None and correct_idx < len(row) else 0.0
        rejected = float(row[unknown_idx]) if unknown_idx is not None and unknown_idx < len(row) else 0.0
        rates[cls] = {
            "csa": 100.0 * correct / total,
            "reject": 100.0 * rejected / total,
        }
    return rates


def _retained_known_csa_value(row, retained_classes):
    rates = _known_class_rates_from_confusion(row.get("confusion_json_path"))
    vals = []
    for cls in retained_classes:
        item = rates.get(int(cls))
        if item is not None and item.get("csa") is not None:
            vals.append(float(item["csa"]))
    if not vals:
        return None
    return float(pd.Series(vals, dtype=float).mean())


def _retained_csa_group_summary(df, comparisons):
    row_groups = defaultdict(list)
    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        row_groups[(pool, _target_context_key(row))].append(row)
    deltas = []
    for start_pool, end_pool in comparisons:
        retained_classes = sorted(CIFAR10_100_POOL_CLASSES[start_pool] & CIFAR10_100_POOL_CLASSES[end_pool])
        if not retained_classes:
            continue
        start_contexts = {ctx for pool, ctx in row_groups if pool == start_pool}
        end_contexts = {ctx for pool, ctx in row_groups if pool == end_pool}
        for ctx in sorted(start_contexts & end_contexts):
            start_vals = [_retained_known_csa_value(row, retained_classes) for row in row_groups[(start_pool, ctx)]]
            end_vals = [_retained_known_csa_value(row, retained_classes) for row in row_groups[(end_pool, ctx)]]
            start_vals = [v for v in start_vals if v is not None and not pd.isna(v)]
            end_vals = [v for v in end_vals if v is not None and not pd.isna(v)]
            if not start_vals or not end_vals:
                continue
            deltas.append(float(pd.Series(end_vals, dtype=float).mean()) - float(pd.Series(start_vals, dtype=float).mean()))
    return _summarize_deltas(deltas)


def _class_short_label(class_idx):
    label = _class_label_for_dataset("cifar10-100", int(class_idx))
    return str(label).split(" (", 1)[0]


def _pool_class_list(pool):
    return sorted(CIFAR10_100_POOL_CLASSES.get(str(pool).strip().upper(), set()))


def _intervention_pair_specs(kind=None):
    rows = []
    for start_pool, end_pool, effect_label, class_label, comparison in POOL_EFFECT_COMPARISONS:
        before = set(_pool_class_list(start_pool))
        after = set(_pool_class_list(end_pool))
        rows.append(
            {
                "kind": "add",
                "effect": effect_label,
                "start_pool": start_pool,
                "end_pool": end_pool,
                "incoming_classes": sorted(after - before),
                "outgoing_classes": [],
                "reference_classes": sorted(before),
                "changed_label": class_label,
                "comparison": comparison,
            }
        )
    for start_pool, end_pool, swap_label, effect_label, comparison in POOL_SWAP_COMPARISONS:
        before = set(_pool_class_list(start_pool))
        after = set(_pool_class_list(end_pool))
        rows.append(
            {
                "kind": "swap",
                "effect": f"swap {swap_label}",
                "start_pool": start_pool,
                "end_pool": end_pool,
                "incoming_classes": sorted(after - before),
                "outgoing_classes": sorted(before - after),
                "reference_classes": sorted(before & after),
                "changed_label": effect_label,
                "comparison": comparison,
            }
        )
    if kind:
        rows = [r for r in rows if r["kind"] == kind]
    return rows


def _semantic_inter_cache_keys(dataset_key, source_kind, *, run_dir=None, seed=None):
    max_options = [0, 128] if source_kind == "custom" else [0, 128]
    for max_images in max_options:
        base_key = {
            "dataset_key": str(dataset_key),
            "use_train": False,
            "max_images_per_class": int(max_images),
            "batch_size": 32,
            "source_kind": str(source_kind),
            "pairwise_target_samples": int(SEMANTIC_PAIRWISE_TARGET_SAMPLES),
            "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
            "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
        }
        key = dict(base_key)
        if source_kind == "custom":
            key["run_dir"] = str(run_dir)
            key["seed"] = int(seed)
            key["include_unknown_head"] = False
        yield key
        if source_kind == "dino":
            key_with_unknown_flag = dict(base_key)
            key_with_unknown_flag["include_unknown_head"] = False
            yield key_with_unknown_flag
        elif source_kind == "custom":
            key_without_unknown_flag = dict(base_key)
            key_without_unknown_flag["run_dir"] = str(run_dir)
            key_without_unknown_flag["seed"] = int(seed)
            yield key_without_unknown_flag


def _semantic_within_cache_keys(dataset_key="cifar10"):
    for max_images in (0, 128):
        yield {
            "dataset_key": str(dataset_key),
            "use_train": True,
            "max_images_per_class": int(max_images),
            "batch_size": 32,
            "source_kind": "dino",
            "pairwise_target_samples": int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES),
            "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
            "metrics_version": SEMANTIC_WITHIN_CACHE_VERSION,
        }


def _pair_key(a, b):
    aa, bb = int(a), int(b)
    return tuple(sorted((aa, bb)))


def _pair_metric_lookup_from_rows(pair_rows, value_col):
    grouped = defaultdict(list)
    for row in pair_rows or []:
        a = _safe_int(row.get("class_index"))
        b = _safe_int(row.get("other_class_index"))
        if a is None or b is None or a == b:
            continue
        val = _safe_float(row.get(value_col))
        if val is None or pd.isna(val):
            continue
        grouped[_pair_key(a, b)].append(float(val))
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in grouped.items() if v}


def _class_metric_lookup_from_rows(rows, metric_key):
    grouped = defaultdict(list)
    for row in rows or []:
        cls = _safe_int(row.get("class_index"))
        if cls is None:
            continue
        if str(row.get("metric_key") or "") != str(metric_key):
            continue
        val = _safe_float(row.get("value_mean"))
        if val is None or pd.isna(val):
            continue
        grouped[int(cls)].append(float(val))
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in grouped.items() if v}


@st.cache_data(show_spinner=False)
def _dino_cifar10_pair_metric_lookup(value_col):
    for key in _semantic_inter_cache_keys("cifar10", "dino"):
        cached = load_class_similarity_cache("semantic_inter", key)
        if cached is not None:
            return _pair_metric_lookup_from_rows(cached.get("pair_rows") or [], value_col)
    return {}


@st.cache_data(show_spinner=False)
def _dino_cifar10_within_metric_lookup(metric_key):
    for key in _semantic_within_cache_keys("cifar10"):
        cached = load_class_similarity_cache("semantic_within", key)
        if cached is not None:
            return _class_metric_lookup_from_rows(cached, metric_key)
    cache_dir = CUSTOM_DIVERSITY_RESULT_ROOT / "class_similarity_cache" / "dino" / "semantic_within"
    for path in sorted(cache_dir.glob("*.json")) if cache_dir.is_dir() else []:
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        matching = [
            row
            for row in rows
            if str(row.get("dataset") or "") == "cifar10"
            and str(row.get("source_kind") or "") == "dino"
        ]
        if matching:
            return _class_metric_lookup_from_rows(matching, metric_key)
    return {}


@st.cache_data(show_spinner=False)
def _basic_custom_metric_lookups(model_key, value_col, dataset_key="cifar10"):
    lookups = []
    for run in discover_custom_model_runs(CUSTOM_DIVERSITY_RESULT_ROOT):
        if str(run.get("dataset")) != "cifar10+cifar100":
            continue
        if str(run.get("method")).strip().lower() not in {"none", "basic", "originals"}:
            continue
        run_model = _canonical_model_name(run.get("model"))
        if model_key != "__all__" and run_model != _canonical_model_name(model_key):
            continue
        for seed in run.get("seeds", []) or []:
            for key in _semantic_inter_cache_keys(dataset_key, "custom", run_dir=run.get("run_dir"), seed=int(seed)):
                cached = load_class_similarity_cache("semantic_inter", key)
                if cached is None:
                    continue
                lookup = _pair_metric_lookup_from_rows(cached.get("pair_rows") or [], value_col)
                if lookup:
                    lookups.append(lookup)
                break
    return lookups


def _basic_custom_model_options():
    models = []
    for run in discover_custom_model_runs(CUSTOM_DIVERSITY_RESULT_ROOT):
        if str(run.get("dataset")) != "cifar10+cifar100":
            continue
        if str(run.get("method")).strip().lower() not in {"none", "basic", "originals"}:
            continue
        model = _canonical_model_name(run.get("model"))
        if model and model not in models:
            models.append(model)
    return sorted(models, key=_model_display_sort_key)


def _pool_pairwise_metric(pool, intra_metric):
    spec = INTRA_POOL_DINO_METRICS[intra_metric]
    lookup = _dino_cifar10_pair_metric_lookup(spec["score_col"])
    classes = _pool_class_list(pool)
    vals = []
    for idx, a in enumerate(classes):
        for b in classes[idx + 1 :]:
            val = lookup.get(_pair_key(a, b))
            if val is not None:
                vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _pool_within_class_metric(pool, within_metric):
    spec = WITHIN_CLASS_DINO_METRICS[within_metric]
    lookup = _dino_cifar10_within_metric_lookup(spec["metric_key"])
    vals = []
    for cls in _pool_class_list(pool):
        val = lookup.get(int(cls))
        if val is not None:
            vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _pool_within_class_metric_total(pool, within_metric):
    spec = WITHIN_CLASS_DINO_METRICS[within_metric]
    lookup = _dino_cifar10_within_metric_lookup(spec["metric_key"])
    vals = []
    for cls in _pool_class_list(pool):
        val = lookup.get(int(cls))
        if val is not None:
            vals.append(float(val))
    return float(pd.Series(vals, dtype=float).sum()) if vals else None


def _nearest_basic_inter_metric(incoming_classes, reference_classes, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    incoming = [int(x) for x in incoming_classes or []]
    refs = [int(x) for x in reference_classes or []]
    if not incoming or not refs:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"]):
        candidates = []
        for inc in incoming:
            for ref in refs:
                val = lookup.get(_pair_key(inc, ref))
                if val is not None:
                    candidates.append(float(val))
        if candidates:
            if bool(spec["lower_is_closer"]):
                run_vals.append(min(candidates))
            else:
                run_vals.append(max(candidates))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _average_basic_inter_metric(incoming_classes, reference_classes, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    incoming = [int(x) for x in incoming_classes or []]
    refs = [int(x) for x in reference_classes or []]
    if not incoming or not refs:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"]):
        candidates = []
        for inc in incoming:
            for ref in refs:
                val = lookup.get(_pair_key(inc, ref))
                if val is not None:
                    candidates.append(float(val))
        if candidates:
            run_vals.append(float(pd.Series(candidates, dtype=float).mean()))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _pool_target_inter_metric(pool, target, *, model_key, inter_metric):
    target_idx = _safe_int(target)
    if target_idx is None:
        return None
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    pool_classes = _pool_class_list(pool)
    if not pool_classes:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"], dataset_key="cifar10-to-cifar100"):
        candidates = []
        for cls in pool_classes:
            val = lookup.get(_pair_key(cls, target_idx))
            if val is not None:
                candidates.append(float(val))
        if candidates:
            run_vals.append(min(candidates) if bool(spec["lower_is_closer"]) else max(candidates))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _pool_target_pool_average_metric(pool, target, *, model_key, inter_metric):
    target_idx = _safe_int(target)
    if target_idx is None:
        return None
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    pool_classes = _pool_class_list(pool)
    if not pool_classes:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"], dataset_key="cifar10-to-cifar100"):
        candidates = []
        for cls in pool_classes:
            val = lookup.get(_pair_key(cls, target_idx))
            if val is not None:
                candidates.append(float(val))
        if candidates:
            run_vals.append(float(pd.Series(candidates, dtype=float).mean()))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _pool_unknown_target_average_metric(pool, target, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    pool_classes = _pool_class_list(pool)
    if not pool_classes:
        return None
    target_idx = _safe_int(target)
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"], dataset_key="cifar10-to-cifar100"):
        if target == "Overall":
            target_ids = sorted({int(b) for _a, b in lookup if int(b) >= 10})
        elif target_idx is not None:
            target_ids = [int(target_idx)]
        else:
            target_ids = []
        candidates = []
        for cls in pool_classes:
            for tgt in target_ids:
                val = lookup.get(_pair_key(cls, tgt))
                if val is not None:
                    candidates.append(float(val))
        if candidates:
            run_vals.append(float(pd.Series(candidates, dtype=float).mean()))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _known_unknown_similarity_delta(start_pool, end_pool, target, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    before = _pool_unknown_target_average_metric(start_pool, target, model_key=model_key, inter_metric=inter_metric)
    after = _pool_unknown_target_average_metric(end_pool, target, model_key=model_key, inter_metric=inter_metric)
    if before is None or after is None or pd.isna(before) or pd.isna(after):
        return None
    if bool(spec["lower_is_closer"]):
        return float(before) - float(after)
    return float(after) - float(before)


def _format_optional_float(value):
    return f"{float(value):.2f}" if value is not None and not pd.isna(value) else "-"


def _pool_intervention_pair_rows_for_target(df, target, specs, *, diversity_target, model_key, inter_metric, within_metric):
    values = _target_pool_values(df, target)
    rows = []
    known_unknown_col = "Known-unknown diversity delta"
    added_known_col = "Added-vs-known average"
    within_delta_col = "Within-known intra-class total delta"
    for spec in specs:
        start_pool = spec["start_pool"]
        end_pool = spec["end_pool"]
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas = [values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts]
        summary = _summarize_deltas(deltas)
        if not summary:
            continue
        retained = _retained_csa_group_summary(df, [(start_pool, end_pool)])
        before_within_total = _pool_within_class_metric_total(start_pool, within_metric)
        after_within_total = _pool_within_class_metric_total(end_pool, within_metric)
        within_delta = (
            float(after_within_total) - float(before_within_total)
            if before_within_total is not None and after_within_total is not None
            else None
        )
        rows.append(
            {
                "Intervention pair": f"{start_pool} -> {end_pool}",
                "Comparison": spec["comparison"],
                known_unknown_col: _known_unknown_similarity_delta(
                    start_pool,
                    end_pool,
                    diversity_target,
                    model_key=model_key,
                    inter_metric=inter_metric,
                ),
                added_known_col: _average_basic_inter_metric(
                    spec.get("incoming_classes") or [],
                    spec.get("reference_classes") or [],
                    model_key=model_key,
                    inter_metric=inter_metric,
                ),
                within_delta_col: within_delta,
                "AUROC delta": summary["mean"],
                "AUROC support": _summary_support_label(summary),
                "AUROC signal": _effect_strength_label(summary),
                "Retained CSA delta": retained["mean"] if retained else None,
                "Retained CSA support": _summary_support_label(retained),
                "Retained CSA signal": _effect_strength_label(retained),
                "_support_ratio": summary["support"],
                "_auroc_signal": abs(float(summary["mean"])) * float(summary["support"]),
                "_retained_csa_support_ratio": retained["support"] if retained else None,
                "_retained_csa_signal": (
                    abs(float(retained["mean"])) * float(retained["support"])
                    if retained
                    else None
                ),
            }
        )
    return rows


def _format_intervention_pair_df(rows):
    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    numeric_cols = [
        "AUROC delta",
        "Retained CSA delta",
    ]
    numeric_cols.extend(
        c
        for c in df_out.columns
        if c
        in {
            "Known-unknown diversity delta",
            "Added-vs-known average",
            "Within-known intra-class total delta",
        }
    )
    for col in numeric_cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].map(_format_optional_float)
    return df_out.drop(columns=[c for c in df_out.columns if c.startswith("_")], errors="ignore")


def _correlation_strength_label(value):
    if value is None or pd.isna(value):
        return "-"
    abs_value = abs(float(value))
    if abs_value >= 0.70:
        strength = "strong"
    elif abs_value >= 0.40:
        strength = "moderate"
    elif abs_value >= 0.20:
        strength = "weak"
    else:
        strength = "minimal"
    direction = "positive" if float(value) > 0 else "negative" if float(value) < 0 else "flat"
    return f"{strength} {direction}"


def _intervention_pair_correlation_df(rows):
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    metric_cols = {}
    for col in raw.columns:
        if (
            col
            in {
                "Known-unknown diversity delta",
                "Added-vs-known average",
                "Within-known intra-class total delta",
            }
        ):
            metric_cols[col] = col
    outcome_cols = {
        "AUROC delta": "AUROC delta",
        "Retained CSA delta": "CSA retained delta",
    }
    corr_rows = []
    for metric_col, metric_label in metric_cols.items():
        if metric_col not in raw.columns:
            continue
        for outcome_col, outcome_label in outcome_cols.items():
            if outcome_col not in raw.columns:
                continue
            pair_df = raw[[metric_col, outcome_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 3 or pair_df[metric_col].nunique() < 2 or pair_df[outcome_col].nunique() < 2:
                continue
            pearson = pair_df[metric_col].corr(pair_df[outcome_col], method="pearson")
            spearman = pair_df[metric_col].corr(pair_df[outcome_col], method="spearman")
            corr_rows.append(
                {
                    "Diversity metric": metric_label,
                    "Outcome": outcome_label,
                    "Pairs": len(pair_df),
                    "Pearson r": pearson,
                    "Spearman rho": spearman,
                    "Read": _correlation_strength_label(spearman),
                }
            )
    out = pd.DataFrame(corr_rows)
    if out.empty:
        return out
    out["Pearson r"] = out["Pearson r"].map(_format_optional_float)
    out["Spearman rho"] = out["Spearman rho"].map(_format_optional_float)
    return out


def _config_diversity_correlation_df(df, target, *, model_key, inter_metric, intra_metric, within_metric):
    rows = []
    within_inter_col = INTRA_POOL_DINO_METRICS[intra_metric]["column"]
    within_intra_col = WITHIN_CLASS_DINO_METRICS[within_metric]["column"]
    known_unknown_nearest_col = f"Known-unknown inter-class nearest {INTER_CLASS_DIVERSITY_METRICS[inter_metric]['column']}"
    known_unknown_pool_col = f"Known-unknown pool-average {INTER_CLASS_DIVERSITY_METRICS[inter_metric]['column']}"
    unknown_targets = [t for t in _available_target_options(df) if t != "Overall"]
    known_unknown_cache = {}

    def _known_unknown_value(pool, metric_name, metric_fn):
        cache_key = (str(pool), str(target), str(metric_name), str(model_key), str(inter_metric))
        if cache_key in known_unknown_cache:
            return known_unknown_cache[cache_key]
        if target != "Overall":
            out = metric_fn(pool, target, model_key=model_key, inter_metric=inter_metric)
        else:
            vals = [
                metric_fn(pool, unknown_target, model_key=model_key, inter_metric=inter_metric)
                for unknown_target in unknown_targets
            ]
            vals = [float(v) for v in vals if v is not None and not pd.isna(v)]
            out = float(pd.Series(vals, dtype=float).mean()) if vals else None
        known_unknown_cache[cache_key] = out
        return out

    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        auroc = _target_auroc_value(row, target)
        csa = _safe_float(row.get("cs_accuracy"))
        item = {
            "Pool": pool,
            "Pool variant": row.get("pool_variant"),
            "Method": row.get("method_display"),
            "Model": row.get("model_display"),
            "Seed": row.get("seed"),
            within_inter_col: _pool_pairwise_metric(pool, intra_metric),
            within_intra_col: _pool_within_class_metric(pool, within_metric),
            known_unknown_nearest_col: _known_unknown_value(pool, "nearest", _pool_target_inter_metric),
            known_unknown_pool_col: _known_unknown_value(pool, "pool_average", _pool_target_pool_average_metric),
            "AUROC": None if auroc is None or pd.isna(auroc) else float(auroc) * 100.0,
            "CSA": csa,
        }
        rows.append(item)
    data = pd.DataFrame(rows)
    if data.empty:
        return pd.DataFrame(), data

    metric_cols = [
        within_inter_col,
        within_intra_col,
        known_unknown_nearest_col,
        known_unknown_pool_col,
    ]
    outcome_cols = ["AUROC", "CSA"]
    corr_rows = []
    for metric_col in metric_cols:
        for outcome_col in outcome_cols:
            if metric_col not in data.columns or outcome_col not in data.columns:
                continue
            pair_df = data[[metric_col, outcome_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 3 or pair_df[metric_col].nunique() < 2 or pair_df[outcome_col].nunique() < 2:
                continue
            pearson = pair_df[metric_col].corr(pair_df[outcome_col], method="pearson")
            spearman = pair_df[metric_col].corr(pair_df[outcome_col], method="spearman")
            corr_rows.append(
                {
                    "Diversity metric": metric_col,
                    "Outcome": outcome_col,
                    "Rows": len(pair_df),
                    "Pearson r": _format_optional_float(pearson),
                    "Spearman rho": _format_optional_float(spearman),
                    "Read": _correlation_strength_label(spearman),
                }
            )
    return pd.DataFrame(corr_rows), data


def _render_diversity_metric_controls(key_prefix):
    model_options = ["__all__"] + _basic_custom_model_options()
    model_labels = {"__all__": "All Basic custom models"}
    model_labels.update({m: _display_model(m) for m in model_options if m != "__all__"})
    control_cols = st.columns(4)
    with control_cols[0]:
        model_key = st.radio(
            "Inter-class custom model",
            options=model_options,
            key=f"{key_prefix}_inter_model",
            format_func=lambda x: model_labels.get(x, str(x)),
            horizontal=True,
        )
    with control_cols[1]:
        inter_metric = st.radio(
            "Inter-class metric",
            options=list(INTER_CLASS_DIVERSITY_METRICS.keys()),
            key=f"{key_prefix}_inter_metric",
            horizontal=True,
        )
    with control_cols[2]:
        intra_metric = st.radio(
            "Within-known inter-class DINO metric",
            options=list(INTRA_POOL_DINO_METRICS.keys()),
            key=f"{key_prefix}_intra_metric",
            horizontal=True,
        )
    with control_cols[3]:
        within_metric = st.radio(
            "Within-known intra-class/pool DINO metric",
            options=list(WITHIN_CLASS_DINO_METRICS.keys()),
            key=f"{key_prefix}_within_metric",
            horizontal=True,
        )
    return model_key, inter_metric, intra_metric, within_metric


def _render_intervention_pair_metric_controls(df, target, key_prefix):
    target_options = _available_target_options(df)
    default_target = target if target in target_options else "Overall"
    model_options = ["__all__"] + _basic_custom_model_options()
    model_labels = {"__all__": "All Basic custom models"}
    model_labels.update({m: _display_model(m) for m in model_options if m != "__all__"})
    control_cols = st.columns(4)
    with control_cols[0]:
        diversity_target = st.selectbox(
            "Known-unknown target",
            options=target_options,
            index=target_options.index(default_target) if default_target in target_options else 0,
            key=f"{key_prefix}_diversity_target",
            format_func=lambda t: _target_label(t, df),
        )
    with control_cols[1]:
        model_key = st.radio(
            "Custom embedding model",
            options=model_options,
            key=f"{key_prefix}_inter_model",
            format_func=lambda x: model_labels.get(x, str(x)),
            horizontal=True,
        )
    with control_cols[2]:
        inter_metric = st.radio(
            "Inter-class metric",
            options=list(INTER_CLASS_DIVERSITY_METRICS.keys()),
            key=f"{key_prefix}_inter_metric",
            horizontal=True,
        )
    with control_cols[3]:
        within_metric = st.radio(
            "Within-class DINO metric",
            options=list(WITHIN_CLASS_DINO_METRICS.keys()),
            key=f"{key_prefix}_within_metric",
            horizontal=True,
        )
    return diversity_target, model_key, inter_metric, within_metric


def _render_diversity_correlation_table(df, target, key_prefix):
    model_key, inter_metric, intra_metric, within_metric = _render_diversity_metric_controls(key_prefix)
    corr_table, data = _config_diversity_correlation_df(
        df,
        target,
        model_key=model_key,
        inter_metric=inter_metric,
        intra_metric=intra_metric,
        within_metric=within_metric,
    )
    st.markdown("**Diversity/outcome correlation**")
    st.caption(
        "Computed across all visible experiment configs, not only intervention pairs. "
        "Outcomes are AUROC and CSA levels for each row."
    )
    if corr_table.empty:
        st.info("Not enough complete config rows to compute diversity/outcome correlations.")
    else:
        st.dataframe(corr_table, use_container_width=True, hide_index=True)
    st.markdown("#### Config rows used")
    if data.empty:
        st.info("No config rows matched the current filters.")
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)


def _render_intervention_pair_tables(df, target, key_prefix):
    diversity_target, model_key, inter_metric, within_metric = _render_intervention_pair_metric_controls(df, target, key_prefix)
    st.caption(
        "Known-unknown diversity delta is normalized so positive means the after pool is more similar to the selected unknown target. "
        "Added-vs-known average is the average custom inter-class score from incoming classes to before-pool classes. "
        "Within-known intra-class total delta is the DINO within-class total after minus before."
    )

    st.markdown("**Intervention pairs**")
    for effect_label, _comparisons in EFFECT_OVERVIEW_GROUPS:
        specs = [s for s in _intervention_pair_specs() if s["effect"] == effect_label]
        if not specs:
            continue
        rows = _pool_intervention_pair_rows_for_target(
            df,
            target,
            specs,
            diversity_target=diversity_target,
            model_key=model_key,
            inter_metric=inter_metric,
            within_metric=within_metric,
        )
        st.markdown(f"#### {effect_label}")
        table = _format_intervention_pair_df(rows)
        if table.empty:
            st.info("No matched intervention-pair rows are available for the current filters.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)


def _wide_effect_summary_rows(df, targets, include_overall=True):
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    rows = []
    for target in target_list:
        out = {"Target": _target_label(target, df)}
        best_score = -1.0
        best_intervention = "-"
        for prefix, comparisons in EFFECT_OVERVIEW_GROUPS:
            summary = _comparison_group_summary(df, target, comparisons)
            if summary is None:
                out[f"{prefix} delta"] = "-"
                out[f"{prefix} support"] = "-"
                out[f"{prefix} signal"] = "-"
                continue
            support = f"{max(summary['pos'], summary['neg'])}/{summary['n']}"
            score = abs(float(summary["mean"])) * float(summary["support"])
            out[f"{prefix} delta"] = float(summary["mean"])
            out[f"{prefix} support"] = support
            out[f"{prefix} signal"] = score
            if score > best_score:
                best_score = score
                best_intervention = prefix
        out["Strongest intervention"] = best_intervention
        out["Best signal"] = best_score if best_score >= 0 else None
        rows.append(out)
    return rows


def _effect_target_rows(df, targets, label, comparisons, include_overall=True):
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    retained_csa = _retained_csa_group_summary(df, comparisons)
    retained_delta = retained_csa["mean"] if retained_csa else None
    retained_support = f"{max(retained_csa['pos'], retained_csa['neg'])}/{retained_csa['n']}" if retained_csa else "-"
    rows = []
    for target in target_list:
        summary = _comparison_group_summary(df, target, comparisons)
        if summary is None:
            continue
        signal = abs(float(summary["mean"])) * float(summary["support"])
        rows.append({
            "Target": _target_label(target, df),
            "AUROC delta": float(summary["mean"]),
            "AUROC support": f"{max(summary['pos'], summary['neg'])}/{summary['n']}",
            "AUROC signal": signal,
            "Retained CSA delta": retained_delta,
            "Retained CSA support": retained_support,
        })
    rows.sort(key=lambda r: float(r["AUROC signal"]), reverse=True)
    return rows


def _wide_pool_family_rows(df, targets, include_overall=True):
    rows = []
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    for target in target_list:
        family_rows = {r["Family"]: r for r in _target_family_comparison_rows(df, target)}
        rank_rows = _target_pool_rank_rows(df, target)
        out = {"Target": _target_label(target, df)}
        for family in ("Vehicle-heavy", "Animal-heavy", "Mixed dog"):
            item = family_rows.get(family)
            out[f"{family} mean"] = float(item["Mean AUROC"]) if item else None
        if rank_rows:
            out["Full pool mean"] = next((float(r["Mean AUROC"]) for r in rank_rows if r["Pool"] == "A"), None)
            out["Best pool"] = rank_rows[0]["Pool"]
            out["Best pool mean"] = float(rank_rows[0]["Mean AUROC"])
            out["Worst pool"] = rank_rows[-1]["Pool"]
            out["Worst pool mean"] = float(rank_rows[-1]["Mean AUROC"])
            out["Pool spread"] = float(rank_rows[0]["Mean AUROC"]) - float(rank_rows[-1]["Mean AUROC"])
        rows.append(out)
    return rows


def _effect_repetition_rows(df, targets, include_overall=True):
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    rows = []
    effect_order = {label: idx for idx, (label, _comparisons) in enumerate(EFFECT_OVERVIEW_GROUPS)}
    for label, comparisons in EFFECT_OVERVIEW_GROUPS:
        summaries = []
        for target in target_list:
            summary = _comparison_group_summary(df, target, comparisons)
            if summary is not None:
                summaries.append(summary)
        if not summaries:
            continue
        deltas = [float(s["mean"]) for s in summaries]
        signals = [abs(float(s["mean"])) * float(s["support"]) for s in summaries]
        retained_csa = _retained_csa_group_summary(df, comparisons)
        csa_delta = float(retained_csa["mean"]) if retained_csa else None
        csa_signal = (abs(float(retained_csa["mean"])) * float(retained_csa["support"])) if retained_csa else None
        csa_increase = f"{retained_csa['pos']}/{retained_csa['n']}" if retained_csa else "-"
        increased = sum(1 for d in deltas if d > 0)
        rows.append({
            "Intervention": label,
            "AUROC Δ": f"{float(pd.Series(deltas, dtype=float).mean()):.2f} ± {float(pd.Series(deltas, dtype=float).std(ddof=0)):.2f}",
            "Increase AUROC": f"{increased}/{len(deltas)}",
            "AUROC signal": float(pd.Series(signals, dtype=float).mean()),
            "CSA Δ": csa_delta,
            "Increase CSA": csa_increase,
            "CSA signal": csa_signal,
            "_sort_signal": float(pd.Series(signals, dtype=float).mean()),
            "_sort_order": effect_order.get(label, 9999),
        })
    rows.sort(key=lambda r: int(r.get("_sort_order") or 9999))
    return rows


def _format_wide_summary_df(rows):
    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    for col in df_out.columns:
        if col.startswith("_") or col in {"Target", "Intervention", "AUROC Δ", "Increase AUROC", "Increase CSA"} or col.endswith("support") or col in {"Strongest intervention", "Best pool", "Worst pool"}:
            continue
        df_out[col] = df_out[col].map(lambda x: f"{float(x):.2f}" if x is not None and not pd.isna(x) else "-")
    return df_out.drop(columns=[c for c in df_out.columns if c.startswith("_")], errors="ignore")


def _sort_wide_effect_rows(rows, sort_label):
    if not rows:
        return rows
    if sort_label == "Best signal":
        return sorted(rows, key=lambda r: float(r.get("Best signal") or -1.0), reverse=True)
    key = f"{sort_label} signal"
    return sorted(rows, key=lambda r: float(r.get(key) or -1.0), reverse=True)


def _format_delta_df(rows):
    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    for col in ("Mean delta", "Median delta", "Mean AUROC", "Std", "Signal score"):
        if col in df_out.columns:
            df_out[col] = df_out[col].map(lambda x: f"{float(x):.2f}" if x is not None and not pd.isna(x) else "-")
    return df_out.drop(columns=[c for c in ("_support_ratio",) if c in df_out.columns])


def _json_safe_value(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            return _json_safe_value(value.item())
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, float):
        return value if pd.notna(value) else None
    if not isinstance(value, (str, bytes)):
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
    return value


def _json_safe_records(rows):
    return [_json_safe_value(row) for row in (rows or [])]


def _stable_json_hash(payload):
    safe_payload = _json_safe_value(payload)
    raw = json.dumps(safe_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _large_selected_filter_signature(df):
    dims = [
        "dataset",
        "pool_base",
        "pool_variant",
        "method_display",
        "model_display",
        "optimizer",
        "epochs",
        "batch_size",
        "cd_lr",
        "weight_decay",
        "momentum",
        "seed",
    ]
    payload = {"row_count": int(len(df))}
    for col in dims:
        if col not in df.columns:
            continue
        vals = df[col].dropna().map(lambda v: _json_safe_value(v)).tolist()
        payload[col] = sorted({str(v) for v in vals})
    return _stable_json_hash(payload)


def large_results_source_fingerprint(df):
    rows = []
    if "json_path" not in df.columns:
        return _stable_json_hash({"cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION, "rows": []})
    for path_text in sorted(str(p) for p in df["json_path"].dropna().tolist()):
        path = Path(path_text)
        try:
            stat = path.stat()
            rows.append(
                {
                    "json_path": str(path),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "size": int(stat.st_size),
                }
            )
        except OSError:
            rows.append({"json_path": str(path), "missing": True})
    return _stable_json_hash({"cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION, "rows": rows})


def large_pool_insight_cache_key(workspace_key, filter_signature, table_type, target=None, effect=None):
    return _stable_json_hash(
        {
            "cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION,
            "workspace_key": workspace_key,
            "filter_signature": filter_signature,
            "table_type": table_type,
            "target": target,
            "effect": effect,
        }
    )


def large_pool_insight_cache_path(cache_key):
    return LARGE_POOL_INSIGHT_CACHE_ROOT / f"{cache_key}.json"


def load_large_pool_insight_cache(cache_key, source_fingerprint):
    path = large_pool_insight_cache_path(cache_key)
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    meta = payload.get("metadata") if isinstance(payload, dict) else {}
    if not isinstance(meta, dict):
        return None
    if meta.get("cache_version") != LARGE_POOL_INSIGHT_CACHE_VERSION:
        return None
    if meta.get("source_fingerprint") != source_fingerprint:
        return None
    return payload


def save_large_pool_insight_cache(cache_key, metadata, payload):
    LARGE_POOL_INSIGHT_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    path = large_pool_insight_cache_path(cache_key)
    out = {
        "metadata": _json_safe_value(metadata),
        "payload": _json_safe_value(payload),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return path


def _large_pool_cache_metadata(workspace_key, filter_signature, source_fingerprint, table_type, target=None, effect=None):
    return {
        "cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION,
        "workspace_key": workspace_key,
        "filter_signature": filter_signature,
        "table_type": table_type,
        "target": target,
        "effect": effect,
        "source_fingerprint": source_fingerprint,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _get_or_compute_large_pool_cache(
    workspace_key,
    filter_signature,
    source_fingerprint,
    table_type,
    compute_fn,
    target=None,
    effect=None,
):
    cache_key = large_pool_insight_cache_key(
        workspace_key=workspace_key,
        filter_signature=filter_signature,
        table_type=table_type,
        target=target,
        effect=effect,
    )
    cached = load_large_pool_insight_cache(cache_key, source_fingerprint)
    if cached is not None:
        return cached.get("payload") or {}, True
    payload = compute_fn()
    metadata = _large_pool_cache_metadata(
        workspace_key=workspace_key,
        filter_signature=filter_signature,
        source_fingerprint=source_fingerprint,
        table_type=table_type,
        target=target,
        effect=effect,
    )
    save_large_pool_insight_cache(cache_key, metadata, payload)
    return payload, False


def _render_cache_status(from_cache):
    st.caption("Loaded from persistent derived cache." if from_cache else "Computed once and saved to persistent derived cache.")


def _intervention_pair_payload(
    df,
    target,
    selected_effect=None,
    *,
    diversity_target="Overall",
    model_key="__all__",
    inter_metric="Centroid projection score",
    within_metric="Pairwise projection",
):
    specs = [
        s
        for s in _intervention_pair_specs()
        if selected_effect is None or s["effect"] == selected_effect
    ]
    rows = _pool_intervention_pair_rows_for_target(
        df,
        target,
        specs,
        diversity_target=diversity_target,
        model_key=model_key,
        inter_metric=inter_metric,
        within_metric=within_metric,
    )
    table_df = _format_intervention_pair_df(rows)
    corr_df = _intervention_pair_correlation_df(rows)
    return {
        "table_rows": _json_safe_records(table_df.to_dict("records") if not table_df.empty else []),
        "correlation_rows": _json_safe_records(corr_df.to_dict("records") if not corr_df.empty else []),
    }


def _render_cached_intervention_pair_payload(payload, selected_effect):
    st.markdown("**Intervention pairs**")
    st.caption(
        "Each intervention is split into concrete before/after pool pairs. The table keeps outcome deltas/support/signals "
        "plus known-unknown similarity delta, added-vs-known diversity, and within-known intra-class total delta."
    )
    st.markdown(f"#### {selected_effect}")
    table_rows = payload.get("table_rows") or []
    if not table_rows:
        st.info("No matched intervention-pair rows are available for the current filters.")
    else:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
    st.markdown("#### Diversity/outcome correlation")
    st.caption(
        "Computed across the visible intervention-pair rows for this scope using AUROC delta and retained CSA delta."
    )
    corr_rows = payload.get("correlation_rows") or []
    if not corr_rows:
        st.info("Not enough complete intervention-pair diversity values to compute correlations.")
    else:
        st.dataframe(pd.DataFrame(corr_rows), use_container_width=True, hide_index=True)


def _render_pool_insights(df, workspace_key="main_experiments"):
    if "cifar10-100" not in set(df["dataset"].dropna().astype(str)):
        st.info("Target-specific pool insights are currently available for CIFAR10+100 runs.")
        return
    target_options = _available_target_options(df)
    if len(target_options) <= 1:
        st.info("No `pairwise_auroc_train_all` target-class metrics found in the current filters.")
        return

    st.caption("Matched comparisons use the current sidebar filters and align method, model, variant, optimizer, hyperparameters, and seed.")
    filter_signature = _large_selected_filter_signature(df)
    source_fingerprint = large_results_source_fingerprint(df)

    pool_insight_scope = st.radio(
        "Pool insight scope",
        options=["Overall", "Selected target"],
        horizontal=True,
        key="large_pool_insights_scope",
    )

    if pool_insight_scope == "Overall":
        overall_table = st.radio(
            "Overall table",
            options=[
                "Intervention repetition",
                "Intervention-specific target table",
                "Target pool-family overview",
                "Intervention pairs",
                "Diversity correlation",
            ],
            horizontal=True,
            key="large_pool_insights_overall_table",
        )

        if overall_table == "Intervention repetition":
            st.markdown("**Intervention repetition across targets**")
            payload, from_cache = _get_or_compute_large_pool_cache(
                workspace_key,
                filter_signature,
                source_fingerprint,
                table_type="overall_intervention_repetition",
                compute_fn=lambda: {
                    "table_rows": _json_safe_records(
                        _format_wide_summary_df(_effect_repetition_rows(df, target_options, include_overall=True)).to_dict("records")
                    )
                },
            )
            _render_cache_status(from_cache)
            repetition_df = pd.DataFrame(payload.get("table_rows") or [])
            if repetition_df.empty:
                st.info("No aggregate intervention repetition data is available for the current filters.")
            else:
                st.caption("Counts are across the overall target plus individual CIFAR-100 targets. Mean/min/max delta are computed from each target's matched-context mean delta.")
                st.dataframe(repetition_df, use_container_width=True, hide_index=True)
        elif overall_table == "Intervention-specific target table":
            selected_effect = st.radio(
                "Intervention",
                options=[label for label, _comparisons in EFFECT_OVERVIEW_GROUPS],
                horizontal=True,
                key="large_pool_insights_overall_effect",
            )
            st.markdown(f"**{selected_effect} target table**")
            st.caption("Sorted by AUROC signal. Retained CSA is computed only on classes shared by the compared pools.")
            effect_lookup = dict(EFFECT_OVERVIEW_GROUPS)
            payload, from_cache = _get_or_compute_large_pool_cache(
                workspace_key,
                filter_signature,
                source_fingerprint,
                table_type="overall_intervention_target_table",
                effect=selected_effect,
                compute_fn=lambda: {
                    "table_rows": _json_safe_records(
                        _format_wide_summary_df(
                            _effect_target_rows(
                                df,
                                target_options,
                                selected_effect,
                                effect_lookup[selected_effect],
                                include_overall=True,
                            )
                        ).to_dict("records")
                    )
                },
            )
            _render_cache_status(from_cache)
            effect_df = pd.DataFrame(payload.get("table_rows") or [])
            if effect_df.empty:
                st.info("No target-level data is available for this intervention under the current filters.")
            else:
                st.dataframe(effect_df, use_container_width=True, hide_index=True)
        elif overall_table == "Target pool-family overview":
            st.markdown("**Target pool-family overview**")
            payload, from_cache = _get_or_compute_large_pool_cache(
                workspace_key,
                filter_signature,
                source_fingerprint,
                table_type="overall_pool_family_overview",
                compute_fn=lambda: {
                    "table_rows": _json_safe_records(
                        _format_wide_summary_df(_wide_pool_family_rows(df, target_options, include_overall=True)).to_dict("records")
                    )
                },
            )
            _render_cache_status(from_cache)
            family_df = pd.DataFrame(payload.get("table_rows") or [])
            if family_df.empty:
                st.info("No pool-family data is available for the current filters.")
            else:
                st.dataframe(family_df, use_container_width=True, hide_index=True)
        elif overall_table == "Intervention pairs":
            _render_intervention_pair_tables(df, "Overall", key_prefix="large_pool_insights_overall_intervention")
        else:
            _render_diversity_correlation_table(df, "Overall", key_prefix="large_pool_insights_overall_diversity")
        return

    st.markdown("**Selected-target drilldown**")
    selected_target = st.selectbox(
        "Target",
        options=target_options,
        key="large_pool_insights_target",
        format_func=lambda t: _target_label(t, df),
    )

    target_table = st.radio(
        "Selected-target table",
        options=["Pool ranking", "Pool-family comparison", "Intervention pairs"],
        horizontal=True,
        key="large_pool_insights_target_table",
    )

    if target_table == "Pool ranking":
        payload, from_cache = _get_or_compute_large_pool_cache(
            workspace_key,
            filter_signature,
            source_fingerprint,
            table_type="selected_target_pool_ranking",
            target=selected_target,
            compute_fn=lambda: {"table_rows": _json_safe_records(_target_pool_rank_rows(df, selected_target))},
        )
        _render_cache_status(from_cache)
        rank_rows = payload.get("table_rows") or []
        if rank_rows:
            best, worst = rank_rows[0], rank_rows[-1]
            c1, c2, c3 = st.columns(3)
            best_mean = _safe_float(best.get("Mean AUROC")) or 0.0
            worst_mean = _safe_float(worst.get("Mean AUROC")) or 0.0
            c1.metric("Best pool", f"{best['Pool']}", f"{best_mean:.2f} AUROC")
            c2.metric("Worst pool", f"{worst['Pool']}", f"{worst_mean:.2f} AUROC")
            c3.metric("Spread", f"{best_mean - worst_mean:.2f} pts")
        st.markdown("**Pool ranking for selected target**")
        st.dataframe(_format_delta_df(rank_rows), use_container_width=True, hide_index=True)
    elif target_table == "Pool-family comparison":
        st.markdown("**Pool-family comparison**")
        payload, from_cache = _get_or_compute_large_pool_cache(
            workspace_key,
            filter_signature,
            source_fingerprint,
            table_type="selected_target_pool_family_comparison",
            target=selected_target,
            compute_fn=lambda: {"table_rows": _json_safe_records(_target_family_comparison_rows(df, selected_target))},
        )
        _render_cache_status(from_cache)
        family_rows = payload.get("table_rows") or []
        st.dataframe(_format_delta_df(family_rows), use_container_width=True, hide_index=True)
    else:
        _render_intervention_pair_tables(df, selected_target, key_prefix="large_pool_insights_target_intervention")


def _render_insights(df, workspace_key="main_experiments"):
    insight_pages = ["Pool insights", "Ranking"]
    selected_insight = st.radio(
        "Insight view",
        options=insight_pages,
        horizontal=True,
        key="large_insight_view",
    )
    if selected_insight == "Pool insights":
        _render_pool_insights(df, workspace_key=workspace_key)
        return

    st.caption("High-level summaries for the current filter selection.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runs", f"{len(df)}")
    c2.metric("Methods", f"{df['method_display'].nunique()}")
    c3.metric("Pools", f"{df['pool_base'].nunique()}")
    c4.metric("Models", f"{df['model_display'].nunique()}")

    metric_labels = [label for key, label in METRIC_SPECS if key != "wall_time_seconds"]
    selected_metric_label = st.radio("Ranking metric", options=metric_labels, horizontal=True, key="large_insight_metric")
    metric_key = next(key for key, label in METRIC_SPECS if label == selected_metric_label)
    work = df[df[metric_key].notna()].copy()
    if work.empty:
        st.info("No rows available for the selected ranking metric.")
        return

    agg = (
        work.groupby(
            ["method_display", "dataset", "pool_base", "pool_variant", "model_display", "optimizer", "epochs", "batch_size", "cd_lr", "weight_decay", "momentum"],
            dropna=False,
        )[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["display"] = agg.apply(
        lambda r: format_run_cell_mean_std(metric_key, r["mean"], r["std"] if r["count"] > 1 else 0.0, int(r["count"])),
        axis=1,
    )
    ascending = metric_is_lower_better(metric_key)
    agg = agg.sort_values(["mean"], ascending=ascending, kind="mergesort")
    st.markdown(f"**Top runs by {selected_metric_label}** ({metric_direction_word(metric_key)})")
    st.dataframe(
        agg[
            [
                "method_display",
                "dataset",
                "pool_base",
                "pool_variant",
                "model_display",
                "optimizer",
                "epochs",
                "batch_size",
                "cd_lr",
                "weight_decay",
                "momentum",
                "display",
            ]
        ].rename(
            columns={
                "method_display": "Method",
                "dataset": "Dataset",
                "pool_base": "Pool",
                "pool_variant": "Pool variant",
                "model_display": "Model",
                "optimizer": "Optimizer",
                "epochs": "Epochs",
                "batch_size": "BS",
                "cd_lr": "LR",
                "weight_decay": "WD",
                "momentum": "Momentum",
                "display": selected_metric_label,
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    per_pool = (
        work.groupby(["pool_base", "pool_variant"], dropna=False)[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    per_pool["display"] = per_pool.apply(
        lambda r: format_run_cell_mean_std(metric_key, r["mean"], r["std"] if r["count"] > 1 else 0.0, int(r["count"])),
        axis=1,
    )
    per_pool = per_pool.sort_values(
        ["pool_variant", "pool_base"],
        key=lambda s: s.map(lambda v: _dim_sort_key("pool_variant" if s.name == "pool_variant" else "pool_base", v)),
    )
    st.markdown(f"**Pool summary by {selected_metric_label}**")
    st.dataframe(
        per_pool.rename(
            columns={
                "pool_base": "Pool",
                "pool_variant": "Pool variant",
                "display": selected_metric_label,
                "count": "Runs",
            }
        )[["Pool", "Pool variant", selected_metric_label, "Runs"]],
        use_container_width=True,
        hide_index=True,
    )


def _build_geometry_analytics_df(df: pd.DataFrame):
    try:
        import geometric_analysis as ga
    except ImportError:
        return None, "Could not import geometric_analysis."

    dino_metric_rows = getattr(
        ga,
        "DINO_METRIC_ROWS",
        (
            ("global_isotropy", "Global isotropy"),
            ("local_isotropy", "Local isotropy"),
            ("local_participation_ratio", "Local participation ratio"),
            ("coverage", "Coverage"),
            ("intrinsic_dimension", "Intrinsic dimension"),
            ("local_intrinsic_dimension", "Local intrinsic dimension"),
        ),
    )
    dino_pen_ratio_rows = getattr(
        ga,
        "DINO_PENULTIMATE_RATIO_ROWS",
        (
            ("coverage_over_penultimate_spread", "Coverage / penultimate spread"),
            ("global_isotropy_ratio", "Global isotropy ratio"),
            ("local_isotropy_ratio", "Local isotropy ratio"),
            ("intrinsic_dimension_ratio", "Intrinsic dimension ratio"),
            ("local_intrinsic_dimension_ratio", "Local intrinsic dimension ratio"),
        ),
    )

    geometry_columns = []
    geometry_columns.extend(f"penultimate__{key}" for key, _label in ga.LATENT_SPACE_METRIC_ROWS)
    geometry_columns.extend(f"logits__{key}" for key, _label in ga.LATENT_SPACE_METRIC_ROWS)
    geometry_columns.extend(f"dino__{key}" for key, _label in dino_metric_rows)
    geometry_columns.extend(f"dino_penultimate__{key}" for key, _label in dino_pen_ratio_rows)
    geometry_columns.extend(f"classifier__{key}" for key, _label in ga.CLASSIFIER_SCALAR_ROWS)
    geometry_columns.extend(["classifier__weight_norms_by_logit", "circuit__gated_pattern_count", "circuit__weight_entropy"])

    rows = []
    missing_metrics_only = True
    for row in df.to_dict("records"):
        base_row = {
            "method_display": row["method_display"],
            "dataset": row["dataset"],
            "pool_base": row["pool_base"],
            "pool_variant": row["pool_variant"],
            "model_display": row["model_display"],
            "optimizer": row["optimizer"],
            "epochs": row["epochs"],
            "batch_size": row["batch_size"],
            "cd_lr": row["cd_lr"],
            "weight_decay": row["weight_decay"],
            "momentum": row["momentum"],
            "seed": row["seed"],
            "json_path": row["json_path"],
        }
        for col in geometry_columns:
            base_row[col] = None

        metrics_path = None
        json_path = Path(row["json_path"])
        geometric_path = json_path.parent.parent / "geometric" / f"geometric_seed_{row['seed']}.json"
        if geometric_path.is_file():
            metrics_path = geometric_path
        else:
            metrics_path = _resolve_latent_metrics_path(
                row["method"],
                row["dataset"],
                row["known_folder"],
                row["model"],
                row["optimizer"],
                row["epochs"],
                row["seed"],
            )
        if metrics_path is not None:
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    metrics_payload = json.load(f)
                flat = ga.flatten_saved_geometry_metrics_for_row(metrics_payload)
                base_row.update(flat)
                if flat:
                    missing_metrics_only = False
            except Exception:
                pass

        circuit_path = _resolve_circuit_analysis_path(
            row["method"],
            row["dataset"],
            row["known_folder"],
            row["model"],
            row["optimizer"],
            row["epochs"],
            row["seed"],
        )
        if circuit_path is not None:
            try:
                with open(circuit_path, "r", encoding="utf-8") as f:
                    circuit_payload = json.load(f)
                if isinstance(circuit_payload, dict):
                    base_row["circuit_analysis_path"] = str(circuit_path)
                    base_row["circuit__gated_pattern_count"] = circuit_payload.get("gated_pattern_count")
                    base_row["circuit__weight_entropy"] = circuit_payload.get("weight_entropy")
            except Exception:
                pass

        rows.append(base_row)

    if not rows:
        return pd.DataFrame(), None
    warn = None
    if missing_metrics_only:
        warn = "No geometric JSON was found for the current filters. Showing empty geometry tables with dashes."
    return pd.DataFrame(rows), warn


def _render_geometry_analysis(df: pd.DataFrame):
    try:
        import geometric_analysis as ga
    except ImportError:
        st.error("Could not import geometric_analysis.")
        return

    gdf, gerr = _build_geometry_analytics_df(df)
    if gerr:
        st.warning(gerr)
    if gdf is None or gdf.empty:
        st.info("No geometric analysis rows found for the current filters.")
        return

    st.caption(
        "Geometry tables from `geometric.json` and `circuit_analysis.json`, grouped with the same row and column layouts used elsewhere on this page."
    )

    space_options = ["Penultimate", "Logits", "Classifier", "Circuit"]
    space_options.insert(2, "DINO")
    space_options.insert(4, "DINO/Penultimate")
    space_to_metrics = {
        "Penultimate": [f"penultimate__{key}" for key, _label in ga.LATENT_SPACE_METRIC_ROWS],
        "Logits": [f"logits__{key}" for key, _label in ga.LATENT_SPACE_METRIC_ROWS],
        "DINO": [f"dino__{key}" for key, _label in dino_metric_rows],
        "DINO/Penultimate": [f"dino_penultimate__{key}" for key, _label in dino_pen_ratio_rows],
        "Classifier": [f"classifier__{key}" for key, _label in ga.CLASSIFIER_SCALAR_ROWS],
        "Circuit": ["circuit__gated_pattern_count", "circuit__weight_entropy"],
    }
    space_label_maps = {
        "Penultimate": {f"penultimate__{key}": label for key, label in ga.LATENT_SPACE_METRIC_ROWS},
        "Logits": {f"logits__{key}": label for key, label in ga.LATENT_SPACE_METRIC_ROWS},
        "DINO": {f"dino__{key}": label for key, label in dino_metric_rows},
        "DINO/Penultimate": {f"dino_penultimate__{key}": label for key, label in dino_pen_ratio_rows},
        "Classifier": {f"classifier__{key}": label for key, label in ga.CLASSIFIER_SCALAR_ROWS},
        "Circuit": {
            "circuit__gated_pattern_count": "Gated pattern count",
            "circuit__weight_entropy": "Weight entropy",
        },
    }

    def _build_complete_metric_tables(source_df: pd.DataFrame, metric_key: str, row_dim: str, col_dim: str):
        work = source_df.copy()
        if work.empty:
            return []
        context_dims = [d for d, _ in TABLE_DIMS if d not in {row_dim, col_dim}]
        tables = defaultdict(lambda: defaultdict(list))
        row_vals_all = []
        col_vals_all = []
        for row in work.to_dict("records"):
            row_val = row.get(row_dim)
            col_val = row.get(col_dim)
            if row_val not in row_vals_all:
                row_vals_all.append(row_val)
            if col_val not in col_vals_all:
                col_vals_all.append(col_val)
            ctx = tuple(row.get(dim) for dim in context_dims)
            tables[ctx][(row_val, col_val)].append(row.get(metric_key))

        out = []
        for context_key in sorted(tables.keys(), key=lambda x: tuple(_dim_sort_key(dim, value) for dim, value in zip(context_dims, x))):
            cell_map = tables[context_key]
            row_vals = sorted(row_vals_all, key=lambda v: _dim_sort_key(row_dim, v))
            col_vals = sorted(col_vals_all, key=lambda v: _dim_sort_key(col_dim, v))
            rows_out = []
            num_rows = []
            for row_val in row_vals:
                row_obj = {TABLE_DIM_LABELS[row_dim]: _format_dim_value(row_dim, row_val)}
                num_row = {TABLE_DIM_LABELS[row_dim]: _format_dim_value(row_dim, row_val)}
                for col_val in col_vals:
                    col_label = _format_dim_value(col_dim, col_val)
                    vals = [v for v in cell_map.get((row_val, col_val), []) if v is not None and not pd.isna(v)]
                    if not vals:
                        row_obj[col_label] = "-"
                        num_row[col_label] = None
                        continue
                    ser = pd.Series(vals, dtype=float)
                    mean = float(ser.mean()) if not ser.empty else None
                    std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
                    n = int(len(ser))
                    row_obj[col_label] = format_run_cell_mean_std(metric_key, mean, std, n)
                    num_row[col_label] = mean
                rows_out.append(row_obj)
                num_rows.append(num_row)
            ctx_map = {dim: value for dim, value in zip(context_dims, context_key)}
            out.append((ctx_map, pd.DataFrame(rows_out), pd.DataFrame(num_rows)))
        return out

    selected_space = st.radio(
        "Metric space",
        options=space_options,
        horizontal=True,
        key="large_geometry_space_global",
    )
    available_metrics = [m for m in space_to_metrics[selected_space] if m in gdf.columns]
    if not available_metrics:
        st.info("No geometric metrics available for the current filters.")
        return
    metric_key = st.radio(
        "Metric",
        options=available_metrics,
        horizontal=True,
        format_func=lambda k: space_label_maps[selected_space].get(k, k),
        key="large_geometry_metric_global",
    )

    if selected_space == "DINO":
        st.caption("DINO uses dataset-level embeddings only, so it is shown as a direct per-run table without factor tabs.")
        cols = [
            "method_display",
            "dataset",
            "pool_base",
            "pool_variant",
            "model_display",
            "optimizer",
            "epochs",
            "seed",
            metric_key,
        ]
        show_df = gdf.copy()
        show_df[metric_key] = show_df[metric_key].map(ga.format_geometry_scalar)
        st.dataframe(
            show_df[cols].rename(
                columns={
                    "method_display": "Method",
                    "dataset": "Dataset",
                    "pool_base": "Pool",
                    "pool_variant": "Pool variant",
                    "model_display": "Model",
                    "optimizer": "Optimizer",
                    "epochs": "Epochs",
                    "seed": "Seed",
                    metric_key: space_label_maps[selected_space].get(metric_key, metric_key),
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        return

    row_dim, col_dims = _geometry_factor_tabs("geometry")
    col_tabs = st.tabs([lbl for _, lbl in col_dims])

    for idx, (col_dim, _col_lbl) in enumerate(col_dims):
        with col_tabs[idx]:
            st.caption(
                f"Rows = {TABLE_DIM_LABELS[row_dim].lower()}, columns = {TABLE_DIM_LABELS[col_dim].lower()}."
            )
            st.markdown("### Detailed Configuration Tables")
            st.caption("Configuration-specific tables for the current filters (one block per configuration context).")
            tables = _build_complete_metric_tables(gdf, metric_key, row_dim, col_dim)
            if not tables:
                st.info("No rows matched the current filters for this layout.")
                continue
            for ctx_map, table_df, numeric_df in tables:
                st.markdown(_context_header(ctx_map))
                st.dataframe(
                    _style_bold_max(table_df, id_col=TABLE_DIM_LABELS[row_dim], numeric_df=numeric_df),
                    use_container_width=True,
                    hide_index=True,
                )


selected_workspace = _select_large_workspace()
data_df, roots = _load_large_runs(selected_workspace)
if rr is None:
    st.error("Could not import `result_reader`.")
    st.stop()
if not roots:
    cfg = LARGE_WORKSPACE_CONFIGS.get(selected_workspace, {})
    expected = [str((PROJECT_ROOT / rel).resolve()) for rel in cfg.get("result_dirs", [])]
    st.warning("Directory not found for selected workspace.")
    if expected:
        st.caption("Expected one of: " + " | ".join(expected))
    st.stop()
if data_df.empty:
    st.info("No large results found yet.")
    st.stop()
data_df = data_df[data_df["dataset"].astype(str).isin(LARGE_DATASETS_FIXED)].copy()
if data_df.empty:
    st.info("No supported large results found yet.")
    st.stop()

filtered = _render_sidebar_filters(data_df)
if filtered.empty:
    st.info("No rows matched the selected filters.")
    st.stop()

result_subpages = ["Tables", "Graphs", "Insights"]
selected_results_subpage = st.radio("Results subpage", options=result_subpages, horizontal=True)
if selected_results_subpage == "Tables":
    _render_tables(filtered)
elif selected_results_subpage == "Graphs":
    _render_graphs(filtered)
else:
    _render_insights(filtered, workspace_key=selected_workspace)
