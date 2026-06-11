"""Streamlit-free result discovery and DataFrame loading.

This module scans result roots, reads result JSONs, applies the shared path and
metric services, and returns plain Python dictionaries or pandas DataFrames.
Dashboard pages use it to render UI, while agents and scripts can call it
directly to inspect results without starting a Streamlit app.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from dashboard.services.results.artifacts import (
    confusion_json_path,
    confusion_png_path,
    graph_png_path,
    known_unknown_auroc_matrix_png_path,
    result_base_dir_from_json,
)
from dashboard.services.results.metrics import iter_pairwise_auroc_metric_values, metric_value_from_result_json
from dashboard.services.results.paths import (
    extract_hparams_from_rel_parts,
    normalize_method_folder_for_layout,
    parse_result_rel_parts,
)


DEFAULT_LOAD_ALL_METRIC_KEYS = (
    "cs_accuracy",
    "os_accuracy",
    "unknown_accuracy",
    "auroc",
    "auroc_mls",
    "auroc_msp",
    "auroc_energy",
    "auroc_mds",
    "aupr_in",
    "aupr_out",
    "aupr_in_mls",
    "aupr_in_msp",
    "aupr_in_energy",
    "aupr_in_mds",
    "aupr_out_mls",
    "aupr_out_msp",
    "aupr_out_energy",
    "aupr_out_mds",
    "oscr",
    "fpr95",
    "fpr95_mls",
    "fpr95_msp",
    "fpr95_energy",
    "fpr95_mds",
    "os_accuracy_bls",
    "os_accuracy_evt",
    "unknown_accuracy_bls",
    "unknown_accuracy_evt",
)


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def resolve_large_roots(workspace_key: str, workspace_configs: dict, project_root: Path):
    """Resolve all filesystem roots for a selected large-results workspace."""
    ws_cfg = workspace_configs.get(workspace_key) or workspace_configs["main_experiments"]
    candidates = [Path(project_root) / rel for rel in ws_cfg.get("result_dirs", [])]
    roots: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        path = candidate.resolve()
        if path.is_dir() and path not in seen:
            seen.add(path)
            roots.append(path)
    return roots


def parse_pool_folder_token(known_folder):
    token = str(known_folder or "").replace("\\", "/").split("/", 1)[0]
    m = re.match(r"^pool_(Full|[A-Ma-m])([1-9]\d*)$", token)
    if not m:
        return None, None
    pool_base = m.group(1)
    pool_base = "A" if pool_base.lower() == "full" else pool_base.upper()
    return pool_base, m.group(2)


def default_pool_variant_label(version, max_per_class):
    variant = str(version or "").strip()
    if variant:
        return variant
    raise ValueError("Missing pool_version for large result row")


def resolve_pool_metadata(dataset, known_folder, payload, *, pool_variant_label=default_pool_variant_label):
    pool_base = str(payload.get("pool") or "").strip()
    if pool_base.lower() == "full":
        pool_base = "A"
    elif len(pool_base) == 1:
        pool_base = pool_base.upper()
    pool_version = str(payload.get("pool_version") or "").strip()
    max_per_class = safe_int(payload.get("max_train_samples_per_known_class")) or 0
    if not pool_base or not pool_version:
        path_pool, path_version = parse_pool_folder_token(known_folder)
        if not pool_base:
            pool_base = path_pool
        if not pool_version:
            pool_version = path_version
    if not pool_base or not pool_version:
        raise ValueError(
            f"Large result is missing pool metadata: dataset={dataset}, known_folder={known_folder}, "
            f"pool={payload.get('pool')!r}, pool_version={payload.get('pool_version')!r}"
        )
    pool_variant = pool_variant_label(pool_version, max_per_class)
    return {
        "pool_base": pool_base,
        "pool_version": pool_version or pool_variant,
        "pool_variant": pool_variant,
        "pool_label": f"{pool_base} ({pool_variant})",
        "max_train_samples_per_known_class": max_per_class,
    }


def known_classes_csv(payload):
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


def load_all_results(result_dir: str = "results/main_experiments"):
    """
    Scan result_dir recursively for result_json/results_seed_*.json.

    Returns:
      data[(model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum)]
          [(method, dataset, known_folder)][metric] = list of values
    """
    result_path = Path(result_dir)
    if not result_path.is_dir():
        return {}

    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for json_path in result_path.rglob("result_json/results_seed_*.json"):
        try:
            rel = json_path.relative_to(result_path).parts
            parsed = parse_result_rel_parts(rel)
            if parsed is None:
                continue
            method, dataset, known_folder, model, optimizer, epochs_folder = parsed
            method = normalize_method_folder_for_layout(method, result_dir)
            try:
                epochs = int(str(epochs_folder).replace("epochs_", ""))
            except ValueError:
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            hp_from_path = extract_hparams_from_rel_parts(rel)
            config_key = (
                model,
                optimizer,
                epochs,
                payload.get("batch_size", hp_from_path["batch_size"]),
                payload.get("cd_lr", hp_from_path["cd_lr"]),
                payload.get("weight_decay", hp_from_path["weight_decay"]),
                payload.get("momentum", hp_from_path["momentum"]),
            )
            row_col_key = (method, dataset, known_folder)
            for key in DEFAULT_LOAD_ALL_METRIC_KEYS:
                val = metric_value_from_result_json(payload, key)
                if val is not None:
                    data[config_key][row_col_key][key].append(val)
            for key, val in iter_pairwise_auroc_metric_values(payload):
                data[config_key][row_col_key][key].append(val)
        except Exception as exc:
            print(f"Skip {json_path}: {exc}")
            continue
    return dict(data)


def load_large_runs(
    workspace_key: str,
    *,
    project_root: Path,
    workspace_configs: dict,
    metric_specs,
    posthoc_metric_keys,
    canonical_model_name=None,
    display_model=None,
    display_method=None,
    pool_variant_label=default_pool_variant_label,
):
    """Load large-result JSON files into one run-level DataFrame."""
    canonical_model_name = canonical_model_name or (lambda value: str(value or ""))
    display_model = display_model or (lambda value: str(value or ""))
    display_method = display_method or (lambda value: str(value or ""))

    def optimizer_display_name(optimizer_value, momentum_value):
        optimizer_text = str(optimizer_value or "").strip()
        momentum_num = safe_float(momentum_value)
        if optimizer_text.lower() == "sgd" and momentum_num is not None:
            return f"{optimizer_text} (momentum {momentum_num:.3g})"
        return optimizer_text

    roots = resolve_large_roots(workspace_key, workspace_configs, project_root)
    rows = []
    for root in roots:
        if not root.is_dir():
            continue
        for json_path in sorted(root.rglob("result_json/results_seed_*.json")):
            try:
                rel = json_path.relative_to(root).parts
                parsed = parse_result_rel_parts(rel)
                if parsed is None:
                    continue
                method, dataset, known_folder, model, optimizer, epochs_folder = parsed
                try:
                    epochs = int(str(epochs_folder).replace("epochs_", ""))
                except ValueError:
                    continue
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                hp = extract_hparams_from_rel_parts(rel)
                seed = safe_int(payload.get("seed"))
                if seed is None:
                    m_seed = re.search(r"results_seed_(\d+)\.json$", json_path.name)
                    seed = int(m_seed.group(1)) if m_seed else 0
                model_canon = canonical_model_name(payload.get("model", model))
                pool_meta = resolve_pool_metadata(dataset, known_folder, payload, pool_variant_label=pool_variant_label)
                base_dir = result_base_dir_from_json(json_path)
                optimizer_value = str(payload.get("optimizer", optimizer))
                momentum_value = safe_float(payload.get("momentum", hp.get("momentum")))
                row = {
                    "result_root": str(root),
                    "json_path": str(json_path),
                    "method": str(method),
                    "method_display": display_method(method),
                    "dataset": str(payload.get("dataset", dataset)),
                    "known_folder": str(known_folder),
                    "known_classes": known_classes_csv(payload),
                    "model": model_canon,
                    "model_display": display_model(model_canon),
                    "optimizer": optimizer_value,
                    "optimizer_display": optimizer_display_name(optimizer_value, momentum_value),
                    "epochs": epochs,
                    "batch_size": safe_int(payload.get("batch_size", hp.get("batch_size"))),
                    "cd_lr": safe_float(payload.get("cd_lr", hp.get("cd_lr"))),
                    "weight_decay": safe_float(payload.get("weight_decay", hp.get("weight_decay"))),
                    "momentum": momentum_value,
                    "seed": seed,
                    "wall_time_seconds": safe_float(payload.get("wall_time_seconds")),
                    "graph_path": graph_png_path(base_dir, seed),
                    "confusion_path": confusion_png_path(base_dir, seed),
                    "confusion_json_path": confusion_json_path(base_dir, seed),
                    "known_unknown_auroc_matrix_path": known_unknown_auroc_matrix_png_path(base_dir, seed),
                    "pairwise_auroc": payload.get("pairwise_auroc", {}) or {},
                    "pairwise_auroc_train_all": payload.get("pairwise_auroc_train_all", {}) or {},
                    "pairwise_auroc_posthoc": payload.get("pairwise_auroc_posthoc", {}) or {},
                    "pairwise_auroc_posthoc_train_all": payload.get("pairwise_auroc_posthoc_train_all", {}) or {},
                    **pool_meta,
                }
                for metric_key in [metric_key for metric_key, _metric_label in metric_specs] + list(posthoc_metric_keys):
                    if metric_key == "wall_time_seconds":
                        continue
                    row[metric_key] = metric_value_from_result_json(payload, metric_key)
                rows.append(row)
            except Exception as exc:
                raise RuntimeError(f"Could not load expected large result JSON: {json_path}") from exc
    if not rows:
        return pd.DataFrame(), roots
    return pd.DataFrame(rows), roots
