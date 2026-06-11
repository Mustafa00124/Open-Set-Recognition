"""Metric extraction and aggregation helpers for result JSON payloads.

This module owns scalar metric reading from ``results_seed_*.json`` files:
default OSR metrics, BLS/EVT variants, post-hoc knownness scores, and pairwise
AUROC matrices. It also provides seed aggregation helpers used by tables and
analysis code. It intentionally does not know about Streamlit or artifact
image files.
"""

from __future__ import annotations

import re

import numpy as np


PAIRWISE_AUROC_PREFIX = "pairwise_auroc_train_"
PAIRWISE_AUROC_POSTHOC_PREFIX = "pairwise_auroc_"
POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")
POSTHOC_METRIC_BASES = ("auroc", "fpr95", "aupr_in", "aupr_out")


def pairwise_token(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return str(int(value))
    except Exception:
        return str(value)


def pairwise_auroc_metric_key(train_class, test_class):
    return f"{PAIRWISE_AUROC_PREFIX}{pairwise_token(train_class)}_test_{pairwise_token(test_class)}"


def pairwise_auroc_posthoc_metric_key(score_name, train_class, test_class):
    return (
        f"{PAIRWISE_AUROC_POSTHOC_PREFIX}{score_name}_train_"
        f"{pairwise_token(train_class)}_test_{pairwise_token(test_class)}"
    )


def parse_pairwise_auroc_metric_key(metric_key):
    if not isinstance(metric_key, str):
        return None
    m2 = re.match(r"^pairwise_auroc_([a-zA-Z0-9_]+)_train_(all|-?\d+)_test_(all|-?\d+)$", metric_key)
    if m2:
        score_name = m2.group(1)
        if score_name in POSTHOC_SCORE_NAMES:
            train_class = m2.group(2)
            test_class = m2.group(3)
            train_class = "all" if train_class == "all" else int(train_class)
            test_class = "all" if test_class == "all" else int(test_class)
            return score_name, train_class, test_class
    m = re.match(r"^pairwise_auroc_train_(all|-?\d+)_test_(all|-?\d+)$", metric_key)
    if not m:
        return None
    train_class = m.group(1)
    test_class = m.group(2)
    train_class = "all" if train_class == "all" else int(train_class)
    test_class = "all" if test_class == "all" else int(test_class)
    return train_class, test_class


def is_pairwise_auroc_metric(metric_key):
    return parse_pairwise_auroc_metric_key(metric_key) is not None


def iter_pairwise_auroc_metric_values(js):
    yield from iter_pairwise_payload_values(js.get("pairwise_auroc"), None)
    yield from iter_pairwise_payload_values(js.get("pairwise_auroc_train_all"), None)
    posthoc_payload = js.get("pairwise_auroc_posthoc")
    if isinstance(posthoc_payload, dict):
        for score_name in POSTHOC_SCORE_NAMES:
            yield from iter_pairwise_payload_values(posthoc_payload.get(score_name), score_name)
    posthoc_train_all = js.get("pairwise_auroc_posthoc_train_all")
    if isinstance(posthoc_train_all, dict):
        for score_name in POSTHOC_SCORE_NAMES:
            yield from iter_pairwise_payload_values(posthoc_train_all.get(score_name), score_name)


def iter_pairwise_payload_values(payload, score_name=None):
    if not isinstance(payload, dict):
        return
    train_classes = payload.get("train_classes") or []
    test_classes = payload.get("test_classes") or []
    matrix = payload.get("matrix") or []
    for row_idx, test_class in enumerate(test_classes):
        if row_idx >= len(matrix) or not isinstance(matrix[row_idx], list):
            continue
        row = matrix[row_idx]
        for col_idx, train_class in enumerate(train_classes):
            if col_idx >= len(row):
                continue
            val = row[col_idx]
            if isinstance(val, (int, float)):
                if score_name is None:
                    yield pairwise_auroc_metric_key(train_class, test_class), float(val)
                else:
                    yield pairwise_auroc_posthoc_metric_key(score_name, train_class, test_class), float(val)


def metric_value_from_result_json(js: dict, metric_key: str):
    """Extract one metric from a results_seed JSON using canonical keys."""

    def _f(v):
        return float(v) if isinstance(v, (int, float)) else None

    if metric_key == "cs_accuracy":
        return _f(js.get("cs_accuracy"))
    if metric_key == "os_accuracy":
        return _f(js.get("os_accuracy"))
    if metric_key == "unknown_accuracy":
        if "os_accuracy" in js or "cs_accuracy" in js:
            return _f(js.get("unknown_accuracy"))
        return None
    if metric_key == "os_accuracy_bls":
        return _f(js.get("os_accuracy_bls"))
    if metric_key == "os_accuracy_evt":
        return _f(js.get("os_accuracy_evt"))
    if metric_key == "unknown_accuracy_bls":
        if "os_accuracy_bls" in js:
            return _f(js.get("unknown_accuracy_bls"))
        return None
    if metric_key == "unknown_accuracy_evt":
        if "os_accuracy_evt" in js:
            return _f(js.get("unknown_accuracy_evt"))
        return None
    posthoc = posthoc_metric_from_key(js, metric_key)
    if posthoc is not None:
        return posthoc
    pair = parse_pairwise_auroc_metric_key(metric_key)
    if pair is not None:
        if len(pair) == 3:
            score_name, train_class, test_class = pair
            target_key = pairwise_auroc_posthoc_metric_key(score_name, train_class, test_class)
        else:
            train_class, test_class = pair
            target_key = pairwise_auroc_metric_key(train_class, test_class)
        for key, val in iter_pairwise_auroc_metric_values(js):
            if key == target_key:
                return val
        return None
    return _f(js.get(metric_key))


def posthoc_metric_from_key(js: dict, metric_key: str):
    if not isinstance(metric_key, str):
        return None
    posthoc = js.get("posthoc_metrics")
    if not isinstance(posthoc, dict):
        return None
    for base in POSTHOC_METRIC_BASES:
        prefix = f"{base}_"
        if not metric_key.startswith(prefix):
            continue
        score_name = metric_key[len(prefix) :]
        if score_name not in POSTHOC_SCORE_NAMES:
            continue
        payload = posthoc.get(score_name)
        if isinstance(payload, dict):
            val = payload.get(base)
            return float(val) if isinstance(val, (int, float)) else None
    return None


def aggregate_seeds(values):
    """Return (mean, std, n) for a list of seed values."""
    if not values:
        return None, None, 0
    arr = np.array(values, dtype=float)
    n = int(len(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr)) if n > 1 else 0.0
    return mean, std, n


def unpack_aggregate_seeds(values):
    """Return (mean, std, n), accepting older 2-tuple aggregate formats."""
    out = aggregate_seeds(values)
    if isinstance(out, (tuple, list)) and len(out) == 3:
        return out[0], out[1], out[2]
    if isinstance(out, (tuple, list)) and len(out) == 2:
        mean, std = out
        n = len(values) if values else 0
        return mean, std, n
    return None, None, 0


def format_mean_std_cell(mean, std, n, decimals=2):
    """Format a results table cell."""
    if mean is None:
        return "-"
    fmt = f"{{:.{decimals}f}}"
    mstr = fmt.format(mean)
    if n is not None and n > 1:
        sstr = fmt.format(std if std is not None else 0.0)
        return f"{mstr} +/- {sstr} (n={n})"
    return mstr


# Backward-compatible private names.
_pairwise_token = pairwise_token
_iter_pairwise_payload_values = iter_pairwise_payload_values
_posthoc_metric_from_key = posthoc_metric_from_key
