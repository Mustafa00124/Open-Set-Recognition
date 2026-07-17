"""Reusable Results cache computation services.

These helpers do not import Streamlit. Dashboard pages and command-line scripts
can both call them to build, load, time, and verify derived Results caches.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import time
from typing import Any, Callable

import pandas as pd

from dashboard.services.results import cache_fingerprint


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_CACHE_ROOT = PROJECT_ROOT / "dashboard" / "cache" / "results"
AVERAGE_TABLE_CACHE_VERSION = "results_average_tables_v2"
AVERAGE_GRAPH_CACHE_VERSION = "results_average_graphs_v1"
MAJOR_TABLE_DIMS = ("method_display", "dataset", "pool_base", "model_display", "optimizer_display")


def timed_call(fn: Callable[[], Any], *, timer: bool = False) -> tuple[Any, float | None]:
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    return result, elapsed if timer else None


def dataset_scope_from_values(values: list[str]) -> str:
    datasets = sorted({str(v) for v in values if v is not None and str(v) != ""})
    if datasets == ["cifar10-100"]:
        return "cifar10-100"
    if datasets == ["mnist-emnist"]:
        return "mnist-emnist"
    if datasets == ["cifar10-100", "mnist-emnist"]:
        return "all"
    return "custom"


def dataset_scope_for_df(df: pd.DataFrame) -> str:
    if "dataset" not in df.columns:
        return "custom"
    return dataset_scope_from_values(df["dataset"].dropna().astype(str).tolist())


def dataset_scope_for_rows(rows: list[dict[str, Any]]) -> str:
    return dataset_scope_from_values([row.get("dataset") for row in rows])


def cache_scope_root(workspace_key: str, dataset_scope: str) -> Path:
    return RESULTS_CACHE_ROOT / str(workspace_key) / str(dataset_scope)


def average_table_cache_path(workspace_key: str, dataset_scope: str, cache_key: str) -> Path:
    return cache_scope_root(workspace_key, dataset_scope) / "average_tables" / f"{cache_key}.json"


def average_graph_cache_path(workspace_key: str, dataset_scope: str, cache_key: str) -> Path:
    return cache_scope_root(workspace_key, dataset_scope) / "average_graphs" / f"{cache_key}.png"


def source_paths_for_df(df: pd.DataFrame) -> list[str]:
    if "json_path" not in df.columns:
        return []
    return sorted({str(p) for p in df["json_path"].dropna().tolist()})


def dataframe_cache_token(df: pd.DataFrame) -> str:
    """Return the manual Results snapshot token used for derived cache keys.

    This intentionally does not inspect source result files. Refreshing the
    Results snapshot creates a new token; until then, derived caches are treated
    as valid for the cached snapshot.
    """
    token = getattr(df, "attrs", {}).get("results_snapshot_cache_key")
    source_paths = source_paths_for_df(df)
    if token:
        return cache_fingerprint.stable_hash(
            {
                "manual_cache_version": AVERAGE_TABLE_CACHE_VERSION,
                "snapshot": str(token),
                "source_paths": source_paths,
            }
        )
    return cache_fingerprint.stable_hash(
        {
            "manual_cache_version": AVERAGE_TABLE_CACHE_VERSION,
            "row_count": int(len(df)),
            "columns": sorted(str(c) for c in df.columns),
            "source_paths": source_paths,
        }
    )


def average_table_cache_key(
    *,
    workspace_key: str,
    dataset_scope: str,
    metric_key: str,
    row_dim: str,
    col_dim: str,
    source_paths: list[str],
    source_fingerprint_hash: str | None = None,
    target: str | None = None,
    train_class: str | None = None,
    collapse_dim: str | None = None,
    collapse_label: str = "Overall",
) -> str:
    source_fingerprint_hash = source_fingerprint_hash or cache_fingerprint.source_fingerprint(source_paths)["hash"]
    return cache_fingerprint.stable_hash(
        {
            "version": AVERAGE_TABLE_CACHE_VERSION,
            "workspace_key": workspace_key,
            "dataset_scope": dataset_scope,
            "metric_key": metric_key,
            "row_dim": row_dim,
            "col_dim": col_dim,
            "target": target,
            "train_class": train_class,
            "collapse_dim": collapse_dim,
            "collapse_label": collapse_label,
            "source_fingerprint": source_fingerprint_hash,
        }
    )


def build_average_table_payload(
    df: pd.DataFrame,
    *,
    metric_key: str,
    row_dim: str,
    col_dim: str,
    table_dims: list[tuple[str, str]],
    table_labels: dict[str, str],
    format_dim_value: Callable[[str, Any], str],
    formatted_dim_sort_key: Callable[[str, Any], Any],
    format_cell: Callable[[str, float, float, int], str],
    format_extreme_cell: Callable[[str, float, float], str] | None = None,
    value_getter: Callable[[dict[str, Any]], Any] | None = None,
    collapse_dim: str | None = None,
    collapse_label: str = "Overall",
) -> dict[str, Any]:
    work = df.copy()
    context_dims = [d for d, _ in table_dims if d not in {row_dim, col_dim}]
    grouped = defaultdict(lambda: defaultdict(list))
    getter = value_getter or (lambda row: row.get(metric_key))
    for row in work.to_dict("records"):
        val = getter(row)
        if val is None or pd.isna(val):
            continue
        ctx = tuple(row.get(dim) for dim in context_dims)
        col_val = collapse_label if collapse_dim == col_dim else row.get(col_dim)
        grouped[ctx][(row.get(row_dim), col_val)].append(float(val))

    avg_cells = defaultdict(list)
    row_order = []
    col_order = []

    def append_once(target, value):
        if value not in target:
            target.append(value)

    for cell_map in grouped.values():
        for (row_val, col_val), vals in cell_map.items():
            vals = [v for v in vals if v is not None and not pd.isna(v)]
            if not vals:
                continue
            row_label = format_dim_value(row_dim, row_val)
            col_label = format_dim_value(col_dim, col_val)
            append_once(row_order, row_label)
            append_once(col_order, col_label)
            avg_cells[(row_label, col_label)].append(float(pd.Series(vals, dtype=float).mean()))

    row_order = sorted(row_order, key=lambda v: formatted_dim_sort_key(row_dim, v))
    col_order = sorted(col_order, key=lambda v: formatted_dim_sort_key(col_dim, v))
    row_title = table_labels[row_dim]
    rows = []
    numeric_rows = []
    extreme_rows = []
    extreme_numeric_rows_max = []
    extreme_numeric_rows_min = []
    for row_label in row_order:
        out = {row_title: row_label}
        numeric = {row_title: row_label}
        extreme = {row_title: row_label}
        extreme_max = {row_title: row_label}
        extreme_min = {row_title: row_label}
        for col_label in col_order:
            vals = avg_cells.get((row_label, col_label), [])
            if not vals:
                out[col_label] = "-"
                numeric[col_label] = None
                extreme[col_label] = "-"
                extreme_max[col_label] = None
                extreme_min[col_label] = None
                continue
            ser = pd.Series(vals, dtype=float)
            mean = float(ser.mean())
            std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
            n = int(len(ser))
            vmax = float(ser.max())
            vmin = float(ser.min())
            out[col_label] = format_cell(metric_key, mean, std, n)
            numeric[col_label] = mean
            if format_extreme_cell is not None:
                extreme[col_label] = format_extreme_cell(metric_key, vmax, vmin)
            else:
                extreme[col_label] = f"{vmax:.4g} | {vmin:.4g}"
            extreme_max[col_label] = vmax
            extreme_min[col_label] = vmin
        rows.append(out)
        numeric_rows.append(numeric)
        extreme_rows.append(extreme)
        extreme_numeric_rows_max.append(extreme_max)
        extreme_numeric_rows_min.append(extreme_min)

    return {
        "version": AVERAGE_TABLE_CACHE_VERSION,
        "metric_key": metric_key,
        "row_dim": row_dim,
        "col_dim": col_dim,
        "collapse_dim": collapse_dim,
        "collapse_label": collapse_label,
        "row_title": row_title,
        "col_title": table_labels[col_dim],
        "rows": rows,
        "numeric_rows": numeric_rows,
        "extreme_rows": extreme_rows,
        "extreme_numeric_rows_max": extreme_numeric_rows_max,
        "extreme_numeric_rows_min": extreme_numeric_rows_min,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def load_average_table_cache(path: Path, source_paths: list[str], source_fingerprint_hash: str | None = None) -> dict[str, Any] | None:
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
    if meta.get("version") != AVERAGE_TABLE_CACHE_VERSION:
        return None
    source_fingerprint_hash = source_fingerprint_hash or cache_fingerprint.source_fingerprint(source_paths)["hash"]
    if meta.get("source_fingerprint") != source_fingerprint_hash:
        return None
    return payload.get("payload")


def get_or_compute_average_table_cache(
    df: pd.DataFrame,
    *,
    workspace_key: str,
    metric_key: str,
    row_dim: str,
    col_dim: str,
    table_dims: list[tuple[str, str]],
    table_labels: dict[str, str],
    format_dim_value: Callable[[str, Any], str],
    formatted_dim_sort_key: Callable[[str, Any], Any],
    format_cell: Callable[[str, float, float, int], str],
    format_extreme_cell: Callable[[str, float, float], str] | None = None,
    value_getter: Callable[[dict[str, Any]], Any] | None = None,
    target: str | None = None,
    train_class: str | None = None,
    collapse_dim: str | None = None,
    collapse_label: str = "Overall",
    force: bool = False,
    timer: bool = False,
    source_fingerprint_hash: str | None = None,
    source_fingerprint_payload: dict[str, Any] | None = None,
    register: bool = True,
) -> dict[str, Any]:
    dataset_scope = dataset_scope_for_df(df)
    source_paths = source_paths_for_df(df) if register else []
    if source_fingerprint_payload is not None:
        source_fingerprint_hash = source_fingerprint_payload.get("hash")
    if source_fingerprint_hash is None:
        source_fingerprint_hash = dataframe_cache_token(df)
        source_fingerprint_payload = {"hash": source_fingerprint_hash, "records": []}
    cache_key = average_table_cache_key(
        workspace_key=workspace_key,
        dataset_scope=dataset_scope,
        metric_key=metric_key,
        row_dim=row_dim,
        col_dim=col_dim,
        source_paths=source_paths,
        source_fingerprint_hash=source_fingerprint_hash,
        target=target,
        train_class=train_class,
        collapse_dim=collapse_dim,
        collapse_label=collapse_label,
    )
    path = average_table_cache_path(workspace_key, dataset_scope, cache_key)

    load_elapsed = None
    if not force:
        cached, load_elapsed = timed_call(lambda: load_average_table_cache(path, source_paths, source_fingerprint_hash), timer=timer)
        if cached is not None:
            return {
                "payload": cached,
                "path": str(path),
                "cache_key": cache_key,
                "from_cache": True,
                "compute_seconds": None,
                "load_seconds": load_elapsed,
            }

    payload, compute_elapsed = timed_call(
        lambda: build_average_table_payload(
            df,
            metric_key=metric_key,
            row_dim=row_dim,
            col_dim=col_dim,
            table_dims=table_dims,
            table_labels=table_labels,
            format_dim_value=format_dim_value,
            formatted_dim_sort_key=formatted_dim_sort_key,
            format_cell=format_cell,
            format_extreme_cell=format_extreme_cell,
            value_getter=value_getter,
            collapse_dim=collapse_dim,
            collapse_label=collapse_label,
        ),
        timer=timer,
    )
    out = {
        "metadata": {
            "version": AVERAGE_TABLE_CACHE_VERSION,
            "workspace_key": workspace_key,
            "dataset_scope": dataset_scope,
            "metric_key": metric_key,
            "row_dim": row_dim,
            "col_dim": col_dim,
            "target": target,
            "train_class": train_class,
            "collapse_dim": collapse_dim,
            "collapse_label": collapse_label,
            "source_fingerprint": source_fingerprint_hash,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "payload": payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    if register:
        cache_fingerprint.register_cache_entry(
            kind="average_table_json",
            cache_path=path,
            source_paths=source_paths,
            parameters=out["metadata"],
            workspace_key=workspace_key,
            dataset_scope=dataset_scope,
            source_fingerprint_payload=source_fingerprint_payload,
            store_source_records=False,
            store_source_paths=False,
        )
    return {
        "payload": payload,
        "path": str(path),
        "cache_key": cache_key,
        "from_cache": False,
        "compute_seconds": compute_elapsed,
        "load_seconds": load_elapsed,
    }


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_volatile(v) for k, v in value.items() if k not in {"generated_at"}}
    if isinstance(value, list):
        return [_strip_volatile(v) for v in value]
    return value


def canonical_payload(payload: dict[str, Any]) -> str:
    return json.dumps(_strip_volatile(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def payloads_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return canonical_payload(left) == canonical_payload(right)
