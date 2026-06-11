"""Verify Results cache fingerprints and average-table payload correctness.

This script recomputes selected cached average tables directly from source
result JSON data and compares canonical payloads with the cached JSON payload.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.analytics_common import format_run_cell_mean_std
from dashboard.pages.results import config, formatting, loading
from dashboard.services.results import cache_compute, cache_fingerprint


def _bind_page_helpers():
    ctx = {}
    ctx.update(vars(config))
    for module in (formatting, loading):
        ctx.update({k: v for k, v in vars(module).items() if not k.startswith("__")})
    for module in (formatting, loading):
        module.bind_context(ctx)


def _filtered_workspace_df(workspace: str, dataset_scope: str):
    _bind_page_helpers()
    df, _roots = loading._load_large_runs(workspace)
    df = df[df["dataset"].astype(str).isin(config.LARGE_DATASETS_FIXED)].copy()
    if dataset_scope != "all":
        df = df[df["dataset"].astype(str) == dataset_scope].copy()
    return df


def _format_cell(metric_key, mean, std, n):
    return format_run_cell_mean_std(metric_key, mean, std, n)


def _verify_one(df, entry, source_fingerprint_hash):
    params = entry.get("parameters") or {}
    if entry.get("kind") != "average_table_json":
        return "skip", "not an average_table_json entry"
    metric_key = params.get("metric_key")
    row_dim = params.get("row_dim")
    col_dim = params.get("col_dim")
    if not metric_key or not row_dim or not col_dim:
        return "fail", "missing metric/row/col parameters"
    cached = cache_compute.load_average_table_cache(Path(entry["cache_path"]), entry.get("source_paths") or [], source_fingerprint_hash)
    if cached is None:
        return "fail", "cache payload missing or stale by fingerprint"
    fresh = cache_compute.build_average_table_payload(
        df,
        metric_key=metric_key,
        row_dim=row_dim,
        col_dim=col_dim,
        table_dims=[d for d in config.TABLE_DIMS if d[0] in cache_compute.MAJOR_TABLE_DIMS],
        table_labels=config.TABLE_DIM_LABELS,
        format_dim_value=formatting._format_dim_value,
        formatted_dim_sort_key=formatting._formatted_dim_sort_key,
        format_cell=_format_cell,
        collapse_dim=params.get("collapse_dim"),
        collapse_label=params.get("collapse_label") or "Overall",
    )
    if cache_compute.payloads_equal(cached, fresh):
        return "pass", "payload matches fresh recomputation"
    return "fail", "payload differs from fresh recomputation"


def run(args):
    df = _filtered_workspace_df(args.workspace, args.dataset_scope)
    scan = cache_fingerprint.scan_cache_index()
    entries = [
        item.get("entry") or {}
        for item in scan
        if (item.get("entry") or {}).get("workspace_key") == args.workspace
        and (item.get("entry") or {}).get("dataset_scope") == args.dataset_scope
        and (item.get("entry") or {}).get("kind") == "average_table_json"
    ]
    if args.limit:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit("No matching average_table_json cache entries found. Run cache_time_results.py first.")

    source_paths = cache_compute.source_paths_for_df(df)
    source_fingerprint_hash = cache_fingerprint.source_fingerprint(source_paths)["hash"]
    counts = {"pass": 0, "fail": 0, "skip": 0}
    for entry in entries:
        status, message = _verify_one(df, entry, source_fingerprint_hash)
        counts[status] += 1
        print(f"{status.upper()} {entry.get('id')} {message}")
        if status == "fail" and args.stop_on_fail:
            break
    stale = [item for item in scan if item.get("stale")]
    print(f"summary pass={counts['pass']} fail={counts['fail']} skip={counts['skip']} registered_stale={len(stale)}")
    if counts["fail"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="main_experiments")
    parser.add_argument("--dataset-scope", choices=["all", "cifar10-100", "mnist-emnist"], default="all")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
