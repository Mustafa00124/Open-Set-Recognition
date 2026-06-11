"""Time Results cache computation vs cache loading.

Run with:
    python dashboard/cache_time_results.py --workspace main_experiments --dataset-scope all --metric auroc

Use --force to recompute from source JSONs even if a cache file exists.
"""

from __future__ import annotations

import argparse
import sys
import time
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


def _major_views():
    dims = list(cache_compute.MAJOR_TABLE_DIMS)
    for row_dim in dims:
        for col_dim in dims:
            if row_dim != col_dim:
                yield row_dim, col_dim, None
        if row_dim != "dataset":
            yield row_dim, "dataset", "dataset"


def _format_cell(metric_key, mean, std, n):
    return format_run_cell_mean_std(metric_key, mean, std, n)


def run(args):
    df = _filtered_workspace_df(args.workspace, args.dataset_scope)
    if df.empty:
        raise SystemExit("No rows matched workspace/dataset scope.")
    views = list(_major_views())
    if args.limit:
        views = views[: int(args.limit)]
    start = time.perf_counter()
    results = []
    source_paths = cache_compute.source_paths_for_df(df)
    source_fingerprint_hash = cache_fingerprint.source_fingerprint(source_paths)["hash"]
    for row_dim, col_dim, collapse_dim in views:
        result = cache_compute.get_or_compute_average_table_cache(
            df,
            workspace_key=args.workspace,
            metric_key=args.metric,
            row_dim=row_dim,
            col_dim=col_dim,
            table_dims=[d for d in config.TABLE_DIMS if d[0] in cache_compute.MAJOR_TABLE_DIMS],
            table_labels=config.TABLE_DIM_LABELS,
            format_dim_value=formatting._format_dim_value,
            formatted_dim_sort_key=formatting._formatted_dim_sort_key,
            format_cell=_format_cell,
            collapse_dim=collapse_dim,
            force=args.force,
            timer=True,
            source_fingerprint_hash=source_fingerprint_hash,
        )
        results.append(result)
    total = time.perf_counter() - start
    computed = sum(1 for r in results if not r["from_cache"])
    loaded = sum(1 for r in results if r["from_cache"])
    compute_seconds = sum((r.get("compute_seconds") or 0.0) for r in results)
    load_seconds = sum((r.get("load_seconds") or 0.0) for r in results)
    print(f"workspace={args.workspace} dataset_scope={args.dataset_scope} metric={args.metric}")
    print(f"views={len(results)} computed={computed} loaded={loaded}")
    print(f"total_seconds={total:.4f}")
    print(f"compute_seconds_sum={compute_seconds:.4f}")
    print(f"load_seconds_sum={load_seconds:.4f}")
    if results:
        print(f"first_cache_path={results[0]['path']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="main_experiments")
    parser.add_argument("--dataset-scope", choices=["all", "cifar10-100", "mnist-emnist"], default="all")
    parser.add_argument("--metric", choices=["auroc", "cs_accuracy"], default="auroc")
    parser.add_argument("--force", action="store_true", help="Recompute from source and overwrite cache.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of major-factor views for quick tests.")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
