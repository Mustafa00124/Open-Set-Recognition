"""Results page main router."""

import streamlit as st

from dashboard.pages.results import (
    cache,
    cache_admin,
    config,
    diversity_metrics,
    filters,
    formatting,
    geometry,
    graphs,
    insights,
    loading,
    relationship_models,
    tables,
)

MODULES = [formatting, loading, filters, graphs, tables, diversity_metrics, cache, cache_admin, insights, geometry, relationship_models]


def _collect_context():
    ctx = {}
    ctx.update(vars(config))
    for module in MODULES:
        ctx.update({k: v for k, v in vars(module).items() if not k.startswith('__')})
    return ctx


def _bind_modules(ctx):
    for module in MODULES:
        module.bind_context(ctx)


def render():
    st.set_page_config(page_title="Results - OSR Dashboard", layout="wide", initial_sidebar_state="expanded")
    st.title("Results")
    st.caption(
        "Analytics for CIFAR10+100 and MNIST+EMNIST letters. "
    )
    ctx = _collect_context()
    _bind_modules(ctx)

    selected_workspace = loading._select_large_workspace()
    snapshot_metadata = loading._render_results_snapshot_controls(selected_workspace)
    data_df, roots = loading._load_large_runs(selected_workspace)
    if not roots:
        cfg = config.LARGE_WORKSPACE_CONFIGS.get(selected_workspace, {})
        expected = [str((config.PROJECT_ROOT / rel).resolve()) for rel in cfg.get("result_dirs", [])]
        st.warning("Directory not found for selected workspace.")
        if expected:
            st.caption("Expected one of: " + " | ".join(expected))
        st.stop()
    if data_df.empty:
        if snapshot_metadata is None:
            st.info("No cached Results snapshot found. Use `Refresh Results Snapshot` in the sidebar to scan result JSONs once.")
        else:
            st.info("The cached Results snapshot is empty. Refresh it after result files are available.")
        st.stop()
    data_df = data_df[data_df["dataset"].astype(str).isin(config.LARGE_DATASETS_FIXED)].copy()
    if data_df.empty:
        st.info("No supported large results found yet.")
        st.stop()

    filtered = filters._render_sidebar_filters(data_df)
    if filtered.empty:
        st.info("No rows matched the selected filters.")
        st.stop()

    result_subpages = ["Tables", "Graphs", "Insights", "Cache"]
    selected_results_subpage = st.radio("Results subpage", options=result_subpages, horizontal=True)
    if selected_results_subpage == "Tables":
        try:
            tables._render_tables(filtered, workspace_key=selected_workspace)
        except TypeError as exc:
            if "workspace_key" not in str(exc):
                raise
            tables._render_tables(filtered)
    elif selected_results_subpage == "Graphs":
        graphs._render_graphs(filtered, workspace_key=selected_workspace)
    elif selected_results_subpage == "Insights":
        insights._render_insights(filtered, workspace_key=selected_workspace)
    else:
        cache_admin._render_cache_admin(data_df, filtered, workspace_key=selected_workspace)
