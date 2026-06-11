"""Results cache maintenance UI."""

from pathlib import Path

from dashboard.pages.results import config as _config
globals().update(vars(_config))
from dashboard.services.results import cache_fingerprint as results_cache_fingerprint


def bind_context(ctx):
    globals().update(ctx)


def _format_bytes(num_bytes):
    value = float(num_bytes or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0


def _entry_table_rows(scan_rows):
    rows = []
    for item in scan_rows:
        entry = item.get("entry") or {}
        rows.append(
            {
                "Kind": entry.get("kind"),
                "Scope": entry.get("dataset_scope"),
                "Status": "stale" if item.get("stale") else "fresh",
                "Reason": item.get("reason"),
                "Sources": len(entry.get("source_paths") or []),
                "Cache path": entry.get("cache_path"),
                "Generated": entry.get("generated_at"),
            }
        )
    return rows


def _recompute_stale_average_graphs(stale_rows):
    regenerated = 0
    purged = 0
    errors = []
    for item in stale_rows:
        entry = item.get("entry") or {}
        entry_id = entry.get("id")
        kind = entry.get("kind")
        if kind != "average_graph":
            if entry_id:
                purged += results_cache_fingerprint.delete_cache_entries([entry_id])
            continue
        if item.get("missing_sources"):
            if entry_id:
                purged += results_cache_fingerprint.delete_cache_entries([entry_id])
            continue
        params = entry.get("parameters") or {}
        source_paths = entry.get("source_paths") or []
        cache_path = Path(str(entry.get("cache_path") or ""))
        try:
            rendered, used_count = _write_average_graph_png(
                cache_path,
                params.get("label") or str(params.get("factor_value") or "Average"),
                params.get("factor_label") or str(params.get("factor_dim") or "Factor"),
                [{"json_path": p} for p in source_paths],
            )
            if rendered is None or used_count <= 0:
                if entry_id:
                    purged += results_cache_fingerprint.delete_cache_entries([entry_id])
                continue
            results_cache_fingerprint.register_cache_entry(
                kind="average_graph",
                cache_path=rendered,
                source_paths=source_paths,
                parameters=params,
                workspace_key=entry.get("workspace_key") or "main_experiments",
                dataset_scope=entry.get("dataset_scope") or "custom",
            )
            regenerated += 1
        except Exception as exc:
            errors.append(f"{cache_path}: {type(exc).__name__}: {exc}")
    return regenerated, purged, errors


def _render_cache_admin(data_df, filtered_df, workspace_key="main_experiments"):
    st.markdown("### Results Cache")
    st.caption(
        "Persistent, disposable derived cache for Results. Source-of-truth remains the experiment result JSON files."
    )

    summary = results_cache_fingerprint.cache_file_summary()
    c1, c2, c3 = st.columns(3)
    c1.metric("Cache files", f"{summary['files']}")
    c2.metric("Cache size", _format_bytes(summary["bytes"]))
    c3.metric("Cache root", summary["root"])

    if workspace_key != "main_experiments":
        st.info("The planned persistent cache policy is for Main Experiments only. Other workspaces can still compute views at runtime.")

    main_df = data_df.copy()
    if workspace_key == "main_experiments" and "json_path" in main_df.columns:
        source_paths = [str(p) for p in main_df["json_path"].dropna().tolist()]
    else:
        source_paths = []

    if st.button("Update source fingerprint snapshot", key="results_cache_refresh_fingerprint"):
        snapshot = results_cache_fingerprint.refresh_source_snapshot(source_paths)
        st.success(
            f"Snapshot updated: {len(snapshot.get('records') or [])} source JSONs, "
            f"{len(snapshot.get('changed_paths') or [])} changed since previous snapshot."
        )

    scan_rows = results_cache_fingerprint.scan_cache_index()
    stale_rows = [row for row in scan_rows if row.get("stale")]
    fresh_rows = [row for row in scan_rows if not row.get("stale")]
    c4, c5, c6 = st.columns(3)
    c4.metric("Registered entries", f"{len(scan_rows)}")
    c5.metric("Fresh", f"{len(fresh_rows)}")
    c6.metric("Stale", f"{len(stale_rows)}")

    st.caption(
        "Recompute regenerates stale averaged graph PNGs. Stale JSON insight/table cache entries are removed "
        "so the owning Results view recomputes them with current source data on next use."
    )
    if st.button("Recompute stale cache", key="results_cache_recompute_stale", type="primary"):
        regenerated, purged, errors = _recompute_stale_average_graphs(stale_rows)
        if errors:
            st.warning(f"Regenerated {regenerated}, purged {purged}, errors {len(errors)}.")
            with st.expander("Recompute errors", expanded=False):
                st.code("\n".join(errors), language="text")
        else:
            st.success(f"Regenerated {regenerated} graph cache(s), purged {purged} stale JSON/missing cache entrie(s).")

    with st.expander("Registered cache entries", expanded=False):
        rows = _entry_table_rows(scan_rows)
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No registered cache entries yet. Visit Graphs or cached Insights to create entries.")

    st.markdown("### Delete Cache")
    st.caption("Deletes generated Results cache files and fingerprint/index JSON. It does not delete experiment results.")
    confirm = st.checkbox("I understand this only deletes derived Results cache files.", key="results_cache_delete_confirm")
    if st.button("Delete all Results cache", key="results_cache_delete_all", disabled=not confirm):
        deleted = results_cache_fingerprint.delete_results_cache_root()
        st.success(f"Deleted {deleted} cache file(s).")
