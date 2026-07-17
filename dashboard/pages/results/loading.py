"""Results page result discovery and dataframe loading."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))
from dashboard.services.results import artifacts as results_artifacts
from dashboard.services.results import loading as results_loading

def bind_context(ctx):
    globals().update(ctx)

def _resolve_large_roots(workspace_key: str):
    """Resolve all filesystem roots for a selected large-results workspace."""
    return results_loading.resolve_large_roots(workspace_key, LARGE_WORKSPACE_CONFIGS, PROJECT_ROOT)


def _parse_pool_folder_token(known_folder):
    return results_loading.parse_pool_folder_token(known_folder)


def _resolve_pool_metadata(dataset, known_folder, payload):
    return results_loading.resolve_pool_metadata(
        dataset,
        known_folder,
        payload,
        pool_variant_label=_pool_variant_label,
    )


def _known_classes_csv(payload):
    return results_loading.known_classes_csv(payload)


def _result_base_dir_from_json(json_path: Path):
    return results_artifacts.result_base_dir_from_json(json_path)


def _latent_candidate_bases(path_method, dataset, known_folder, model, optimizer, epochs, seed):
    return results_artifacts.latent_candidate_bases(PROJECT_ROOT, path_method, dataset, known_folder, model, optimizer, epochs, seed)


def _resolve_latent_metrics_path(path_method, dataset, known_folder, model, optimizer, epochs, seed):
    return results_artifacts.resolve_latent_metrics_path(PROJECT_ROOT, path_method, dataset, known_folder, model, optimizer, epochs, seed)


def _resolve_circuit_analysis_path(path_method, dataset, known_folder, model, optimizer, epochs, seed):
    return results_artifacts.resolve_circuit_analysis_path(PROJECT_ROOT, path_method, dataset, known_folder, model, optimizer, epochs, seed)


def _load_large_runs(workspace_key: str):
    df, roots, _metadata = results_loading.load_large_runs_snapshot(
        workspace_key,
        project_root=PROJECT_ROOT,
        workspace_configs=LARGE_WORKSPACE_CONFIGS,
    )
    return df, roots


def _load_large_runs_snapshot_metadata(workspace_key: str):
    return results_loading.load_large_runs_snapshot_metadata(
        workspace_key,
        project_root=PROJECT_ROOT,
    )


def _refresh_large_runs_snapshot(workspace_key: str):
    return results_loading.refresh_large_runs_snapshot(
        workspace_key,
        project_root=PROJECT_ROOT,
        workspace_configs=LARGE_WORKSPACE_CONFIGS,
        metric_specs=METRIC_SPECS,
        posthoc_metric_keys=POSTHOC_METRIC_KEYS,
        canonical_model_name=_canonical_model_name,
        display_model=_display_model,
        display_method=_display_method,
        pool_variant_label=_pool_variant_label,
    )


def _format_snapshot_timestamp(value):
    text = str(value or "").strip()
    if not text:
        return "unknown"
    return text.replace("T", " ").replace("+00:00", " UTC")


def _render_results_snapshot_controls(workspace_key: str):
    metadata = _load_large_runs_snapshot_metadata(workspace_key)
    with st.sidebar:
        st.caption("Results snapshot")
        if metadata:
            st.caption(
                f"Last refreshed: {_format_snapshot_timestamp(metadata.get('generated_at'))} | "
                f"rows: {metadata.get('row_count', 0)}"
            )
            latest = metadata.get("latest_source_mtime")
            if latest:
                st.caption(f"Latest result in snapshot: {_format_snapshot_timestamp(latest)}")
        else:
            st.warning("No Results snapshot cache found. Refresh once to load this workspace.")
        if st.button("Refresh Results Snapshot", key=f"refresh_results_snapshot_{workspace_key}", type="primary"):
            with st.spinner("Scanning result JSONs and writing Results snapshot..."):
                _refresh_large_runs_snapshot(workspace_key)
            st.success("Results snapshot refreshed.")
            st.rerun()
        st.divider()
    return metadata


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


