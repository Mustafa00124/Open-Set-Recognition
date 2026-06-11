"""Results page geometry analytics rendering."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))
try:
    from geometric.storage import artifact_destination as _geometry_artifact_destination
except Exception:
    _geometry_artifact_destination = None

def bind_context(ctx):
    globals().update(ctx)


def _column_tab_specs(row_dim, col_dims):
    specs = []
    for col_dim, col_label in col_dims:
        if col_dim == "dataset" and row_dim != "dataset":
            specs.append(("Overall", col_dim, True))
        specs.append((col_label, col_dim, False))
    return specs

def _build_geometry_analytics_df(df: pd.DataFrame):
    try:
        from geometric import analysis as ga
    except ImportError:
        return None, "Could not import geometric analysis."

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
        migrated_geometric_path = None
        if _geometry_artifact_destination is not None and geometric_path.is_file():
            candidate = _geometry_artifact_destination(PROJECT_ROOT, "geometry", geometric_path)
            if candidate.is_file():
                migrated_geometric_path = candidate
        if migrated_geometric_path is not None:
            metrics_path = migrated_geometric_path
        elif geometric_path.is_file():
            metrics_path = geometric_path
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
        from geometric import analysis as ga
    except ImportError:
        st.error("Could not import geometric analysis.")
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

    def _build_complete_metric_tables(source_df: pd.DataFrame, metric_key: str, row_dim: str, col_dim: str, *, collapse_dim=None, collapse_label="Overall"):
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
            if collapse_dim == col_dim:
                col_val = collapse_label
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
    tab_specs = _column_tab_specs(row_dim, col_dims)
    col_tabs = st.tabs([lbl for lbl, _, _ in tab_specs])

    for idx, (tab_label, col_dim, is_overall) in enumerate(tab_specs):
        with col_tabs[idx]:
            if is_overall:
                st.caption(f"Rows = {TABLE_DIM_LABELS[row_dim].lower()}, overall across all datasets.")
            else:
                st.caption(
                    f"Rows = {TABLE_DIM_LABELS[row_dim].lower()}, columns = {TABLE_DIM_LABELS[col_dim].lower()}."
                )
            st.markdown("### Detailed Configuration Tables")
            st.caption("Configuration-specific tables for the current filters (one block per configuration context).")
            tables = _build_complete_metric_tables(
                gdf,
                metric_key,
                row_dim,
                col_dim,
                collapse_dim=col_dim if is_overall else None,
            )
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


