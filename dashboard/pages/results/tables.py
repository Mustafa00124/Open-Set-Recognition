"""Streamlit rendering for Results tables and metric summaries.

This module is intentionally UI-facing: it builds the controls, tabs, styled
DataFrames, and per-table LaTeX export buttons. Reusable parsing, loading,
metric extraction, artifact lookup, and LaTeX formatting live in
``dashboard.services`` so they can be called outside Streamlit.
"""

from dashboard.pages.results import config as _config
globals().update(vars(_config))
from dashboard.services.results import cache_compute
from dashboard.services.results.tables import dataframe_to_latex_table

_LATEX_EXPORT_KEY_COUNTS = {}


def bind_context(ctx):
    globals().update(ctx)


def _styled_bold_cells(styled_table):
    if styled_table is None or not hasattr(styled_table, "_compute"):
        return set()
    try:
        computed = styled_table._compute()
        ctx = getattr(computed, "ctx", {}) or {}
    except Exception:
        return set()
    bold_cells = set()
    for cell, props in ctx.items():
        for prop, value in props:
            if str(prop).lower() == "font-weight" and str(value).strip().lower() in {"bold", "700"}:
                bold_cells.add(cell)
                break
    return bold_cells


def _latex_export_button(table_df, caption, key, styled_table=None):
    """Render a small per-table LaTeX export button."""
    latex = dataframe_to_latex_table(table_df, caption=caption, bold_cells=_styled_bold_cells(styled_table))
    if not latex:
        return

    base_button_key = f"latex_export_{key}"
    seen_count = _LATEX_EXPORT_KEY_COUNTS.get(base_button_key, 0)
    _LATEX_EXPORT_KEY_COUNTS[base_button_key] = seen_count + 1
    unique_suffix = "" if seen_count == 0 else f"_{seen_count}"
    button_key = f"{base_button_key}{unique_suffix}"
    text_key = f"latex_text_{key}{unique_suffix}"

    if st.button("Export LaTeX", key=button_key):
        if getattr(st, "dialog", None) is not None:
            @st.dialog("Export LaTeX")
            def _dialog():
                st.caption(caption)
                st.text_area("LaTeX", latex, height=360, key=text_key)

            _dialog()
        else:
            st.text_area("LaTeX", latex, height=360, key=text_key)


def _render_table_with_latex(table_df, styled_table, *, caption, key, hide_index=True):
    _latex_export_button(table_df, caption, key, styled_table=styled_table)
    st.dataframe(styled_table if styled_table is not None else table_df, use_container_width=True, hide_index=hide_index)


def _move_columns_first(df, first_cols):
    """Return df with identifier columns first, preserving all other columns."""
    if df is None or getattr(df, "empty", False):
        return df
    first = [col for col in first_cols if col in df.columns]
    if not first:
        return df
    remaining = [col for col in df.columns if col not in first]
    return df.loc[:, first + remaining]


def _order_table_frames(table_df, numeric_df, *first_cols):
    ordered_table = _move_columns_first(table_df, first_cols)
    ordered_numeric = _move_columns_first(numeric_df, first_cols)
    return ordered_table, ordered_numeric


def _column_tab_specs(row_dim, col_dims):
    specs = []
    for col_dim, col_label in col_dims:
        if col_dim == "dataset" and row_dim != "dataset":
            specs.append(("Overall", col_dim, True))
        specs.append((col_label, col_dim, False))
    return specs


def _select_column_layout(row_dim, col_dims, key_suffix):
    specs = _column_tab_specs(row_dim, col_dims)
    labels = [lbl for lbl, _col_dim, _is_overall in specs]
    selected = st.radio(
        "Column factor",
        options=labels,
        horizontal=True,
        key=f"large_column_factor_{key_suffix}",
    )
    return specs[labels.index(selected)]


def _column_tabs(row_dim, col_dims):
    specs = _column_tab_specs(row_dim, col_dims)
    return specs, st.tabs([lbl for lbl, _col_dim, _is_overall in specs])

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


def _build_metric_tables(df, metric_key, row_dim, col_dim, *, table_dims=None, collapse_dim=None, collapse_label="Overall"):
    table_dims = table_dims or TABLE_DIMS
    work = df.copy()
    if metric_key == "wall_time_seconds":
        work = work[work["wall_time_seconds"].notna()].copy()
    else:
        work = work[work[metric_key].notna()].copy()
    if work.empty:
        return []
    display_metric_key = _display_metric_key(metric_key)

    context_dims = [d for d, _ in table_dims if d not in {row_dim, col_dim}]
    tables = defaultdict(lambda: defaultdict(list))
    for row in work.to_dict("records"):
        context_key = tuple(row.get(dim) for dim in context_dims)
        row_val = row.get(row_dim)
        col_val = row.get(col_dim)
        if collapse_dim == col_dim:
            col_val = collapse_label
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


def _build_variant_metric_tables(df, variant_specs, row_dim, col_dim, *, table_dims=None, collapse_dim=None, collapse_label="Overall"):
    table_dims = table_dims or TABLE_DIMS
    work = df.copy()
    keep_rows = pd.Series(False, index=work.index)
    for _disp, mk in variant_specs:
        if mk in work.columns:
            keep_rows = keep_rows | work[mk].notna()
    work = work[keep_rows].copy()
    if work.empty:
        return []

    context_dims = [d for d, _ in table_dims if d not in {row_dim, col_dim}]
    tables = defaultdict(lambda: defaultdict(lambda: {mk: [] for _, mk in variant_specs}))
    for row in work.to_dict("records"):
        context_key = tuple(row.get(dim) for dim in context_dims)
        row_val = row.get(row_dim)
        col_val = row.get(col_dim)
        if collapse_dim == col_dim:
            col_val = collapse_label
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


def _render_average_and_extremes_simple(
    df,
    metric_key,
    row_dim,
    col_dim,
    style_fn,
    key_prefix="simple",
    *,
    table_dims=None,
    collapse_dim=None,
    collapse_label="Overall",
    key_suffix_extra="",
    workspace_key="main_experiments",
    source_fingerprint_payload=None,
):
    table_dims = table_dims or TABLE_DIMS
    work = df.copy()
    value_col = "wall_time_seconds" if metric_key == "wall_time_seconds" else metric_key
    work = work[work[value_col].notna()].copy()
    if work.empty:
        return
    display_metric_key = _display_metric_key(metric_key)
    row_title = TABLE_DIM_LABELS[row_dim]

    def _format_cell(cache_metric_key, mean, std, n):
        if metric_key == "wall_time_seconds":
            return _format_wall_time_cell(mean, std, n)
        return format_run_cell_mean_std(display_metric_key, mean, std, n)

    def _format_extreme_cell(cache_metric_key, vmax, vmin):
        if metric_key == "wall_time_seconds":
            return f"{_format_wall_time_cell(vmax, 0.0, 1)} | {_format_wall_time_cell(vmin, 0.0, 1)}"
        scale = 100.0 if display_metric_key == "auroc" else 1.0
        return f"{vmax * scale:.2f} | {vmin * scale:.2f}"

    cache_result = cache_compute.get_or_compute_average_table_cache(
        work,
        workspace_key=workspace_key,
        metric_key=metric_key,
        row_dim=row_dim,
        col_dim=col_dim,
        table_dims=table_dims,
        table_labels=TABLE_DIM_LABELS,
        format_dim_value=_format_dim_value,
        formatted_dim_sort_key=_formatted_dim_sort_key,
        format_cell=_format_cell,
        format_extreme_cell=_format_extreme_cell,
        value_getter=(lambda row: row.get(value_col)),
        collapse_dim=collapse_dim,
        collapse_label=collapse_label,
        source_fingerprint_payload=source_fingerprint_payload,
        register=False,
    )
    payload = cache_result.get("payload") or {}
    if not payload.get("rows"):
        return

    st.markdown("### Average Table")
    st.caption("Mean +/- std over table-level means across all matching configuration blocks in this section.")
    avg_df = pd.DataFrame(payload.get("rows") or [])
    avg_num_df = pd.DataFrame(payload.get("numeric_rows") or [])
    avg_df, avg_num_df = _order_table_frames(avg_df, avg_num_df, row_title)
    _render_table_with_latex(
        avg_df,
        style_fn(avg_df, id_col=row_title, numeric_df=avg_num_df),
        caption=f"Average {metric_key} by {row_title} and {TABLE_DIM_LABELS[col_dim]}",
        key=f"{key_prefix}_average_{row_dim}_{col_dim}{key_suffix_extra}",
    )

    st.markdown("### Extremes Table")
    st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
    ex_df = pd.DataFrame(payload.get("extreme_rows") or [])
    numeric_key = "extreme_numeric_rows_min" if style_fn is _style_bold_min else "extreme_numeric_rows_max"
    ex_num_df = pd.DataFrame(payload.get(numeric_key) or [])
    ex_df, ex_num_df = _order_table_frames(ex_df, ex_num_df, row_title)
    _render_table_with_latex(
        ex_df,
        style_fn(ex_df, id_col=row_title, numeric_df=ex_num_df),
        caption=f"Extremes {metric_key} by {row_title} and {TABLE_DIM_LABELS[col_dim]}",
        key=f"{key_prefix}_extremes_{row_dim}_{col_dim}{key_suffix_extra}",
    )


def _render_average_and_extremes_variant(
    df,
    row_dim,
    col_dim,
    variant_specs,
    key_prefix="variant",
    *,
    table_dims=None,
    collapse_dim=None,
    collapse_label="Overall",
    key_suffix_extra="",
):
    table_dims = table_dims or TABLE_DIMS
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
    context_dims = [d for d, _ in table_dims if d not in {row_dim, col_dim}]

    def _append_ordered(target, value):
        if value not in target:
            target.append(value)

    grouped = defaultdict(lambda: defaultdict(lambda: {mk: [] for _, mk in variant_specs}))
    for row in work.to_dict("records"):
        ctx = tuple(row.get(dim) for dim in context_dims)
        col_val = collapse_label if collapse_dim == col_dim else row.get(col_dim)
        cell = grouped[ctx][(row.get(row_dim), col_val)]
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
        avg_df, avg_num_df = _order_table_frames(avg_df, avg_num_df, (row_title, ""))
    _render_table_with_latex(
        avg_df,
        _style_bold_max(avg_df, id_col=(row_title, ""), numeric_df=avg_num_df),
        caption=f"Average grouped metrics by {row_title} and {TABLE_DIM_LABELS[col_dim]}",
        key=f"{key_prefix}_average_{row_dim}_{col_dim}{key_suffix_extra}",
    )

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
        ex_df, ex_num_df = _order_table_frames(ex_df, ex_num_df, (row_title, ""))
    _render_table_with_latex(
        ex_df,
        _style_bold_max(ex_df, id_col=(row_title, ""), numeric_df=ex_num_df),
        caption=f"Extremes grouped metrics by {row_title} and {TABLE_DIM_LABELS[col_dim]}",
        key=f"{key_prefix}_extremes_{row_dim}_{col_dim}{key_suffix_extra}",
    )


def _render_tables(df, workspace_key="main_experiments"):
    global _LATEX_EXPORT_KEY_COUNTS
    _LATEX_EXPORT_KEY_COUNTS = {}
    table_dims = _table_dims_for_workspace(workspace_key)

    def _aggregate_config_metrics(source_df, metric_keys):
        cfg_dims = [dim for dim, _ in table_dims]
        keep_cols = cfg_dims + [k for k in metric_keys if k in source_df.columns]
        work = source_df[keep_cols].copy()
        if work.empty:
            return work
        agg = work.groupby(cfg_dims, dropna=False)[[k for k in metric_keys if k in work.columns]].mean().reset_index()
        return agg

    def _factor_tabs(key_suffix):
        row_labels = [lbl for _, lbl in table_dims]
        row_label_to_dim = {lbl: dim for dim, lbl in table_dims}
        selected_row_label = st.radio(
            "Row factor",
            options=row_labels,
            horizontal=True,
            key=f"large_row_factor_{key_suffix}",
        )
        row_dim = row_label_to_dim[selected_row_label]
        col_dims = [(d, lbl) for d, lbl in table_dims if d != row_dim]
        return row_dim, col_dims

    def _render_simple_metric(metric_key, metric_title, key_suffix, lower_is_better=False, source_df=None):
        metric_df = source_df if source_df is not None else df
        row_dim, col_dims = _factor_tabs(key_suffix)
        value_col = "wall_time_seconds" if metric_key == "wall_time_seconds" else metric_key
        if value_col in metric_df.columns:
            metric_source_df = metric_df[metric_df[value_col].notna()].copy()
        else:
            metric_source_df = metric_df.iloc[0:0].copy()
        tab_specs, col_tabs = _column_tabs(row_dim, col_dims)
        style_fn = _style_bold_min if lower_is_better else _style_bold_max
        for idx, (tab_label, col_dim, is_overall) in enumerate(tab_specs):
            with col_tabs[idx]:
                tab_key_suffix = f"_{'overall' if is_overall else col_dim}"
                if is_overall:
                    st.caption(f"{metric_title}: overall average across all datasets.")
                else:
                    st.caption(f"{metric_title}: rows = {TABLE_DIM_LABELS[row_dim].lower()}, columns = {TABLE_DIM_LABELS[col_dim].lower()}.")
                value_col = "wall_time_seconds" if metric_key == "wall_time_seconds" else metric_key
                if value_col not in metric_df.columns or metric_df[value_col].dropna().empty:
                    st.info("No rows matched the current filters for this layout.")
                    continue
                _render_average_and_extremes_simple(
                    metric_df,
                    metric_key,
                    row_dim,
                    col_dim,
                    style_fn,
                    key_suffix,
                    table_dims=table_dims,
                    collapse_dim=col_dim if is_overall else None,
                    key_suffix_extra=tab_key_suffix,
                    workspace_key=workspace_key,
                )

    def _render_variant_metric(variant_specs, metric_title, key_suffix):
        row_dim, col_dims = _factor_tabs(key_suffix)
        tab_specs, col_tabs = _column_tabs(row_dim, col_dims)
        for idx, (tab_label, col_dim, is_overall) in enumerate(tab_specs):
            with col_tabs[idx]:
                tab_key_suffix = f"_{'overall' if is_overall else col_dim}"
                sublabels = " / ".join(disp for disp, _mk in variant_specs)
                if is_overall:
                    st.caption(f"{metric_title}: overall average across all datasets ({sublabels}).")
                else:
                    st.caption(f"{metric_title}: grouped columns ({sublabels}).")
                if not any(mk in df.columns and df[mk].notna().any() for _disp, mk in variant_specs):
                    st.info("No rows matched the current filters for this layout.")
                    continue
                _render_average_and_extremes_variant(
                    df,
                    row_dim,
                    col_dim,
                    variant_specs,
                    key_suffix,
                    table_dims=table_dims,
                    collapse_dim=col_dim if is_overall else None,
                    key_suffix_extra=tab_key_suffix,
                )

    def _render_posthoc_auroc(metric_title="AUROC (%)", pairwise_classes=None):
        selected_scores = [s for s in POSTHOC_SCORE_NAMES if st.session_state.get(f"res_large_knownness_score_{s}", POSTHOC_SCORE_DEFAULTS.get(s, True))]
        if not selected_scores:
            st.info("Select at least one Knownness Score in the sidebar.")
            return
        selected_score_labels = [POSTHOC_SCORE_LABELS[s] for s in selected_scores]

        dims = []
        for dim_spec in table_dims:
            if dim_spec[0] in {"optimizer", "optimizer_display"}:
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
        tab_specs, col_tabs = _column_tabs(row_dim, col_dims)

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

        def _build(row_dim, col_dim, *, collapse_dim=None):
            score_df, split = _build_score_df(col_dim)
            if score_df.empty:
                return [], split
            active_dims = list(dims) if split else [d for d in dims if d[0] != "knownness_score"]
            context_dims = [d for d, _ in active_dims if d not in {row_dim, col_dim}]
            tables = defaultdict(lambda: defaultdict(list))
            for row in score_df.to_dict("records"):
                context_key = tuple(row.get(dim) for dim in context_dims)
                col_val = "Overall" if collapse_dim == col_dim else row.get(col_dim)
                tables[context_key][(row.get(row_dim), col_val)].append(row.get("posthoc_auroc"))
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

        def _render_cached_posthoc_summary(score_df, active_dims, row_dim, col_dim, key_scope, *, collapse_dim=None):
            row_title = labels[row_dim]
            score_names_token = "-".join(selected_scores)
            pairwise_token = ""
            if pairwise_classes is not None:
                pairwise_token = f"_train_{pairwise_classes[0]}_test_{pairwise_classes[1]}"
            cache_metric_key = f"posthoc_auroc_{score_names_token}{pairwise_token}"

            def _format_cell(_metric_key, mean, std, n):
                return format_run_cell_mean_std("auroc", mean, std, n)

            def _format_extreme(_metric_key, vmax, vmin):
                return f"{vmax * 100.0:.2f} | {vmin * 100.0:.2f}"

            cache_result = cache_compute.get_or_compute_average_table_cache(
                score_df,
                workspace_key=workspace_key,
                metric_key=cache_metric_key,
                row_dim=row_dim,
                col_dim=col_dim,
                table_dims=active_dims,
                table_labels=labels,
                format_dim_value=_format_dim_value,
                formatted_dim_sort_key=_formatted_dim_sort_key,
                format_cell=_format_cell,
                format_extreme_cell=_format_extreme,
                value_getter=(lambda row: row.get("posthoc_auroc")),
                collapse_dim=collapse_dim,
                register=False,
            )
            payload = cache_result.get("payload") or {}
            if not payload.get("rows"):
                st.info("No rows available for this layout.")
                return
            st.markdown("### Average Table")
            st.caption("Mean +/- std over table-level means across all matching configuration blocks in this section.")
            avg_df = pd.DataFrame(payload.get("rows") or [])
            avg_num_df = pd.DataFrame(payload.get("numeric_rows") or [])
            avg_df, avg_num_df = _order_table_frames(avg_df, avg_num_df, row_title)
            _render_table_with_latex(
                avg_df,
                _style_bold_max(avg_df, id_col=row_title, numeric_df=avg_num_df),
                caption=f"Average {metric_title} by {row_title} and {labels[col_dim]}",
                key=f"posthoc_average_{key_scope}_{row_dim}_{col_dim}",
            )
            st.markdown("### Extremes Table")
            st.caption("Cell-wise extremes over table-level means across all matching configuration blocks: max | min.")
            ex_df = pd.DataFrame(payload.get("extreme_rows") or [])
            ex_num_df = pd.DataFrame(payload.get("extreme_numeric_rows_max") or [])
            ex_df, ex_num_df = _order_table_frames(ex_df, ex_num_df, row_title)
            _render_table_with_latex(
                ex_df,
                _style_bold_max(ex_df, id_col=row_title, numeric_df=ex_num_df),
                caption=f"Extremes {metric_title} by {row_title} and {labels[col_dim]}",
                key=f"posthoc_extremes_{key_scope}_{row_dim}_{col_dim}",
            )

        def _ctx_header(ctx_map):
            return " | ".join(
                f"{labels[dim]}={_format_dim_value(dim, value)}"
                for dim, value in ctx_map.items()
                if dim in labels
            )

        def _render_summary_tables(tables, key_scope):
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
            avg_df, avg_num_df = _order_table_frames(avg_df, avg_num_df, row_title)
            _render_table_with_latex(
                avg_df,
                _style_bold_max(avg_df, id_col=row_title, numeric_df=avg_num_df),
                caption=f"Average {metric_title} by {row_title} and {labels[col_dim]}",
                key=f"posthoc_average_{key_scope}_{row_dim}_{col_dim}",
            )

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
            ex_df, ex_num_df = _order_table_frames(ex_df, ex_num_df, row_title)
            _render_table_with_latex(
                ex_df,
                _style_bold_max(ex_df, id_col=row_title, numeric_df=ex_num_df),
                caption=f"Extremes {metric_title} by {row_title} and {labels[col_dim]}",
                key=f"posthoc_extremes_{key_scope}_{row_dim}_{col_dim}",
            )

        for idx, (tab_label, col_dim, is_overall) in enumerate(tab_specs):
            with col_tabs[idx]:
                tab_key_scope = f"tab{idx}_{'overall' if is_overall else 'by'}"
                score_df, split = _build_score_df(col_dim)
                if split:
                    st.caption(f"{metric_title} is split by post-hoc Knownness Score: {score_list_txt}.")
                else:
                    if is_overall:
                        st.caption(f"{metric_title} shown here is the overall average of selected Knownness Scores across all datasets: {score_list_txt}.")
                    else:
                        st.caption(f"{metric_title} shown here is the average of selected Knownness Scores: {score_list_txt}.")
                if score_df.empty:
                    st.error("No rows matched this layout. The selected result JSONs may be missing required post-hoc knownness fields.")
                    continue
                active_dims = list(dims) if split else [d for d in dims if d[0] != "knownness_score"]
                _render_cached_posthoc_summary(
                    score_df,
                    active_dims,
                    row_dim,
                    col_dim,
                    tab_key_scope,
                    collapse_dim=col_dim if is_overall else None,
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
            return tuple((k, row.get(k)) for k in cfg_df.columns if k in dict(table_dims) and k != dim)

        factor_tabs = st.tabs([lbl for _, lbl in table_dims])
        for ti, (factor_dim, factor_label) in enumerate(table_dims):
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
                _render_table_with_latex(
                    pair_df,
                    styled,
                    caption=f"{factor_label} pairwise delta ({metric_title})",
                    key=f"factor_variation_{metric_key}_{factor_dim}",
                )

    def _render_target_relationships():
        st.caption(
            "Spearman relationship and pairwise inversion rate between AUROC and CS accuracy across matched "
            "configurations in each factor cell."
        )
        cfg_df = _aggregate_config_metrics(df, ["auroc", "cs_accuracy"])
        if cfg_df.empty or cfg_df["auroc"].dropna().empty or cfg_df["cs_accuracy"].dropna().empty:
            st.info("No rows available for AUROC / CS accuracy relationship analysis.")
            return

        row_labels = [lbl for _, lbl in table_dims]
        row_label_to_dim = {lbl: dim for dim, lbl in table_dims}
        selected_row_label = st.radio(
            "Row factor",
            options=row_labels,
            key="large_target_row_factor",
            horizontal=True,
        )
        row_dim = row_label_to_dim[selected_row_label]
        col_dims = [(d, lbl) for d, lbl in table_dims if d != row_dim]
        tab_specs, col_tabs = _column_tabs(row_dim, col_dims)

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

        for ti, (tab_label, col_dim, is_overall) in enumerate(tab_specs):
            with col_tabs[ti]:
                context_dims = [d for d, _ in table_dims if d not in {row_dim, col_dim}]
                table_map = defaultdict(lambda: defaultdict(list))
                for _, row in cfg_df.iterrows():
                    key = tuple(row.get(dim) for dim in context_dims)
                    col_val = "Overall" if is_overall else row.get(col_dim)
                    table_map[key][(row.get(row_dim), col_val)].append((row.get("auroc"), row.get("cs_accuracy")))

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
                    continue
                _render_table_with_latex(
                    rel_df,
                    rel_df,
                    caption=f"Spearman AUROC and CS accuracy by {selected_row_label} and {TABLE_DIM_LABELS[col_dim]}",
                    key=f"target_spearman_{row_dim}_{col_dim}",
                )

                st.markdown("### Pairwise inversion rate")
                inv_df = pd.DataFrame(inv_rows_out)
                if inv_df.empty:
                    st.info("No inversion rows available.")
                    continue
                _render_table_with_latex(
                    inv_df,
                    _style_bold_min(inv_df, id_col=selected_row_label),
                    caption=f"Pairwise inversion rate by {selected_row_label} and {TABLE_DIM_LABELS[col_dim]}",
                    key=f"target_inversion_{row_dim}_{col_dim}",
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
        _render_geometry_analysis(df, workspace_key=workspace_key)
    elif selected_table_category == "Target Relationships":
        _render_target_relationships()
    else:
        _render_simple_metric("wall_time_seconds", "Wall time (queue wall-clock per run)", "wall_time")


