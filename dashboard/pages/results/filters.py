"""Results page sidebar filters and selection helpers."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))

def bind_context(ctx):
    globals().update(ctx)

def _clamp_form_selection_list(form_key, options, legacy_prefix):
    opts = list(options)
    if not opts:
        return
    opt_set = set(opts)
    cur = st.session_state.get(form_key)
    if cur is None:
        st.session_state[form_key] = [o for o in opts if st.session_state.get(f"{legacy_prefix}{o}", True)]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [o for o in cur if o in opt_set]
    st.session_state[form_key] = filtered if filtered else list(opts)


def _clamp_form_single_selection(form_key, options, legacy_prefix=None):
    opts = list(options)
    if not opts:
        return None
    cur = st.session_state.get(form_key)
    if isinstance(cur, list):
        cur = cur[0] if cur else None
    if cur not in opts and legacy_prefix:
        legacy_selected = [o for o in opts if st.session_state.get(f"{legacy_prefix}{o}", False)]
        cur = legacy_selected[0] if legacy_selected else None
    if cur not in opts:
        cur = opts[0]
    if st.session_state.get(form_key) != cur:
        st.session_state[form_key] = cur
    return cur


def _sync_pills_form_to_legacy_pickers(snapshots):
    for form_key, legacy_prefix, all_options in snapshots:
        raw = st.session_state.get(form_key)
        if raw is None:
            continue
        sel = raw if isinstance(raw, list) else ([raw] if raw is not None else [])
        for opt in all_options:
            st.session_state[f"{legacy_prefix}{opt}"] = any(opt == x for x in sel)


def _sync_single_form_to_legacy_picker(form_key, legacy_prefix, all_options):
    selected = st.session_state.get(form_key)
    if isinstance(selected, list):
        selected = selected[0] if selected else None
    for opt in all_options:
        st.session_state[f"{legacy_prefix}{opt}"] = opt == selected


def _filter_checkbox_grid(options, key_prefix, labels=None, cols=4):
    labels = labels or {}
    if not options:
        return
    ncols = max(1, int(cols))
    rows = [options[i:i + ncols] for i in range(0, len(options), ncols)]
    for row in rows:
        cols_row = st.columns(len(row))
        for i, opt in enumerate(row):
            key = f"{key_prefix}{opt}"
            st.session_state.setdefault(key, True)
            cols_row[i].checkbox(labels.get(opt, str(opt)), key=key)


def _pills_multi_row(label, options, form_key, legacy_prefix, labels_map=None):
    labels_map = labels_map or {}
    opts = list(options)
    if not opts:
        return
    _clamp_form_selection_list(form_key, opts, legacy_prefix)
    st.pills(
        label,
        options=opts,
        selection_mode="multi",
        key=form_key,
        format_func=lambda x: labels_map.get(x, str(x)),
    )


def _pills_single_row(label, options, form_key, legacy_prefix, labels_map=None):
    labels_map = labels_map or {}
    opts = list(options)
    if not opts:
        return None
    _clamp_form_single_selection(form_key, opts, legacy_prefix)
    selected = st.pills(
        label,
        options=opts,
        selection_mode="single",
        key=form_key,
        format_func=lambda x: labels_map.get(x, str(x)),
    )
    if selected not in opts:
        selected = st.session_state.get(form_key)
    return selected if selected in opts else opts[0]


def _render_sidebar_filters(df):
    with st.sidebar:
        st.markdown("### Filters")
        st.caption("Use the arrow above to collapse this panel.")
        dataset_present = set(df["dataset"].dropna().astype(str).unique().tolist())
        dataset_opts = [d for d in LARGE_DATASETS_FIXED if d in dataset_present]
        dataset_opts.extend(sorted(dataset_present - set(dataset_opts), key=lambda v: _dim_sort_key("dataset", v)))
        selected_dataset = _clamp_form_single_selection("res_large_form_dataset", dataset_opts, "res_large_dataset_")
        scoped_df = df[df["dataset"].astype(str) == str(selected_dataset)].copy() if selected_dataset else df.iloc[0:0].copy()

        pool_opts = sorted(scoped_df["pool_base"].dropna().unique().tolist(), key=lambda v: _dim_sort_key("pool_base", v))
        pool_variant_opts = sorted(
            scoped_df["pool_variant"].dropna().unique().tolist(),
            key=lambda v: _dim_sort_key("pool_variant", v),
        )
        method_opts = sorted(
            scoped_df["method_display"].dropna().unique().tolist(),
            key=lambda v: _dim_sort_key("method_display", v),
        )
        model_opts = sorted(
            scoped_df["model_display"].dropna().unique().tolist(),
            key=lambda v: _dim_sort_key("model_display", v),
        )
        opt_opts = sorted(scoped_df["optimizer"].dropna().unique().tolist())
        epoch_opts = sorted({_safe_int(v) for v in scoped_df["epochs"].dropna().tolist() if _safe_int(v) is not None})
        bs_opts = sorted({_safe_int(v) for v in scoped_df["batch_size"].dropna().tolist() if _safe_int(v) is not None})
        lr_opts = sorted({_safe_float(v) for v in scoped_df["cd_lr"].dropna().tolist() if _safe_float(v) is not None})
        wd_opts = sorted({_safe_float(v) for v in scoped_df["weight_decay"].dropna().tolist() if _safe_float(v) is not None})
        mom_opts = sorted({_safe_float(v) for v in scoped_df["momentum"].dropna().tolist() if _safe_float(v) is not None})
        mom_sidebar_opts = list(mom_opts)
        if scoped_df["momentum"].isna().any():
            mom_sidebar_opts.append("NA")

        for _opts, _pfx in (
            (method_opts, "res_large_method_"),
            (pool_opts, "res_large_pool_"),
            (pool_variant_opts, "res_large_pool_variant_"),
            (model_opts, "res_large_model_"),
            (list(POSTHOC_SCORE_NAMES), "res_large_knownness_score_"),
            (opt_opts, "res_large_opt_"),
            (epoch_opts, "res_large_epoch_"),
            (bs_opts, "res_large_bs_"),
            (lr_opts, "res_large_lr_"),
            (wd_opts, "res_large_wd_"),
            (mom_sidebar_opts, "res_large_mom_"),
        ):
            for _opt in _opts:
                default_value = POSTHOC_SCORE_DEFAULTS.get(_opt, True) if _pfx == "res_large_knownness_score_" else True
                st.session_state.setdefault(f"{_pfx}{_opt}", default_value)

        st.caption(
            "Use the same workflow as the small-results page: adjust sidebar filters and click **Apply filters**. "
            "Large results replace known-class factors with **Pool** and **Pool variant**."
        )
        with st.form("res_large_filters_form", clear_on_submit=False):
            if _HAS_ST_PILLS:
                _pills_multi_row("Method", method_opts, "res_large_form_methods", "res_large_method_")
            else:
                st.write("**Method**")
                _filter_checkbox_grid(method_opts, "res_large_method_", cols=4)

            ds_labels = {d: DATASET_DISPLAY_NAMES.get(d, d) for d in dataset_opts}
            if _HAS_ST_PILLS:
                selected_dataset = _pills_single_row("Dataset", dataset_opts, "res_large_form_dataset", "res_large_dataset_", ds_labels)
            else:
                selected_dataset = st.radio(
                    "Dataset",
                    options=dataset_opts,
                    horizontal=True,
                    key="res_large_form_dataset",
                    format_func=lambda x: ds_labels.get(x, str(x)),
                )

            pool_labels = {p: str(p) for p in pool_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Pool", pool_opts, "res_large_form_pools", "res_large_pool_", pool_labels)
            else:
                st.write("**Pool**")
                _filter_checkbox_grid(pool_opts, "res_large_pool_", labels=pool_labels, cols=min(6, max(1, len(pool_opts))))

            pv_labels = {pv: str(pv) for pv in pool_variant_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Pool variant", pool_variant_opts, "res_large_form_pool_variants", "res_large_pool_variant_", pv_labels)
            else:
                st.write("**Pool variant**")
                _filter_checkbox_grid(pool_variant_opts, "res_large_pool_variant_", labels=pv_labels, cols=max(1, len(pool_variant_opts)))

            model_labels = {m: m for m in model_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Model", model_opts, "res_large_form_models", "res_large_model_", model_labels)
            else:
                st.write("**Model**")
                _filter_checkbox_grid(model_opts, "res_large_model_", labels=model_labels, cols=4)

            score_labels = POSTHOC_SCORE_LABELS
            if _HAS_ST_PILLS:
                _pills_multi_row("Knownness Score", list(POSTHOC_SCORE_NAMES), "res_large_form_knownness_scores", "res_large_knownness_score_", score_labels)
            else:
                st.write("**Knownness Score**")
                _filter_checkbox_grid(list(POSTHOC_SCORE_NAMES), "res_large_knownness_score_", labels=score_labels, cols=len(POSTHOC_SCORE_NAMES))

            if _HAS_ST_PILLS:
                _pills_multi_row("Optimizer", opt_opts, "res_large_form_opts", "res_large_opt_")
            else:
                st.write("**Optimizer**")
                _filter_checkbox_grid(opt_opts, "res_large_opt_", cols=max(1, len(opt_opts)))

            epoch_labels = {e: str(int(e)) for e in epoch_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Epochs", epoch_opts, "res_large_form_epochs", "res_large_epoch_", epoch_labels)
            else:
                st.write("**Epochs**")
                _filter_checkbox_grid(epoch_opts, "res_large_epoch_", labels=epoch_labels, cols=min(6, max(1, len(epoch_opts))))

            bs_labels = {b: str(int(b)) for b in bs_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Batch size", bs_opts, "res_large_form_bs", "res_large_bs_", bs_labels)
            else:
                st.write("**Batch size**")
                _filter_checkbox_grid(bs_opts, "res_large_bs_", labels=bs_labels, cols=min(6, max(1, len(bs_opts))))

            lr_labels = {lr: (str(lr) if float(lr) >= 0.01 else f"{float(lr):.4f}") for lr in lr_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Learning rate", lr_opts, "res_large_form_lr", "res_large_lr_", lr_labels)
            else:
                st.write("**Learning rate**")
                _filter_checkbox_grid(lr_opts, "res_large_lr_", labels=lr_labels, cols=min(6, max(1, len(lr_opts))))

            wd_labels = {wd: "0" if abs(float(wd)) < 1e-15 else f"{float(wd):.0e}" for wd in wd_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Weight decay", wd_opts, "res_large_form_wd", "res_large_wd_", wd_labels)
            else:
                st.write("**Weight decay**")
                _filter_checkbox_grid(wd_opts, "res_large_wd_", labels=wd_labels, cols=min(6, max(1, len(wd_opts))))

            mom_labels = {mom: ("NA" if mom == "NA" else f"{float(mom):.3g}") for mom in mom_sidebar_opts}
            if _HAS_ST_PILLS:
                _pills_multi_row("Momentum", mom_sidebar_opts, "res_large_form_mom", "res_large_mom_", mom_labels)
            else:
                st.write("**Momentum**")
                _filter_checkbox_grid(mom_sidebar_opts, "res_large_mom_", labels=mom_labels, cols=min(6, max(1, len(mom_sidebar_opts))))

            submitted = st.form_submit_button("Apply filters", type="primary", use_container_width=True)

    if submitted and _HAS_ST_PILLS:
        _sync_single_form_to_legacy_picker("res_large_form_dataset", "res_large_dataset_", dataset_opts)
        _sync_pills_form_to_legacy_pickers(
            [
                ("res_large_form_methods", "res_large_method_", method_opts),
                ("res_large_form_pools", "res_large_pool_", pool_opts),
                ("res_large_form_pool_variants", "res_large_pool_variant_", pool_variant_opts),
                ("res_large_form_models", "res_large_model_", model_opts),
                ("res_large_form_knownness_scores", "res_large_knownness_score_", list(POSTHOC_SCORE_NAMES)),
                ("res_large_form_opts", "res_large_opt_", opt_opts),
                ("res_large_form_epochs", "res_large_epoch_", epoch_opts),
                ("res_large_form_bs", "res_large_bs_", bs_opts),
                ("res_large_form_lr", "res_large_lr_", lr_opts),
                ("res_large_form_wd", "res_large_wd_", wd_opts),
                ("res_large_form_mom", "res_large_mom_", mom_sidebar_opts),
            ]
        )
    elif submitted:
        _sync_single_form_to_legacy_picker("res_large_form_dataset", "res_large_dataset_", dataset_opts)

    selected_dataset = _clamp_form_single_selection("res_large_form_dataset", dataset_opts, "res_large_dataset_")
    selected_pools = [p for p in pool_opts if st.session_state.get(f"res_large_pool_{p}", True)]
    selected_pool_variants = [pv for pv in pool_variant_opts if st.session_state.get(f"res_large_pool_variant_{pv}", True)]
    selected_methods = [m for m in method_opts if st.session_state.get(f"res_large_method_{m}", True)]
    selected_models = [m for m in model_opts if st.session_state.get(f"res_large_model_{m}", True)]
    selected_opts = [o for o in opt_opts if st.session_state.get(f"res_large_opt_{o}", True)]
    selected_epochs = [e for e in epoch_opts if st.session_state.get(f"res_large_epoch_{e}", True)]
    selected_bs = [b for b in bs_opts if st.session_state.get(f"res_large_bs_{b}", True)]
    selected_lr = [lr for lr in lr_opts if st.session_state.get(f"res_large_lr_{lr}", True)]
    selected_wd = [wd for wd in wd_opts if st.session_state.get(f"res_large_wd_{wd}", True)]
    selected_mom = [mom for mom in mom_sidebar_opts if st.session_state.get(f"res_large_mom_{mom}", True)]

    mom_numeric = [v for v in selected_mom if v != "NA"]
    mom_mask = df["momentum"].isin(mom_numeric)
    if "NA" in selected_mom:
        mom_mask = mom_mask | df["momentum"].isna()
    mask = (
        (df["dataset"].astype(str) == str(selected_dataset))
        & df["pool_base"].isin(selected_pools)
        & df["pool_variant"].isin(selected_pool_variants)
        & df["method_display"].isin(selected_methods)
        & df["model_display"].isin(selected_models)
        & df["optimizer"].isin(selected_opts)
        & df["epochs"].isin(selected_epochs)
        & df["batch_size"].isin(selected_bs)
        & df["cd_lr"].isin(selected_lr)
        & df["weight_decay"].isin(selected_wd)
        & mom_mask
    )
    return df.loc[mask].copy()


