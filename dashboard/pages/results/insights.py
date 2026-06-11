"""Results page ranking and pool intervention insights."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))

def bind_context(ctx):
    globals().update(ctx)

def _target_auroc_value(row, target):
    if target == "Overall":
        return _safe_float(row.get("auroc"))
    val = _pairwise_auroc_value(row.get("pairwise_auroc_train_all"), "all", target)
    return val


def _available_target_options(df):
    targets = set()
    for payload in df.get("pairwise_auroc_train_all", []):
        if not isinstance(payload, dict):
            continue
        targets.update(str(x) for x in (payload.get("test_classes") or []))
    numeric_targets = []
    for t in targets:
        ti = _safe_int(t)
        if ti is not None and ti >= 10:
            numeric_targets.append(str(ti))
    return ["Overall"] + sorted(numeric_targets, key=lambda x: int(x))


def _target_label(target, df):
    if target == "Overall":
        return "Overall unknown set"
    datasets = sorted(df["dataset"].dropna().astype(str).unique().tolist()) if "dataset" in df.columns else []
    return _auroc_option_label(target, datasets)


def _target_context_key(row):
    return (
        row.get("method_display"),
        row.get("dataset"),
        row.get("pool_variant"),
        row.get("model_display"),
        row.get("optimizer"),
        row.get("epochs"),
        row.get("batch_size"),
        row.get("cd_lr"),
        row.get("weight_decay"),
        row.get("momentum"),
        row.get("seed"),
    )


def _target_pool_values(df, target):
    values = defaultdict(list)
    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        val = _target_auroc_value(row, target)
        if val is None or pd.isna(val):
            continue
        values[(pool, _target_context_key(row))].append(float(val) * 100.0)
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in values.items() if v}


def _pool_context_metric_values(df, metric_col):
    values = defaultdict(list)
    if metric_col not in df.columns:
        return {}
    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        val = _safe_float(row.get(metric_col))
        if val is None or pd.isna(val):
            continue
        values[(pool, _target_context_key(row))].append(float(val))
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in values.items() if v}


def _summarize_deltas(deltas):
    vals = [float(x) for x in deltas if x is not None and not pd.isna(x)]
    if not vals:
        return None
    ser = pd.Series(vals, dtype=float)
    pos = int((ser > 0).sum())
    neg = int((ser < 0).sum())
    n = int(len(ser))
    support = max(pos, neg) / n if n else 0.0
    return {
        "mean": float(ser.mean()),
        "median": float(ser.median()),
        "std": float(ser.std(ddof=0)) if n > 1 else 0.0,
        "n": n,
        "pos": pos,
        "neg": neg,
        "support": support,
        "direction": "helps" if pos >= neg else "hurts",
    }


def _effect_strength_label(summary, min_effect=1.0, min_support=0.75, min_directional_support=0.60):
    if not summary:
        return "no data"
    direction = summary["direction"]
    if summary["support"] < min_directional_support:
        return f"very weak {direction}"
    if abs(summary["mean"]) < min_effect or summary["support"] < min_support:
        return f"weak {direction}"
    return f"consistent {direction}"


def _summary_support_label(summary):
    if not summary:
        return "-"
    return f"{max(summary['pos'], summary['neg'])}/{summary['n']}"


def _pool_effect_rows_for_target(df, target):
    values = _target_pool_values(df, target)
    rows = []
    for start_pool, end_pool, effect_label, class_label, comparison in POOL_EFFECT_COMPARISONS:
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas = [values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts]
        summary = _summarize_deltas(deltas)
        if not summary:
            continue
        rows.append({
            "Intervention": effect_label,
            "Class": class_label,
            "Comparison": comparison,
            "Mean delta": summary["mean"],
            "Median delta": summary["median"],
            "Support": f"{max(summary['pos'], summary['neg'])}/{summary['n']}",
            "Direction": summary["direction"],
            "Signal": _effect_strength_label(summary),
            "_support_ratio": summary["support"],
        })
    return rows


def _pool_swap_rows_for_target(df, target):
    values = _target_pool_values(df, target)
    rows = []
    for start_pool, end_pool, swap_label, effect_label, comparison in POOL_SWAP_COMPARISONS:
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas = [values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts]
        summary = _summarize_deltas(deltas)
        if not summary:
            continue
        rows.append({
            "Swap": swap_label,
            "Intervention": effect_label,
            "Comparison": comparison,
            "Mean delta": summary["mean"],
            "Median delta": summary["median"],
            "Support": f"{max(summary['pos'], summary['neg'])}/{summary['n']}",
            "Direction": summary["direction"],
            "Signal": _effect_strength_label(summary),
            "_support_ratio": summary["support"],
        })
    return rows


def _target_pool_rank_rows(df, target):
    values = _target_pool_values(df, target)
    by_pool = defaultdict(list)
    for (pool, _ctx), val in values.items():
        by_pool[pool].append(val)
    rows = []
    for pool, vals in by_pool.items():
        ser = pd.Series(vals, dtype=float)
        rows.append({
            "Pool": pool,
            "Classes": ", ".join(_class_label_for_dataset("cifar10-100", c).split(" (", 1)[0] for c in sorted(CIFAR10_100_POOL_CLASSES[pool])),
            "Mean AUROC": float(ser.mean()),
            "Std": float(ser.std(ddof=0)) if len(ser) > 1 else 0.0,
            "Runs": int(len(ser)),
        })
    rows.sort(key=lambda r: (-r["Mean AUROC"], _pool_sort_key(r["Pool"])))
    return rows


def _target_family_comparison_rows(df, target):
    values = _target_pool_values(df, target)
    rows = []
    for family, pools in CIFAR10_100_POOL_FAMILIES.items():
        if family == "All pools":
            continue
        vals = [val for (pool, _ctx), val in values.items() if pool in set(pools)]
        if not vals:
            continue
        ser = pd.Series(vals, dtype=float)
        rows.append({
            "Family": family,
            "Pools": ", ".join(pools),
            "Mean AUROC": float(ser.mean()),
            "Std": float(ser.std(ddof=0)) if len(ser) > 1 else 0.0,
            "Runs": int(len(ser)),
        })
    rows.sort(key=lambda r: -r["Mean AUROC"])
    return rows


def _target_effect_guide_rows(df, targets):
    rows = []
    for target in targets:
        if target == "Overall":
            continue
        interventions = _pool_effect_rows_for_target(df, target)
        if not interventions:
            continue
        best = max(interventions, key=lambda r: abs(r["Mean delta"]) * float(r["_support_ratio"]))
        strong = [r for r in interventions if str(r["Signal"]).startswith("consistent ")]
        weak = [r for r in interventions if not str(r["Signal"]).startswith("consistent ")]
        rows.append({
            "Target": _target_label(target, df),
            "Strongest intervention": best["Intervention"],
            "Class": best["Class"],
            "Mean delta": best["Mean delta"],
            "Support": best["Support"],
            "Signal score": abs(best["Mean delta"]) * float(best["_support_ratio"]),
            "Consistent add tests": len(strong),
            "Weak / mixed add tests": len(weak),
        })
    rows.sort(key=lambda r: -r["Signal score"])
    return rows


def _signal_score_from_row(row):
    support_token = str(row.get("Support") or "0/0").split("/", 1)
    try:
        support = float(support_token[0]) / float(support_token[1])
    except (TypeError, ValueError, ZeroDivisionError):
        support = 0.0
    try:
        delta = abs(float(row.get("Mean delta")))
    except (TypeError, ValueError):
        delta = 0.0
    return delta * support


def _comparison_group_summary(df, target, comparisons):
    values = _target_pool_values(df, target)
    deltas = []
    for start_pool, end_pool in comparisons:
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas.extend(values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts)
    return _summarize_deltas(deltas)


def _known_class_rates_from_confusion(confusion_json_path):
    path = Path(str(confusion_json_path or ""))
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}
    cm = payload.get("confusion_matrix") or []
    row_labels = payload.get("confusion_matrix_row_labels") or []
    col_labels = payload.get("confusion_matrix_col_labels") or []
    if not cm or not row_labels or not col_labels:
        return {}
    rates = {}
    unknown_idx = col_labels.index("unknown") if "unknown" in col_labels else None
    for row_idx, row_label in enumerate(row_labels):
        label = str(row_label)
        if not label.startswith("known_"):
            continue
        try:
            cls = int(label.split("_", 1)[1])
        except (TypeError, ValueError):
            continue
        if row_idx >= len(cm):
            continue
        row = cm[row_idx]
        total = float(sum(row))
        if total <= 0:
            continue
        correct_idx = col_labels.index(label) if label in col_labels else None
        correct = float(row[correct_idx]) if correct_idx is not None and correct_idx < len(row) else 0.0
        rejected = float(row[unknown_idx]) if unknown_idx is not None and unknown_idx < len(row) else 0.0
        rates[cls] = {
            "csa": 100.0 * correct / total,
            "reject": 100.0 * rejected / total,
        }
    return rates


def _retained_known_csa_value(row, retained_classes):
    rates = _known_class_rates_from_confusion(row.get("confusion_json_path"))
    vals = []
    for cls in retained_classes:
        item = rates.get(int(cls))
        if item is not None and item.get("csa") is not None:
            vals.append(float(item["csa"]))
    if not vals:
        return None
    return float(pd.Series(vals, dtype=float).mean())


def _retained_csa_group_summary(df, comparisons):
    row_groups = defaultdict(list)
    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        row_groups[(pool, _target_context_key(row))].append(row)
    deltas = []
    for start_pool, end_pool in comparisons:
        retained_classes = sorted(CIFAR10_100_POOL_CLASSES[start_pool] & CIFAR10_100_POOL_CLASSES[end_pool])
        if not retained_classes:
            continue
        start_contexts = {ctx for pool, ctx in row_groups if pool == start_pool}
        end_contexts = {ctx for pool, ctx in row_groups if pool == end_pool}
        for ctx in sorted(start_contexts & end_contexts):
            start_vals = [_retained_known_csa_value(row, retained_classes) for row in row_groups[(start_pool, ctx)]]
            end_vals = [_retained_known_csa_value(row, retained_classes) for row in row_groups[(end_pool, ctx)]]
            start_vals = [v for v in start_vals if v is not None and not pd.isna(v)]
            end_vals = [v for v in end_vals if v is not None and not pd.isna(v)]
            if not start_vals or not end_vals:
                continue
            deltas.append(float(pd.Series(end_vals, dtype=float).mean()) - float(pd.Series(start_vals, dtype=float).mean()))
    return _summarize_deltas(deltas)


def _wide_effect_summary_rows(df, targets, include_overall=True):
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    rows = []
    for target in target_list:
        out = {"Target": _target_label(target, df)}
        best_score = -1.0
        best_intervention = "-"
        for prefix, comparisons in EFFECT_OVERVIEW_GROUPS:
            summary = _comparison_group_summary(df, target, comparisons)
            if summary is None:
                out[f"{prefix} delta"] = "-"
                out[f"{prefix} support"] = "-"
                out[f"{prefix} signal"] = "-"
                continue
            support = f"{max(summary['pos'], summary['neg'])}/{summary['n']}"
            score = abs(float(summary["mean"])) * float(summary["support"])
            out[f"{prefix} delta"] = float(summary["mean"])
            out[f"{prefix} support"] = support
            out[f"{prefix} signal"] = score
            if score > best_score:
                best_score = score
                best_intervention = prefix
        out["Strongest intervention"] = best_intervention
        out["Best signal"] = best_score if best_score >= 0 else None
        rows.append(out)
    return rows


def _effect_target_rows(df, targets, label, comparisons, include_overall=True):
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    retained_csa = _retained_csa_group_summary(df, comparisons)
    retained_delta = retained_csa["mean"] if retained_csa else None
    retained_support = f"{max(retained_csa['pos'], retained_csa['neg'])}/{retained_csa['n']}" if retained_csa else "-"
    rows = []
    for target in target_list:
        summary = _comparison_group_summary(df, target, comparisons)
        if summary is None:
            continue
        signal = abs(float(summary["mean"])) * float(summary["support"])
        rows.append({
            "Target": _target_label(target, df),
            "AUROC delta": float(summary["mean"]),
            "AUROC support": f"{max(summary['pos'], summary['neg'])}/{summary['n']}",
            "AUROC signal": signal,
            "Retained CSA delta": retained_delta,
            "Retained CSA support": retained_support,
        })
    rows.sort(key=lambda r: float(r["AUROC signal"]), reverse=True)
    return rows


def _wide_pool_family_rows(df, targets, include_overall=True):
    rows = []
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    for target in target_list:
        family_rows = {r["Family"]: r for r in _target_family_comparison_rows(df, target)}
        rank_rows = _target_pool_rank_rows(df, target)
        out = {"Target": _target_label(target, df)}
        for family in ("Vehicle-heavy", "Animal-heavy", "Mixed dog"):
            item = family_rows.get(family)
            out[f"{family} mean"] = float(item["Mean AUROC"]) if item else None
        if rank_rows:
            out["Full pool mean"] = next((float(r["Mean AUROC"]) for r in rank_rows if r["Pool"] == "A"), None)
            out["Best pool"] = rank_rows[0]["Pool"]
            out["Best pool mean"] = float(rank_rows[0]["Mean AUROC"])
            out["Worst pool"] = rank_rows[-1]["Pool"]
            out["Worst pool mean"] = float(rank_rows[-1]["Mean AUROC"])
            out["Pool spread"] = float(rank_rows[0]["Mean AUROC"]) - float(rank_rows[-1]["Mean AUROC"])
        rows.append(out)
    return rows


def _effect_repetition_rows(df, targets, include_overall=True):
    target_list = list(targets) if include_overall else [t for t in targets if t != "Overall"]
    rows = []
    effect_order = {label: idx for idx, (label, _comparisons) in enumerate(EFFECT_OVERVIEW_GROUPS)}
    for label, comparisons in EFFECT_OVERVIEW_GROUPS:
        summaries = []
        for target in target_list:
            summary = _comparison_group_summary(df, target, comparisons)
            if summary is not None:
                summaries.append(summary)
        if not summaries:
            continue
        deltas = [float(s["mean"]) for s in summaries]
        signals = [abs(float(s["mean"])) * float(s["support"]) for s in summaries]
        retained_csa = _retained_csa_group_summary(df, comparisons)
        csa_delta = float(retained_csa["mean"]) if retained_csa else None
        csa_signal = (abs(float(retained_csa["mean"])) * float(retained_csa["support"])) if retained_csa else None
        csa_increase = f"{retained_csa['pos']}/{retained_csa['n']}" if retained_csa else "-"
        increased = sum(1 for d in deltas if d > 0)
        rows.append({
            "Intervention": label,
            "AUROC Δ": f"{float(pd.Series(deltas, dtype=float).mean()):.2f} ± {float(pd.Series(deltas, dtype=float).std(ddof=0)):.2f}",
            "Increase AUROC": f"{increased}/{len(deltas)}",
            "AUROC signal": float(pd.Series(signals, dtype=float).mean()),
            "CSA Δ": csa_delta,
            "Increase CSA": csa_increase,
            "CSA signal": csa_signal,
            "_sort_signal": float(pd.Series(signals, dtype=float).mean()),
            "_sort_order": effect_order.get(label, 9999),
        })
    rows.sort(key=lambda r: int(r.get("_sort_order") or 9999))
    return rows


def _render_pool_insights(df, workspace_key="main_experiments"):
    if "cifar10-100" not in set(df["dataset"].dropna().astype(str)):
        st.info("Target-specific pool insights are currently available for CIFAR10+100 runs.")
        return
    target_options = _available_target_options(df)
    if len(target_options) <= 1:
        st.info("No `pairwise_auroc_train_all` target-class metrics found in the current filters.")
        return

    st.caption("Matched comparisons use the current sidebar filters and align method, model, variant, optimizer, hyperparameters, and seed.")
    filter_signature = _large_selected_filter_signature(df)
    source_fingerprint = large_results_source_fingerprint(df)
    source_paths = [str(p) for p in df.get("json_path", pd.Series(dtype=object)).dropna().tolist()]

    pool_insight_scope = st.radio(
        "Pool insight scope",
        options=["Overall", "Selected target"],
        horizontal=True,
        key="large_pool_insights_scope",
    )

    if pool_insight_scope == "Overall":
        overall_table = st.radio(
            "Overall table",
            options=[
                "Intervention repetition",
                "Intervention-specific target table",
                "Target pool-family overview",
                "Intervention pairs",
                "Diversity correlation",
            ],
            horizontal=True,
            key="large_pool_insights_overall_table",
        )

        if overall_table == "Intervention repetition":
            st.markdown("**Intervention repetition across targets**")
            payload, from_cache = _get_or_compute_large_pool_cache(
                workspace_key,
                filter_signature,
                source_fingerprint,
                table_type="overall_intervention_repetition",
                source_paths=source_paths,
                compute_fn=lambda: {
                    "table_rows": _json_safe_records(
                        _format_wide_summary_df(_effect_repetition_rows(df, target_options, include_overall=True)).to_dict("records")
                    )
                },
            )
            _render_cache_status(from_cache)
            repetition_df = pd.DataFrame(payload.get("table_rows") or [])
            if repetition_df.empty:
                st.info("No aggregate intervention repetition data is available for the current filters.")
            else:
                st.caption("Counts are across the overall target plus individual CIFAR-100 targets. Mean/min/max delta are computed from each target's matched-context mean delta.")
                st.dataframe(repetition_df, use_container_width=True, hide_index=True)
        elif overall_table == "Intervention-specific target table":
            selected_effect = st.radio(
                "Intervention",
                options=[label for label, _comparisons in EFFECT_OVERVIEW_GROUPS],
                horizontal=True,
                key="large_pool_insights_overall_effect",
            )
            st.markdown(f"**{selected_effect} target table**")
            st.caption("Sorted by AUROC signal. Retained CSA is computed only on classes shared by the compared pools.")
            effect_lookup = dict(EFFECT_OVERVIEW_GROUPS)
            payload, from_cache = _get_or_compute_large_pool_cache(
                workspace_key,
                filter_signature,
                source_fingerprint,
                table_type="overall_intervention_target_table",
                effect=selected_effect,
                source_paths=source_paths,
                compute_fn=lambda: {
                    "table_rows": _json_safe_records(
                        _format_wide_summary_df(
                            _effect_target_rows(
                                df,
                                target_options,
                                selected_effect,
                                effect_lookup[selected_effect],
                                include_overall=True,
                            )
                        ).to_dict("records")
                    )
                },
            )
            _render_cache_status(from_cache)
            effect_df = pd.DataFrame(payload.get("table_rows") or [])
            if effect_df.empty:
                st.info("No target-level data is available for this intervention under the current filters.")
            else:
                st.dataframe(effect_df, use_container_width=True, hide_index=True)
        elif overall_table == "Target pool-family overview":
            st.markdown("**Target pool-family overview**")
            payload, from_cache = _get_or_compute_large_pool_cache(
                workspace_key,
                filter_signature,
                source_fingerprint,
                table_type="overall_pool_family_overview",
                source_paths=source_paths,
                compute_fn=lambda: {
                    "table_rows": _json_safe_records(
                        _format_wide_summary_df(_wide_pool_family_rows(df, target_options, include_overall=True)).to_dict("records")
                    )
                },
            )
            _render_cache_status(from_cache)
            family_df = pd.DataFrame(payload.get("table_rows") or [])
            if family_df.empty:
                st.info("No pool-family data is available for the current filters.")
            else:
                st.dataframe(family_df, use_container_width=True, hide_index=True)
        elif overall_table == "Intervention pairs":
            _render_intervention_pair_tables(df, "Overall", key_prefix="large_pool_insights_overall_intervention")
        else:
            _render_diversity_correlation_table(df, "Overall", key_prefix="large_pool_insights_overall_diversity")
        return

    st.markdown("**Selected-target drilldown**")
    selected_target = st.selectbox(
        "Target",
        options=target_options,
        key="large_pool_insights_target",
        format_func=lambda t: _target_label(t, df),
    )

    target_table = st.radio(
        "Selected-target table",
        options=["Pool ranking", "Pool-family comparison", "Intervention pairs"],
        horizontal=True,
        key="large_pool_insights_target_table",
    )

    if target_table == "Pool ranking":
        payload, from_cache = _get_or_compute_large_pool_cache(
            workspace_key,
            filter_signature,
            source_fingerprint,
            table_type="selected_target_pool_ranking",
            target=selected_target,
            source_paths=source_paths,
            compute_fn=lambda: {"table_rows": _json_safe_records(_target_pool_rank_rows(df, selected_target))},
        )
        _render_cache_status(from_cache)
        rank_rows = payload.get("table_rows") or []
        if rank_rows:
            best, worst = rank_rows[0], rank_rows[-1]
            c1, c2, c3 = st.columns(3)
            best_mean = _safe_float(best.get("Mean AUROC")) or 0.0
            worst_mean = _safe_float(worst.get("Mean AUROC")) or 0.0
            c1.metric("Best pool", f"{best['Pool']}", f"{best_mean:.2f} AUROC")
            c2.metric("Worst pool", f"{worst['Pool']}", f"{worst_mean:.2f} AUROC")
            c3.metric("Spread", f"{best_mean - worst_mean:.2f} pts")
        st.markdown("**Pool ranking for selected target**")
        st.dataframe(_format_delta_df(rank_rows), use_container_width=True, hide_index=True)
    elif target_table == "Pool-family comparison":
        st.markdown("**Pool-family comparison**")
        payload, from_cache = _get_or_compute_large_pool_cache(
            workspace_key,
            filter_signature,
            source_fingerprint,
            table_type="selected_target_pool_family_comparison",
            target=selected_target,
            source_paths=source_paths,
            compute_fn=lambda: {"table_rows": _json_safe_records(_target_family_comparison_rows(df, selected_target))},
        )
        _render_cache_status(from_cache)
        family_rows = payload.get("table_rows") or []
        st.dataframe(_format_delta_df(family_rows), use_container_width=True, hide_index=True)
    else:
        _render_intervention_pair_tables(df, selected_target, key_prefix="large_pool_insights_target_intervention")


def _render_insights(df, workspace_key="main_experiments"):
    insight_pages = ["Pool insights", "Diversity relationships", "Ranking"]
    selected_insight = st.radio(
        "Insight view",
        options=insight_pages,
        horizontal=True,
        key="large_insight_view",
    )
    if selected_insight == "Pool insights":
        _render_pool_insights(df, workspace_key=workspace_key)
        return
    if selected_insight == "Diversity relationships":
        _render_relationship_models(df, workspace_key=workspace_key)
        return

    st.caption("High-level summaries for the current filter selection.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runs", f"{len(df)}")
    c2.metric("Methods", f"{df['method_display'].nunique()}")
    c3.metric("Pools", f"{df['pool_base'].nunique()}")
    c4.metric("Models", f"{df['model_display'].nunique()}")

    metric_labels = [label for key, label in METRIC_SPECS if key != "wall_time_seconds"]
    selected_metric_label = st.radio("Ranking metric", options=metric_labels, horizontal=True, key="large_insight_metric")
    metric_key = next(key for key, label in METRIC_SPECS if label == selected_metric_label)
    work = df[df[metric_key].notna()].copy()
    if work.empty:
        st.info("No rows available for the selected ranking metric.")
        return

    agg = (
        work.groupby(
            ["method_display", "dataset", "pool_base", "pool_variant", "model_display", "optimizer", "epochs", "batch_size", "cd_lr", "weight_decay", "momentum"],
            dropna=False,
        )[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["display"] = agg.apply(
        lambda r: format_run_cell_mean_std(metric_key, r["mean"], r["std"] if r["count"] > 1 else 0.0, int(r["count"])),
        axis=1,
    )
    ascending = metric_is_lower_better(metric_key)
    agg = agg.sort_values(["mean"], ascending=ascending, kind="mergesort")
    st.markdown(f"**Top runs by {selected_metric_label}** ({metric_direction_word(metric_key)})")
    st.dataframe(
        agg[
            [
                "method_display",
                "dataset",
                "pool_base",
                "pool_variant",
                "model_display",
                "optimizer",
                "epochs",
                "batch_size",
                "cd_lr",
                "weight_decay",
                "momentum",
                "display",
            ]
        ].rename(
            columns={
                "method_display": "Method",
                "dataset": "Dataset",
                "pool_base": "Pool",
                "pool_variant": "Pool variant",
                "model_display": "Model",
                "optimizer": "Optimizer",
                "epochs": "Epochs",
                "batch_size": "BS",
                "cd_lr": "LR",
                "weight_decay": "WD",
                "momentum": "Momentum",
                "display": selected_metric_label,
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    per_pool = (
        work.groupby(["pool_base", "pool_variant"], dropna=False)[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    per_pool["display"] = per_pool.apply(
        lambda r: format_run_cell_mean_std(metric_key, r["mean"], r["std"] if r["count"] > 1 else 0.0, int(r["count"])),
        axis=1,
    )
    per_pool = per_pool.sort_values(
        ["pool_variant", "pool_base"],
        key=lambda s: s.map(lambda v: _dim_sort_key("pool_variant" if s.name == "pool_variant" else "pool_base", v)),
    )
    st.markdown(f"**Pool summary by {selected_metric_label}**")
    st.dataframe(
        per_pool.rename(
            columns={
                "pool_base": "Pool",
                "pool_variant": "Pool variant",
                "display": selected_metric_label,
                "count": "Runs",
            }
        )[["Pool", "Pool variant", selected_metric_label, "Runs"]],
        use_container_width=True,
        hide_index=True,
    )


