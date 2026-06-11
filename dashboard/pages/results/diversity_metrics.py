"""Results page semantic diversity metric lookups and correlations."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))

def bind_context(ctx):
    globals().update(ctx)

def _class_short_label(class_idx):
    label = _class_label_for_dataset("cifar10-100", int(class_idx))
    return str(label).split(" (", 1)[0]


def _pool_class_list(pool):
    return sorted(CIFAR10_100_POOL_CLASSES.get(str(pool).strip().upper(), set()))


def _intervention_pair_specs(kind=None):
    rows = []
    for start_pool, end_pool, effect_label, class_label, comparison in POOL_EFFECT_COMPARISONS:
        before = set(_pool_class_list(start_pool))
        after = set(_pool_class_list(end_pool))
        rows.append(
            {
                "kind": "add",
                "effect": effect_label,
                "start_pool": start_pool,
                "end_pool": end_pool,
                "incoming_classes": sorted(after - before),
                "outgoing_classes": [],
                "reference_classes": sorted(before),
                "changed_label": class_label,
                "comparison": comparison,
            }
        )
    for start_pool, end_pool, swap_label, effect_label, comparison in POOL_SWAP_COMPARISONS:
        before = set(_pool_class_list(start_pool))
        after = set(_pool_class_list(end_pool))
        rows.append(
            {
                "kind": "swap",
                "effect": f"swap {swap_label}",
                "start_pool": start_pool,
                "end_pool": end_pool,
                "incoming_classes": sorted(after - before),
                "outgoing_classes": sorted(before - after),
                "reference_classes": sorted(before & after),
                "changed_label": effect_label,
                "comparison": comparison,
            }
        )
    if kind:
        rows = [r for r in rows if r["kind"] == kind]
    return rows


def _semantic_inter_cache_keys(dataset_key, source_kind, *, run_dir=None, seed=None):
    max_options = [0, 128] if source_kind == "custom" else [0, 128]
    for max_images in max_options:
        base_key = {
            "dataset_key": str(dataset_key),
            "use_train": False,
            "max_images_per_class": int(max_images),
            "batch_size": 32,
            "source_kind": str(source_kind),
            "pairwise_target_samples": int(SEMANTIC_PAIRWISE_TARGET_SAMPLES),
            "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
            "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
        }
        key = dict(base_key)
        if source_kind == "custom":
            key["run_dir"] = str(run_dir)
            key["seed"] = int(seed)
            key["include_unknown_head"] = False
        yield key
        if source_kind == "dino":
            key_with_unknown_flag = dict(base_key)
            key_with_unknown_flag["include_unknown_head"] = False
            yield key_with_unknown_flag
        elif source_kind == "custom":
            key_without_unknown_flag = dict(base_key)
            key_without_unknown_flag["run_dir"] = str(run_dir)
            key_without_unknown_flag["seed"] = int(seed)
            yield key_without_unknown_flag


def _semantic_within_cache_keys(dataset_key="cifar10"):
    for max_images in (0, 128):
        yield {
            "dataset_key": str(dataset_key),
            "use_train": True,
            "max_images_per_class": int(max_images),
            "batch_size": 32,
            "source_kind": "dino",
            "pairwise_target_samples": int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES),
            "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
            "metrics_version": SEMANTIC_WITHIN_CACHE_VERSION,
        }


def _semantic_geometry_cache_keys(dataset_key="cifar10"):
    for use_train in (False, True):
        for max_images in (0, 128):
            yield {
                "dataset_key": str(dataset_key),
                "use_train": bool(use_train),
                "max_images_per_class": int(max_images),
                "batch_size": 32,
                "source_kind": "dino",
                "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
                "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
                "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
                "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
                "margin_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
                "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
            }


def _pair_key(a, b):
    aa, bb = int(a), int(b)
    return tuple(sorted((aa, bb)))


def _pair_metric_lookup_from_rows(pair_rows, value_col):
    grouped = defaultdict(list)
    for row in pair_rows or []:
        a = _safe_int(row.get("class_index"))
        b = _safe_int(row.get("other_class_index"))
        if a is None or b is None or a == b:
            continue
        val = _safe_float(row.get(value_col))
        if val is None or pd.isna(val):
            continue
        grouped[_pair_key(a, b)].append(float(val))
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in grouped.items() if v}


def _class_metric_lookup_from_rows(rows, metric_key):
    grouped = defaultdict(list)
    for row in rows or []:
        cls = _safe_int(row.get("class_index"))
        if cls is None:
            continue
        if str(row.get("metric_key") or "") != str(metric_key):
            continue
        val = _safe_float(row.get("value_mean"))
        if val is None or pd.isna(val):
            continue
        grouped[int(cls)].append(float(val))
    return {k: float(pd.Series(v, dtype=float).mean()) for k, v in grouped.items() if v}


def _dino_cifar10_pair_metric_lookup(value_col):
    for key in _semantic_inter_cache_keys("cifar10", "dino"):
        cached = load_class_similarity_cache("semantic_inter", key)
        if cached is not None:
            return _pair_metric_lookup_from_rows(cached.get("pair_rows") or [], value_col)
    return {}


def _dino_cifar10_within_metric_lookup(metric_key):
    spec = next((v for v in WITHIN_CLASS_DINO_METRICS.values() if str(v.get("metric_key")) == str(metric_key)), {})
    if str(spec.get("cache_kind") or "") == "semantic_geometry":
        for key in _semantic_geometry_cache_keys("cifar10"):
            cached = load_class_similarity_cache("semantic_geometry", key)
            if cached is not None:
                return _class_metric_lookup_from_rows((cached.get("class_rows") or []), metric_key)
        cache_dir = CUSTOM_DIVERSITY_RESULT_ROOT / "class_similarity_cache" / "dino" / "semantic_geometry"
        for path in sorted(cache_dir.glob("*.json")) if cache_dir.is_dir() else []:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows = (payload or {}).get("class_rows") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                continue
            matching = [
                row
                for row in rows
                if str(row.get("dataset") or "") == "cifar10"
                and str(row.get("source_kind") or "") == "dino"
            ]
            if matching:
                return _class_metric_lookup_from_rows(matching, metric_key)
        return {}
    for key in _semantic_within_cache_keys("cifar10"):
        cached = load_class_similarity_cache("semantic_within", key)
        if cached is not None:
            return _class_metric_lookup_from_rows(cached, metric_key)
    cache_dir = CUSTOM_DIVERSITY_RESULT_ROOT / "class_similarity_cache" / "dino" / "semantic_within"
    for path in sorted(cache_dir.glob("*.json")) if cache_dir.is_dir() else []:
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        matching = [
            row
            for row in rows
            if str(row.get("dataset") or "") == "cifar10"
            and str(row.get("source_kind") or "") == "dino"
        ]
        if matching:
            return _class_metric_lookup_from_rows(matching, metric_key)
    return {}


def _basic_custom_metric_lookups(model_key, value_col, dataset_key="cifar10"):
    lookups = []
    for run in discover_custom_model_runs(CUSTOM_DIVERSITY_RESULT_ROOT):
        if str(run.get("dataset")) != "cifar10+cifar100":
            continue
        if str(run.get("method")).strip().lower() not in {"none", "basic", "originals"}:
            continue
        run_model = _canonical_model_name(run.get("model"))
        if model_key != "__all__" and run_model != _canonical_model_name(model_key):
            continue
        for seed in run.get("seeds", []) or []:
            for key in _semantic_inter_cache_keys(dataset_key, "custom", run_dir=run.get("run_dir"), seed=int(seed)):
                cached = load_class_similarity_cache("semantic_inter", key)
                if cached is None:
                    continue
                lookup = _pair_metric_lookup_from_rows(cached.get("pair_rows") or [], value_col)
                if lookup:
                    lookups.append(lookup)
                break
    return lookups


def _basic_custom_model_options():
    models = []
    for run in discover_custom_model_runs(CUSTOM_DIVERSITY_RESULT_ROOT):
        if str(run.get("dataset")) != "cifar10+cifar100":
            continue
        if str(run.get("method")).strip().lower() not in {"none", "basic", "originals"}:
            continue
        model = _canonical_model_name(run.get("model"))
        if model and model not in models:
            models.append(model)
    return sorted(models, key=_model_display_sort_key)


def _pool_pairwise_metric(pool, intra_metric):
    spec = INTRA_POOL_DINO_METRICS[intra_metric]
    lookup = _dino_cifar10_pair_metric_lookup(spec["score_col"])
    classes = _pool_class_list(pool)
    vals = []
    for idx, a in enumerate(classes):
        for b in classes[idx + 1 :]:
            val = lookup.get(_pair_key(a, b))
            if val is not None:
                vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _pool_within_class_metric(pool, within_metric):
    spec = WITHIN_CLASS_DINO_METRICS[within_metric]
    lookup = _dino_cifar10_within_metric_lookup(spec["metric_key"])
    vals = []
    for cls in _pool_class_list(pool):
        val = lookup.get(int(cls))
        if val is not None:
            vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _pool_within_class_metric_average(pool, within_metric):
    spec = WITHIN_CLASS_DINO_METRICS[within_metric]
    lookup = _dino_cifar10_within_metric_lookup(spec["metric_key"])
    vals = []
    for cls in _pool_class_list(pool):
        val = lookup.get(int(cls))
        if val is not None:
            vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _nearest_basic_inter_metric(incoming_classes, reference_classes, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    incoming = [int(x) for x in incoming_classes or []]
    refs = [int(x) for x in reference_classes or []]
    if not incoming or not refs:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"]):
        candidates = []
        for inc in incoming:
            for ref in refs:
                val = lookup.get(_pair_key(inc, ref))
                if val is not None:
                    candidates.append(float(val))
        if candidates:
            if bool(spec["lower_is_closer"]):
                run_vals.append(min(candidates))
            else:
                run_vals.append(max(candidates))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _average_basic_inter_metric(incoming_classes, reference_classes, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    incoming = [int(x) for x in incoming_classes or []]
    refs = [int(x) for x in reference_classes or []]
    if not incoming or not refs:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"]):
        candidates = []
        for inc in incoming:
            for ref in refs:
                val = lookup.get(_pair_key(inc, ref))
                if val is not None:
                    candidates.append(float(val))
        if candidates:
            run_vals.append(float(pd.Series(candidates, dtype=float).mean()))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _pool_target_inter_metric(pool, target, *, model_key, inter_metric):
    target_idx = _safe_int(target)
    if target_idx is None:
        return None
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    pool_classes = _pool_class_list(pool)
    if not pool_classes:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"], dataset_key="cifar10-to-cifar100"):
        candidates = []
        for cls in pool_classes:
            val = lookup.get(_pair_key(cls, target_idx))
            if val is not None:
                candidates.append(float(val))
        if candidates:
            run_vals.append(min(candidates) if bool(spec["lower_is_closer"]) else max(candidates))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _pool_target_pool_average_metric(pool, target, *, model_key, inter_metric):
    target_idx = _safe_int(target)
    if target_idx is None:
        return None
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    pool_classes = _pool_class_list(pool)
    if not pool_classes:
        return None
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"], dataset_key="cifar10-to-cifar100"):
        candidates = []
        for cls in pool_classes:
            val = lookup.get(_pair_key(cls, target_idx))
            if val is not None:
                candidates.append(float(val))
        if candidates:
            run_vals.append(float(pd.Series(candidates, dtype=float).mean()))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _pool_unknown_target_average_metric(pool, target, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    pool_classes = _pool_class_list(pool)
    if not pool_classes:
        return None
    target_idx = _safe_int(target)
    run_vals = []
    for lookup in _basic_custom_metric_lookups(model_key, spec["score_col"], dataset_key="cifar10-to-cifar100"):
        if target == "Overall":
            target_ids = sorted({int(b) for _a, b in lookup if int(b) >= 10})
        elif target_idx is not None:
            target_ids = [int(target_idx)]
        else:
            target_ids = []
        candidates = []
        for cls in pool_classes:
            for tgt in target_ids:
                val = lookup.get(_pair_key(cls, tgt))
                if val is not None:
                    candidates.append(float(val))
        if candidates:
            run_vals.append(float(pd.Series(candidates, dtype=float).mean()))
    return float(pd.Series(run_vals, dtype=float).mean()) if run_vals else None


def _known_unknown_similarity_delta(start_pool, end_pool, target, *, model_key, inter_metric):
    spec = INTER_CLASS_DIVERSITY_METRICS[inter_metric]
    before = _pool_unknown_target_average_metric(start_pool, target, model_key=model_key, inter_metric=inter_metric)
    after = _pool_unknown_target_average_metric(end_pool, target, model_key=model_key, inter_metric=inter_metric)
    if before is None or after is None or pd.isna(before) or pd.isna(after):
        return None
    if bool(spec["lower_is_closer"]):
        return float(before) - float(after)
    return float(after) - float(before)


def _pool_intervention_pair_rows_for_target(df, target, specs, *, diversity_target, model_key, inter_metric, within_metric):
    values = _target_pool_values(df, target)
    rows = []
    known_unknown_col = "Known-unknown diversity delta"
    added_known_col = "Added-vs-known average"
    within_delta_col = "Within-known intra-class average delta"
    for spec in specs:
        start_pool = spec["start_pool"]
        end_pool = spec["end_pool"]
        start_contexts = {ctx for pool, ctx in values if pool == start_pool}
        end_contexts = {ctx for pool, ctx in values if pool == end_pool}
        contexts = sorted(start_contexts & end_contexts)
        deltas = [values[(end_pool, ctx)] - values[(start_pool, ctx)] for ctx in contexts]
        summary = _summarize_deltas(deltas)
        if not summary:
            continue
        retained = _retained_csa_group_summary(df, [(start_pool, end_pool)])
        before_within_total = _pool_within_class_metric_average(start_pool, within_metric)
        after_within_total = _pool_within_class_metric_average(end_pool, within_metric)
        within_delta = (
            float(after_within_total) - float(before_within_total)
            if before_within_total is not None and after_within_total is not None
            else None
        )
        rows.append(
            {
                "Intervention pair": f"{start_pool} -> {end_pool}",
                "Comparison": spec["comparison"],
                known_unknown_col: _known_unknown_similarity_delta(
                    start_pool,
                    end_pool,
                    diversity_target,
                    model_key=model_key,
                    inter_metric=inter_metric,
                ),
                added_known_col: _average_basic_inter_metric(
                    spec.get("incoming_classes") or [],
                    spec.get("reference_classes") or [],
                    model_key=model_key,
                    inter_metric=inter_metric,
                ),
                within_delta_col: within_delta,
                "AUROC delta": summary["mean"],
                "AUROC support": _summary_support_label(summary),
                "AUROC signal": _effect_strength_label(summary),
                "Retained CSA delta": retained["mean"] if retained else None,
                "Retained CSA support": _summary_support_label(retained),
                "Retained CSA signal": _effect_strength_label(retained),
                "_support_ratio": summary["support"],
                "_auroc_signal": abs(float(summary["mean"])) * float(summary["support"]),
                "_retained_csa_support_ratio": retained["support"] if retained else None,
                "_retained_csa_signal": (
                    abs(float(retained["mean"])) * float(retained["support"])
                    if retained
                    else None
                ),
            }
        )
    return rows


def _format_intervention_pair_df(rows):
    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    numeric_cols = [
        "AUROC delta",
        "Retained CSA delta",
    ]
    numeric_cols.extend(
        c
        for c in df_out.columns
        if c
        in {
            "Known-unknown diversity delta",
            "Added-vs-known average",
            "Within-known intra-class average delta",
        }
    )
    for col in numeric_cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].map(_format_optional_float)
    return df_out.drop(columns=[c for c in df_out.columns if c.startswith("_")], errors="ignore")


def _intervention_pair_correlation_df(rows):
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    metric_cols = {}
    for col in raw.columns:
        if (
            col
            in {
                "Known-unknown diversity delta",
                "Added-vs-known average",
                "Within-known intra-class average delta",
            }
        ):
            metric_cols[col] = col
    outcome_cols = {
        "AUROC delta": "AUROC delta",
        "Retained CSA delta": "CSA retained delta",
    }
    corr_rows = []
    for metric_col, metric_label in metric_cols.items():
        if metric_col not in raw.columns:
            continue
        for outcome_col, outcome_label in outcome_cols.items():
            if outcome_col not in raw.columns:
                continue
            pair_df = raw[[metric_col, outcome_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 3 or pair_df[metric_col].nunique() < 2 or pair_df[outcome_col].nunique() < 2:
                continue
            pearson = pair_df[metric_col].corr(pair_df[outcome_col], method="pearson")
            spearman = pair_df[metric_col].corr(pair_df[outcome_col], method="spearman")
            corr_rows.append(
                {
                    "Diversity metric": metric_label,
                    "Outcome": outcome_label,
                    "Pairs": len(pair_df),
                    "Pearson r": pearson,
                    "Spearman rho": spearman,
                    "Read": _correlation_strength_label(spearman),
                }
            )
    out = pd.DataFrame(corr_rows)
    if out.empty:
        return out
    out["Pearson r"] = out["Pearson r"].map(_format_optional_float)
    out["Spearman rho"] = out["Spearman rho"].map(_format_optional_float)
    return out


def _config_diversity_correlation_df(df, target, *, model_key, inter_metric, intra_metric, within_metric):
    rows = []
    within_inter_col = INTRA_POOL_DINO_METRICS[intra_metric]["column"]
    within_intra_col = WITHIN_CLASS_DINO_METRICS[within_metric]["column"]
    known_unknown_nearest_col = f"Known-unknown inter-class nearest {INTER_CLASS_DIVERSITY_METRICS[inter_metric]['column']}"
    known_unknown_pool_col = f"Known-unknown pool-average {INTER_CLASS_DIVERSITY_METRICS[inter_metric]['column']}"
    unknown_targets = [t for t in _available_target_options(df) if t != "Overall"]
    known_unknown_cache = {}

    def _known_unknown_value(pool, metric_name, metric_fn):
        cache_key = (str(pool), str(target), str(metric_name), str(model_key), str(inter_metric))
        if cache_key in known_unknown_cache:
            return known_unknown_cache[cache_key]
        if target != "Overall":
            out = metric_fn(pool, target, model_key=model_key, inter_metric=inter_metric)
        else:
            vals = [
                metric_fn(pool, unknown_target, model_key=model_key, inter_metric=inter_metric)
                for unknown_target in unknown_targets
            ]
            vals = [float(v) for v in vals if v is not None and not pd.isna(v)]
            out = float(pd.Series(vals, dtype=float).mean()) if vals else None
        known_unknown_cache[cache_key] = out
        return out

    for _, row in df.iterrows():
        pool = str(row.get("pool_base") or "").strip().upper()
        if pool not in CIFAR10_100_POOL_CLASSES:
            continue
        auroc = _target_auroc_value(row, target)
        csa = _safe_float(row.get("cs_accuracy"))
        item = {
            "Pool": pool,
            "Pool variant": row.get("pool_variant"),
            "Method": row.get("method_display"),
            "Model": row.get("model_display"),
            "Seed": row.get("seed"),
            within_inter_col: _pool_pairwise_metric(pool, intra_metric),
            within_intra_col: _pool_within_class_metric(pool, within_metric),
            known_unknown_nearest_col: _known_unknown_value(pool, "nearest", _pool_target_inter_metric),
            known_unknown_pool_col: _known_unknown_value(pool, "pool_average", _pool_target_pool_average_metric),
            "AUROC": None if auroc is None or pd.isna(auroc) else float(auroc) * 100.0,
            "CSA": csa,
        }
        rows.append(item)
    data = pd.DataFrame(rows)
    if data.empty:
        return pd.DataFrame(), data

    metric_cols = [
        within_inter_col,
        within_intra_col,
        known_unknown_nearest_col,
        known_unknown_pool_col,
    ]
    outcome_cols = ["AUROC", "CSA"]
    corr_rows = []
    for metric_col in metric_cols:
        for outcome_col in outcome_cols:
            if metric_col not in data.columns or outcome_col not in data.columns:
                continue
            pair_df = data[[metric_col, outcome_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 3 or pair_df[metric_col].nunique() < 2 or pair_df[outcome_col].nunique() < 2:
                continue
            pearson = pair_df[metric_col].corr(pair_df[outcome_col], method="pearson")
            spearman = pair_df[metric_col].corr(pair_df[outcome_col], method="spearman")
            corr_rows.append(
                {
                    "Diversity metric": metric_col,
                    "Outcome": outcome_col,
                    "Rows": len(pair_df),
                    "Pearson r": _format_optional_float(pearson),
                    "Spearman rho": _format_optional_float(spearman),
                    "Read": _correlation_strength_label(spearman),
                }
            )
    return pd.DataFrame(corr_rows), data


def _render_diversity_metric_controls(key_prefix):
    model_options = ["__all__"] + _basic_custom_model_options()
    model_labels = {"__all__": "All Basic custom models"}
    model_labels.update({m: _display_model(m) for m in model_options if m != "__all__"})
    control_cols = st.columns(4)
    with control_cols[0]:
        model_key = st.radio(
            "Inter-class custom model",
            options=model_options,
            key=f"{key_prefix}_inter_model",
            format_func=lambda x: model_labels.get(x, str(x)),
            horizontal=True,
        )
    with control_cols[1]:
        inter_metric = st.radio(
            "Inter-class metric",
            options=list(INTER_CLASS_DIVERSITY_METRICS.keys()),
            key=f"{key_prefix}_inter_metric",
            horizontal=True,
        )
    with control_cols[2]:
        intra_metric = st.radio(
            "Within-known inter-class DINO metric",
            options=list(INTRA_POOL_DINO_METRICS.keys()),
            key=f"{key_prefix}_intra_metric",
            horizontal=True,
        )
    with control_cols[3]:
        within_metric = st.radio(
            "Within-known intra-class/pool DINO metric",
            options=list(WITHIN_CLASS_DINO_METRICS.keys()),
            key=f"{key_prefix}_within_metric",
            horizontal=True,
        )
    return model_key, inter_metric, intra_metric, within_metric


def _render_intervention_pair_metric_controls(df, target, key_prefix):
    target_options = _available_target_options(df)
    default_target = target if target in target_options else "Overall"
    model_options = ["__all__"] + _basic_custom_model_options()
    model_labels = {"__all__": "All Basic custom models"}
    model_labels.update({m: _display_model(m) for m in model_options if m != "__all__"})
    control_cols = st.columns(4)
    with control_cols[0]:
        diversity_target = st.selectbox(
            "Known-unknown target",
            options=target_options,
            index=target_options.index(default_target) if default_target in target_options else 0,
            key=f"{key_prefix}_diversity_target",
            format_func=lambda t: _target_label(t, df),
        )
    with control_cols[1]:
        model_key = st.radio(
            "Custom embedding model",
            options=model_options,
            key=f"{key_prefix}_inter_model",
            format_func=lambda x: model_labels.get(x, str(x)),
            horizontal=True,
        )
    with control_cols[2]:
        inter_metric = st.radio(
            "Inter-class metric",
            options=list(INTER_CLASS_DIVERSITY_METRICS.keys()),
            key=f"{key_prefix}_inter_metric",
            horizontal=True,
        )
    with control_cols[3]:
        within_metric = st.radio(
            "Within-class DINO metric",
            options=list(WITHIN_CLASS_DINO_METRICS.keys()),
            key=f"{key_prefix}_within_metric",
            horizontal=True,
        )
    return diversity_target, model_key, inter_metric, within_metric


def _render_diversity_correlation_table(df, target, key_prefix):
    model_key, inter_metric, intra_metric, within_metric = _render_diversity_metric_controls(key_prefix)
    corr_table, data = _config_diversity_correlation_df(
        df,
        target,
        model_key=model_key,
        inter_metric=inter_metric,
        intra_metric=intra_metric,
        within_metric=within_metric,
    )
    st.markdown("**Diversity/outcome correlation**")
    st.caption(
        "Computed across all visible experiment configs, not only intervention pairs. "
        "Outcomes are AUROC and CSA levels for each row."
    )
    if corr_table.empty:
        st.info("Not enough complete config rows to compute diversity/outcome correlations.")
    else:
        st.dataframe(corr_table, use_container_width=True, hide_index=True)
    st.markdown("#### Config rows used")
    if data.empty:
        st.info("No config rows matched the current filters.")
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)


def _render_intervention_pair_tables(df, target, key_prefix):
    diversity_target, model_key, inter_metric, within_metric = _render_intervention_pair_metric_controls(df, target, key_prefix)
    st.caption(
        "Known-unknown diversity delta is normalized so positive means the after pool is more similar to the selected unknown target. "
        "Added-vs-known average is the average custom inter-class score from incoming classes to before-pool classes. "
        "Within-known intra-class average delta is the after-pool class-average score minus the before-pool class-average score."
    )

    st.markdown("**Intervention pairs**")
    for effect_label, _comparisons in EFFECT_OVERVIEW_GROUPS:
        specs = [s for s in _intervention_pair_specs() if s["effect"] == effect_label]
        if not specs:
            continue
        rows = _pool_intervention_pair_rows_for_target(
            df,
            target,
            specs,
            diversity_target=diversity_target,
            model_key=model_key,
            inter_metric=inter_metric,
            within_metric=within_metric,
        )
        st.markdown(f"#### {effect_label}")
        table = _format_intervention_pair_df(rows)
        if table.empty:
            st.info("No matched intervention-pair rows are available for the current filters.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)


