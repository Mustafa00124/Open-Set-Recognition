"""Results page ranking and pool intervention insights."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))

import numpy as np
from functools import lru_cache
from dataloading.imagenet_manifest import IMAGENET_KNOWN_CLASSES, IMAGENET_POOL_CLASSES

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


INSIGHT_DATASET_MODES = [
    ("cifar", "CIFAR", ("cifar10-100", "cifar10+cifar100")),
    ("mnist", "MNIST", ("mnist-emnist", "mnist+emnist")),
    ("imagenet", "ImageNet", ("imagenet",)),
]
INSIGHT_DISTANCE_METRICS = {
    "Centroid Euclidean": {"score_col": "euclidean_distance", "lower_is_closer": True},
    "Centroid angular": {"score_col": "angular_distance", "lower_is_closer": True},
}
INSIGHT_SIDE_METRICS = {
    "Neighborhood density k10": "neighborhood_density_k10",
    "Neighborhood share k10": "neighborhood_neighbor_share_k10",
    "Neighborhood purity k10": "neighborhood_purity_k10",
    "Class margin k10": "class_margin_other_minus_same_k10",
}
INSIGHT_MODEL_FILTER = "SimpleCNN"


def _insight_dataset_key(mode_key):
    if mode_key == "cifar":
        return "cifar10-100"
    if mode_key == "mnist":
        return "mnist-emnist"
    if mode_key == "imagenet":
        return "imagenet"
    return str(mode_key)


def _insight_known_dataset_key(mode_key):
    if mode_key == "cifar":
        return "cifar10"
    if mode_key == "mnist":
        return "mnist"
    return _insight_dataset_key(mode_key)


def _insight_known_unknown_dataset_key(mode_key):
    if mode_key == "cifar":
        return "cifar10-to-cifar100"
    if mode_key == "mnist":
        return "mnist-to-emnist"
    return _insight_dataset_key(mode_key)


def _insight_dataset_aliases(mode_key):
    for key, _label, aliases in INSIGHT_DATASET_MODES:
        if key == mode_key:
            return {str(x).lower() for x in aliases}
    return {str(mode_key).lower()}


def _available_insight_modes(df):
    present = {str(x).lower() for x in df.get("dataset", pd.Series(dtype=object)).dropna().unique().tolist()}
    out = []
    for key, label, aliases in INSIGHT_DATASET_MODES:
        if present & {str(x).lower() for x in aliases}:
            out.append((key, label))
    return out or [(key, label) for key, label, _aliases in INSIGHT_DATASET_MODES]


def _filter_insight_dataset(df, mode_key):
    aliases = _insight_dataset_aliases(mode_key)
    if "dataset" not in df.columns:
        return df.iloc[0:0].copy()
    return df[df["dataset"].astype(str).str.lower().isin(aliases)].copy()


def _parse_known_classes(value):
    if isinstance(value, (list, tuple, set)):
        raw = value
    else:
        raw = str(value or "").replace(";", ",").split(",")
    out = []
    for item in raw:
        val = _safe_int(str(item).strip())
        if val is not None:
            out.append(int(val))
    return sorted(set(out))


def _known_classes_for_row(row, mode_key):
    pool = str(row.get("pool_base") or "").strip().upper()
    if mode_key == "cifar" and pool in CIFAR10_100_POOL_CLASSES:
        return sorted(CIFAR10_100_POOL_CLASSES[pool])
    if mode_key == "imagenet":
        return [int(c) for c in IMAGENET_POOL_CLASSES.get(pool, IMAGENET_KNOWN_CLASSES)]
    return _parse_known_classes(row.get("known_classes"))


def _insight_model_key_for_row(row):
    display = str(row.get("model_display") or "").strip()
    if display:
        return MODEL_DISPLAY_TO_CANONICAL.get(display, display)
    return _canonical_model_name(row.get("model"))


def _class_label_for_insight(mode_key, class_idx):
    dataset = _insight_dataset_key(mode_key)
    try:
        return _class_label_for_dataset(dataset, int(class_idx))
    except Exception:
        return str(class_idx)


def _target_label_for_insight(target, df, mode_key):
    if target == "Overall":
        return "Overall unknown set"
    try:
        return _auroc_option_label(target, sorted(df["dataset"].dropna().astype(str).unique().tolist()))
    except Exception:
        return _class_label_for_insight(mode_key, target)


def _pct_metric(value):
    val = _safe_float(value)
    if val is None or pd.isna(val):
        return None
    return float(val) * 100.0 if abs(float(val)) <= 1.5 else float(val)


def _row_auroc_value(row, target):
    if target == "Overall":
        return _pct_metric(row.get("auroc"))
    return _pct_metric(_target_auroc_value(row, target))


def _row_csa_value(row):
    return _pct_metric(row.get("cs_accuracy"))


def _custom_source_kind_for_embedding(embedding_kind):
    return "custom_ssl" if str(embedding_kind) == "custom_ssl" else "custom"


@lru_cache(maxsize=64)
def _custom_embedding_runs_for_mode(mode_key, embedding_kind, model_key=INSIGHT_MODEL_FILTER):
    aliases = _insight_dataset_aliases(mode_key)
    wanted_kind = str(embedding_kind)
    rows = []
    for run in discover_custom_model_runs(CUSTOM_DIVERSITY_RESULT_ROOT):
        if str(run.get("dataset") or "").lower() not in aliases:
            continue
        if str(run.get("embedding_kind") or "custom_discriminative") != wanted_kind:
            continue
        run_model = _canonical_model_name(run.get("model"))
        wanted_model = _canonical_model_name(model_key)
        if model_key and run_model != wanted_model and not str(run_model).startswith(str(wanted_model)):
            continue
        rows.append(run)
    return tuple(rows)


def _custom_cache_key_candidates(task_kind, dataset_key, run, seed, embedding_kind):
    source_kind = _custom_source_kind_for_embedding(embedding_kind)
    max_options = (0, 128)
    use_train_options = (False, True)
    for max_images in max_options:
        for use_train in use_train_options:
            base = {
                "dataset_key": str(dataset_key),
                "use_train": bool(use_train),
                "max_images_per_class": int(max_images),
                "batch_size": 32,
                "source_kind": source_kind,
                "run_dir": str(run.get("run_dir")),
                "seed": int(seed),
            }
            if task_kind == "semantic_inter":
                key = {
                    **base,
                    "pairwise_target_samples": int(SEMANTIC_PAIRWISE_TARGET_SAMPLES),
                    "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
                    "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
                    "include_unknown_head": False,
                }
                yield key
                if str(dataset_key) == "cifar10-to-cifar100":
                    with_head = dict(key)
                    with_head["include_unknown_head"] = True
                    yield with_head
            elif task_kind == "semantic_geometry":
                yield {
                    **base,
                    "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
                    "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
                    "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
                    "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
                    "margin_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
                    "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
                }


def _load_first_custom_cache(task_kind, dataset_key, run, seed, embedding_kind):
    for key in _custom_cache_key_candidates(task_kind, dataset_key, run, seed, embedding_kind):
        cached = load_class_similarity_cache(task_kind, key)
        if cached is not None:
            return cached
    return None


@lru_cache(maxsize=64)
def _custom_pair_lookups(mode_key, embedding_kind, value_col, model_key=INSIGHT_MODEL_FILTER):
    lookups = []
    dataset_keys = [_insight_known_dataset_key(mode_key), _insight_known_unknown_dataset_key(mode_key)]
    for dataset_key in dict.fromkeys(dataset_keys):
        for run in _custom_embedding_runs_for_mode(mode_key, embedding_kind, model_key):
            for seed in run.get("seeds", []) or []:
                cached = _load_first_custom_cache("semantic_inter", dataset_key, run, seed, embedding_kind)
                if cached is None:
                    continue
                lookup = _pair_metric_lookup_from_rows(cached.get("pair_rows") or [], value_col)
                if lookup:
                    lookups.append((dataset_key, lookup))
    return tuple(lookups)


def _lookup_value_from_runs(lookups, dataset_key, a, b):
    vals = []
    for key, lookup in lookups:
        if str(key) != str(dataset_key):
            continue
        val = lookup.get(_pair_key(a, b))
        if val is not None and not pd.isna(val):
            vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _pool_pairwise_similarity(classes, lookups, dataset_key):
    vals = []
    classes = [int(c) for c in classes]
    for idx, a in enumerate(classes):
        for b in classes[idx + 1 :]:
            val = _lookup_value_from_runs(lookups, dataset_key, a, b)
            if val is not None:
                vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _available_unknown_targets_from_lookup(mode_key, lookups):
    dataset_key = _insight_known_unknown_dataset_key(mode_key)
    targets = set()
    for key, lookup in lookups:
        if str(key) != str(dataset_key):
            continue
        for a, b in lookup:
            if int(a) >= 10:
                targets.add(int(a))
            if int(b) >= 10:
                targets.add(int(b))
    return sorted(targets)


def _pool_unknown_similarity(classes, target, mode_key, lookups, target_ids=None):
    dataset_key = _insight_known_unknown_dataset_key(mode_key)
    classes = [int(c) for c in classes]
    if target == "Overall":
        targets = list(target_ids) if target_ids is not None else _available_unknown_targets_from_lookup(mode_key, lookups)
    else:
        t = _safe_int(target)
        targets = [int(t)] if t is not None else []
    vals = []
    for cls in classes:
        for target_idx in targets:
            val = _lookup_value_from_runs(lookups, dataset_key, cls, target_idx)
            if val is not None:
                vals.append(float(val))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


@lru_cache(maxsize=128)
def _custom_geometry_class_lookups(mode_key, embedding_kind, metric_key, model_key=INSIGHT_MODEL_FILTER):
    dataset_keys = [_insight_known_dataset_key(mode_key), _insight_known_unknown_dataset_key(mode_key)]
    lookups = []
    for dataset_key in dict.fromkeys(dataset_keys):
        for run in _custom_embedding_runs_for_mode(mode_key, embedding_kind, model_key):
            for seed in run.get("seeds", []) or []:
                cached = _load_first_custom_cache("semantic_geometry", dataset_key, run, seed, embedding_kind)
                if cached is None:
                    continue
                rows = cached.get("class_rows") if isinstance(cached, dict) else cached
                lookup = _class_metric_lookup_from_rows(rows or [], metric_key)
                if lookup:
                    lookups.append((dataset_key, lookup))
    return tuple(lookups)


def _pool_class_metric(classes, lookups, dataset_key):
    vals = []
    for cls in classes:
        cls_vals = [float(lookup[int(cls)]) for key, lookup in lookups if str(key) == str(dataset_key) and int(cls) in lookup]
        if cls_vals:
            vals.append(float(pd.Series(cls_vals, dtype=float).mean()))
    return float(pd.Series(vals, dtype=float).mean()) if vals else None


def _insight_source_paths(df):
    return [str(p) for p in df.get("json_path", pd.Series(dtype=object)).dropna().tolist()]


def _insight_base_rows(df, mode_key, metric_label, target):
    metric_spec = INSIGHT_DISTANCE_METRICS[metric_label]
    target_lookups = _custom_pair_lookups(mode_key, "custom_discriminative", metric_spec["score_col"])
    overall_unknown_targets = _available_unknown_targets_from_lookup(mode_key, target_lookups) if target == "Overall" else None
    known_dataset = _insight_known_dataset_key(mode_key)
    rows = []
    within_cache = {}
    unknown_cache = {}
    class_metric_cache = {}
    for _, row in df.iterrows():
        classes = _known_classes_for_row(row, mode_key)
        if len(classes) < 2:
            continue
        model_key = _insight_model_key_for_row(row)
        discr_lookups = _custom_pair_lookups(mode_key, "custom_discriminative", metric_spec["score_col"], model_key)
        ssl_geometry = {
            label: _custom_geometry_class_lookups(mode_key, "custom_ssl", metric_key, model_key)
            for label, metric_key in INSIGHT_SIDE_METRICS.items()
        }
        disc_geometry = {
            "Discriminative " + label: _custom_geometry_class_lookups(
                mode_key,
                "custom_discriminative",
                metric_key,
                model_key,
            )
            for label, metric_key in {"Neighborhood density k10": "neighborhood_density_k10"}.items()
        }
        class_key = tuple(int(c) for c in classes)
        within_key = (model_key, class_key)
        if within_key not in within_cache:
            within_cache[within_key] = _pool_pairwise_similarity(class_key, discr_lookups, known_dataset)
        unknown_key = (model_key, class_key, str(target))
        if unknown_key not in unknown_cache:
            unknown_cache[unknown_key] = _pool_unknown_similarity(
                class_key,
                target,
                mode_key,
                discr_lookups,
                target_ids=overall_unknown_targets,
            )
        pool = str(row.get("pool_base") or "").strip().upper()
        item = {
            "Dataset": DATASET_DISPLAY_NAMES.get(str(row.get("dataset")), str(row.get("dataset"))),
            "Pool": pool,
            "Variant": row.get("pool_variant"),
            "Method": row.get("method_display"),
            "Model": row.get("model_display"),
            "Seed": row.get("seed"),
            "Known classes": ", ".join(str(c) for c in classes),
            "Within-known similarity": within_cache[within_key],
            "Known-unknown similarity": unknown_cache[unknown_key],
            "AUROC": _row_auroc_value(row, target),
            "CSA": _row_csa_value(row),
        }
        for label, lookups in ssl_geometry.items():
            cache_key = (model_key, class_key, f"SSL {label}")
            if cache_key not in class_metric_cache:
                class_metric_cache[cache_key] = _pool_class_metric(class_key, lookups, known_dataset)
            item[f"SSL {label}"] = class_metric_cache[cache_key]
        for label, lookups in disc_geometry.items():
            cache_key = (model_key, class_key, label)
            if cache_key not in class_metric_cache:
                class_metric_cache[cache_key] = _pool_class_metric(class_key, lookups, known_dataset)
            item[label] = class_metric_cache[cache_key]
        rows.append(item)
    return rows


def _insight_cache_payload(df, mode_key, metric_label, target):
    return {
        "rows": _json_safe_records(_insight_base_rows(df, mode_key, metric_label, target)),
    }


def _insight_cached_payload(df, workspace_key, mode_key, section, metric_label, target, force_refresh):
    filter_signature = _large_selected_filter_signature(df)
    source_fingerprint = large_results_source_fingerprint(df)
    params = {
        "mode": mode_key,
        "section": section,
        "metric": metric_label,
        "embedding": "SimpleCNN custom discriminative",
        "target": target,
    }
    return _get_or_compute_large_pool_cache(
        workspace_key,
        filter_signature,
        source_fingerprint,
        table_type="clean_insights",
        target=target,
        effect=section,
        params=params,
        source_paths=_insight_source_paths(df),
        force_recompute=force_refresh,
        compute_fn=lambda: _insight_cache_payload(df, mode_key, metric_label, target),
    )


def _numeric_df(rows):
    out = pd.DataFrame(rows or [])
    for col in out.columns:
        if col not in {"Dataset", "Pool", "Variant", "Method", "Model", "Known classes"}:
            out[col] = pd.to_numeric(out[col], errors="ignore")
    return out


def _support_label(group):
    seeds = group["Seed"].dropna().astype(str).nunique() if "Seed" in group.columns else 0
    models = group["Model"].dropna().astype(str).nunique() if "Model" in group.columns else 0
    return f"{seeds}/3 seeds, {models}/3 models, {len(group)} runs"


def _summary_table(data, metric_cols):
    if data.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["Pool", "Variant", "Method"]
    for keys, group in data.groupby(group_cols, dropna=False):
        item = dict(zip(group_cols, keys))
        item["Support"] = _support_label(group)
        for col in metric_cols + ["AUROC", "CSA"]:
            if col in group.columns:
                vals = pd.to_numeric(group[col], errors="coerce").dropna()
                item[col] = float(vals.mean()) if not vals.empty else None
        rows.append(item)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["Method", "Variant", "Pool"], kind="mergesort")


def _correlation_rows(table, metric_cols):
    rows = []
    for metric_col in metric_cols:
        if metric_col not in table.columns:
            continue
        for outcome_col in ("AUROC", "CSA"):
            if outcome_col not in table.columns:
                continue
            pair_df = table[[metric_col, outcome_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 3 or pair_df[metric_col].nunique() < 2 or pair_df[outcome_col].nunique() < 2:
                continue
            rows.append(
                {
                    "Predictor": metric_col,
                    "Outcome": outcome_col,
                    "Rows": int(len(pair_df)),
                    "Pearson r": float(pair_df[metric_col].corr(pair_df[outcome_col], method="pearson")),
                    "Spearman rho": float(pair_df[metric_col].corr(pair_df[outcome_col], method="spearman")),
                }
            )
    return pd.DataFrame(rows)


def _regression_rows(table, predictor_cols):
    rows = []
    for outcome_col in ("AUROC", "CSA"):
        cols = list(predictor_cols) + [outcome_col]
        if any(c not in table.columns for c in cols):
            continue
        work = table[cols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(work) < len(predictor_cols) + 2:
            continue
        x = work[predictor_cols].to_numpy(dtype=float)
        y = work[outcome_col].to_numpy(dtype=float)
        x_std = x.std(axis=0)
        y_std = y.std()
        if float(y_std) == 0.0 or np.any(x_std == 0.0):
            continue
        xz = (x - x.mean(axis=0)) / x_std
        yz = (y - y.mean()) / y_std
        design = np.column_stack([np.ones(len(xz)), xz])
        beta, *_ = np.linalg.lstsq(design, yz, rcond=None)
        pred = design @ beta
        denom = float(np.sum((yz - yz.mean()) ** 2))
        r2 = 1.0 - float(np.sum((yz - pred) ** 2)) / denom if denom > 0 else np.nan
        for idx, pred_col in enumerate(predictor_cols, start=1):
            rows.append(
                {
                    "Outcome": outcome_col,
                    "Predictor": pred_col,
                    "Std coefficient": float(beta[idx]),
                    "Rows": int(len(work)),
                    "R2": float(r2),
                }
            )
    return pd.DataFrame(rows)


def _format_insight_numbers(df):
    out = df.copy()
    for col in out.columns:
        if col in {"Pool", "Variant", "Method", "Support", "Predictor", "Outcome", "Rows", "Known classes"}:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(lambda v: "-" if v is None or pd.isna(v) else f"{float(v):.3f}")
    return out


def _insight_group_display_label(group_dim, value):
    if group_dim == "Method":
        display = {str(v).lower(): str(v) for v in METHOD_DISPLAY_ORDER}
        return display.get(str(value).lower(), str(value))
    return str(value)


def _method_sort_key(value):
    order = {str(v).lower(): i for i, v in enumerate(METHOD_DISPLAY_ORDER)}
    return (order.get(str(value).lower(), len(order)), str(value).lower())


def _available_method_options(table):
    if "Method" not in table.columns:
        return []
    return sorted(table["Method"].dropna().astype(str).unique().tolist(), key=_method_sort_key)


def _available_variant_options(table, method_value=None):
    if "Variant" not in table.columns:
        return []
    work = table
    if method_value is not None and "Method" in work.columns:
        work = work[work["Method"].astype(str) == str(method_value)]
    return sorted(work["Variant"].dropna().astype(str).unique().tolist(), key=lambda v: _dim_sort_key("pool_variant", v))


def _render_selected_factor_table(data, metric_cols, key_prefix, *, regression_predictors=None):
    if data.empty:
        st.info("No rows are available for the current filters and embedding cache.")
        return
    table = _summary_table(data, metric_cols)
    if table.empty:
        st.info("No complete table rows are available for the current filters.")
        return

    methods = _available_method_options(table)
    if not methods:
        st.info("No method levels are available for the current table.")
        return
    method = st.radio(
        "Method",
        options=methods,
        format_func=lambda v: _insight_group_display_label("Method", v),
        horizontal=True,
        key=f"{key_prefix}_method",
    )
    variants = _available_variant_options(table, method)
    if not variants:
        st.info("No variant levels are available for the selected method.")
        return
    variant = st.radio(
        "Variant",
        options=variants,
        horizontal=True,
        key=f"{key_prefix}_variant",
    )

    sub = table[
        (table["Method"].astype(str) == str(method))
        & (table["Variant"].astype(str) == str(variant))
    ].copy()
    st.markdown(f"### {_insight_group_display_label('Method', method)} | Variant {variant}")
    if sub.empty:
        st.info("No rows are available for this method and variant combination.")
        return
    st.dataframe(_format_insight_numbers(sub), use_container_width=True, hide_index=True)
    corr = _correlation_rows(sub, metric_cols)
    st.markdown("#### Pearson and Spearman correlation")
    if corr.empty:
        st.info("Not enough varying rows to compute correlations.")
    else:
        st.dataframe(_format_insight_numbers(corr), use_container_width=True, hide_index=True)
    if regression_predictors:
        st.markdown("#### Multivariable regression")
        reg = _regression_rows(sub, regression_predictors)
        if reg.empty:
            st.info("Not enough complete, varying rows to fit the joint regression.")
        else:
            st.dataframe(_format_insight_numbers(reg), use_container_width=True, hide_index=True)


def _render_similarity_section(data):
    _render_selected_factor_table(data, ["Within-known similarity"], "clean_insights_within")


def _target_options_for_mode(df, mode_key):
    opts = _available_target_options(df)
    if len(opts) > 1:
        return opts
    metric_spec = INSIGHT_DISTANCE_METRICS["Centroid Euclidean"]
    lookups = _custom_pair_lookups(mode_key, "custom_discriminative", metric_spec["score_col"])
    targets = _available_unknown_targets_from_lookup(mode_key, lookups)
    return ["Overall"] + [str(t) for t in targets]


def _render_known_unknown_section(df, data, mode_key, target):
    _render_selected_factor_table(data, ["Known-unknown similarity"], "clean_insights_unknown")
    if mode_key == "cifar":
        st.markdown("### Pair-to-trio intervention AUROC deltas")
        effect = st.radio(
            "Intervention",
            options=[label for label, _comparisons in EFFECT_OVERVIEW_GROUPS],
            horizontal=True,
            key="clean_insights_intervention_effect",
        )
        effect_lookup = dict(EFFECT_OVERVIEW_GROUPS)
        rows = _effect_target_rows(df, [target], effect, effect_lookup[effect], include_overall=True)
        if not rows:
            st.info("No matched pair-to-trio intervention rows are available for this target and filter selection.")
        else:
            st.dataframe(_format_insight_numbers(pd.DataFrame(rows)), use_container_width=True, hide_index=True)
    else:
        st.info("Pair-to-trio intervention presets are currently defined for CIFAR pools only.")


def _render_joint_section(data):
    _render_selected_factor_table(
        data,
        ["Within-known similarity", "Known-unknown similarity"],
        "clean_insights_joint",
        regression_predictors=["Within-known similarity", "Known-unknown similarity"],
    )


def _render_side_metric_section(data):
    metric_cols = [c for c in data.columns if c.startswith("SSL ") and pd.to_numeric(data[c], errors="coerce").notna().any()]
    if not metric_cols:
        st.info("No custom SSL neighborhood geometry cache was found for the current dataset.")
        return
    _render_selected_factor_table(data, metric_cols, "clean_insights_side")


def _render_coverage_proxy_section(data):
    metric_cols = [
        c
        for c in ["Discriminative Neighborhood density k10", "SSL Neighborhood density k10"]
        if c in data.columns and pd.to_numeric(data[c], errors="coerce").notna().any()
    ]
    if not metric_cols:
        st.info("No custom discriminative or custom SSL embedding geometry cache was found for coverage-style density analysis.")
        return
    st.caption(
        "Coverage-style analysis uses neighborhood density from custom embedding geometry caches. "
        "Lower density means points are more spread out on average."
    )
    _render_selected_factor_table(data, metric_cols, "clean_insights_coverage")


def _render_coverage_section(df, mode_key):
    try:
        from dashboard.pages.results import geometry as results_geometry
        gdf, warn = results_geometry._build_geometry_analytics_df(df)
    except Exception as exc:
        st.info(f"Coverage metrics could not be loaded: {type(exc).__name__}: {exc}")
        return
    if warn:
        st.warning(warn)
    if gdf is None or gdf.empty:
        st.info("No run-level geometry rows are available for coverage analysis.")
        return
    merged = df.merge(
        gdf,
        on=["method_display", "dataset", "pool_base", "pool_variant", "model_display", "optimizer", "epochs", "batch_size", "cd_lr", "weight_decay", "momentum", "seed", "json_path"],
        how="left",
        suffixes=("", "_geom"),
    )
    rows = []
    for _, row in merged.iterrows():
        rows.append(
            {
                "Pool": str(row.get("pool_base") or "").strip().upper(),
                "Variant": row.get("pool_variant"),
                "Method": row.get("method_display"),
                "Model": row.get("model_display"),
                "Seed": row.get("seed"),
                "Penultimate coverage": _safe_float(row.get("penultimate__coverage")),
                "DINO coverage": _safe_float(row.get("dino__coverage")),
                "Penultimate spread": _safe_float(row.get("penultimate__within_class_spread")),
                "DINO/Penultimate coverage-spread ratio": _safe_float(row.get("dino_penultimate__coverage_over_penultimate_spread")),
                "AUROC": _row_auroc_value(row, "Overall"),
                "CSA": _row_csa_value(row),
            }
        )
    data = _numeric_df(rows)
    metric_cols = [
        c
        for c in [
            "Penultimate coverage",
            "DINO coverage",
            "Penultimate spread",
            "DINO/Penultimate coverage-spread ratio",
        ]
        if c in data.columns and data[c].notna().any()
    ]
    if not metric_cols:
        st.info("No coverage/spread values were present in the run-level geometry JSON files.")
        return
    _render_selected_factor_table(data, metric_cols, "clean_insights_run_coverage")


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
    modes = _available_insight_modes(df)
    mode_key = st.radio(
        "Dataset mode",
        options=[key for key, _label in modes],
        format_func=lambda k: dict(modes).get(k, str(k)),
        horizontal=True,
        key="clean_insights_dataset_mode",
    )
    scoped = _filter_insight_dataset(df, mode_key)
    if scoped.empty:
        st.info("No rows for the selected dataset mode under the current sidebar filters.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runs", f"{len(scoped)}")
    c2.metric("Methods", f"{scoped['method_display'].nunique()}")
    c3.metric("Pools", f"{scoped['pool_base'].nunique()}")
    c4.metric("Models", f"{scoped['model_display'].nunique()}")

    metric_label = st.radio(
        "Similarity distance",
        options=list(INSIGHT_DISTANCE_METRICS.keys()),
        horizontal=True,
        key="clean_insights_distance_metric",
    )
    st.caption(
        "Main similarity uses SimpleCNN custom discriminative penultimate embeddings. "
        "Support is shown as observed seeds and models against the expected 3 seeds and 3 models."
    )

    target_options = _target_options_for_mode(scoped, mode_key)
    section = st.radio(
        "Insight section",
        options=[
            "Within-known similarity",
            "Known-unknown similarity",
            "Joint similarity regression",
            "Neighborhood side metrics",
            "Coverage",
        ],
        horizontal=True,
        key="clean_insights_section",
    )
    if section in {"Known-unknown similarity", "Joint similarity regression"}:
        target = st.selectbox(
            "Unknown AUROC target",
            options=target_options,
            key="clean_insights_unknown_target",
            format_func=lambda t: _target_label_for_insight(t, scoped, mode_key),
        )
    else:
        target = "Overall"

    force_refresh = st.button("Refresh Insights Cache", key="clean_insights_refresh_cache")

    payload, from_cache = _insight_cached_payload(
        scoped,
        workspace_key,
        mode_key,
        section,
        metric_label,
        target,
        force_refresh,
    )
    _render_cache_status(from_cache)
    data = _numeric_df(payload.get("rows") or [])
    if data.empty:
        st.info(
            "No insight rows were produced. Check that SimpleCNN custom discriminative class-similarity cache exists "
            "for this dataset mode."
        )
        return

    if section == "Within-known similarity":
        _render_similarity_section(data)
    elif section == "Known-unknown similarity":
        _render_known_unknown_section(scoped, data, mode_key, target)
    elif section == "Joint similarity regression":
        _render_joint_section(data)
    elif section == "Neighborhood side metrics":
        _render_side_metric_section(data)
    else:
        _render_coverage_proxy_section(data)


