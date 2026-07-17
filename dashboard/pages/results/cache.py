"""Results page derived insight cache helpers."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))
from dashboard.services.results import cache_fingerprint as results_cache_fingerprint

def bind_context(ctx):
    globals().update(ctx)

def _json_safe_value(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            return _json_safe_value(value.item())
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, float):
        return value if pd.notna(value) else None
    if not isinstance(value, (str, bytes)):
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
    return value


def _json_safe_records(rows):
    return [_json_safe_value(row) for row in (rows or [])]


def _stable_json_hash(payload):
    safe_payload = _json_safe_value(payload)
    raw = json.dumps(safe_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _large_selected_filter_signature(df):
    dims = [
        "dataset",
        "pool_base",
        "pool_variant",
        "method_display",
        "model_display",
        "optimizer",
        "epochs",
        "batch_size",
        "cd_lr",
        "weight_decay",
        "momentum",
        "seed",
    ]
    payload = {"row_count": int(len(df))}
    for col in dims:
        if col not in df.columns:
            continue
        vals = df[col].dropna().map(lambda v: _json_safe_value(v)).tolist()
        payload[col] = sorted({str(v) for v in vals})
    return _stable_json_hash(payload)


def large_results_source_fingerprint(df):
    rows = []
    if "json_path" not in df.columns:
        return _stable_json_hash({"cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION, "rows": []})
    for path_text in sorted(str(p) for p in df["json_path"].dropna().tolist()):
        path = Path(path_text)
        try:
            stat = path.stat()
            rows.append(
                {
                    "json_path": str(path),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "size": int(stat.st_size),
                }
            )
        except OSError:
            rows.append({"json_path": str(path), "missing": True})
    return _stable_json_hash({"cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION, "rows": rows})


def large_pool_insight_cache_key(workspace_key, filter_signature, table_type, target=None, effect=None, params=None):
    return _stable_json_hash(
        {
            "cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION,
            "workspace_key": workspace_key,
            "filter_signature": filter_signature,
            "table_type": table_type,
            "target": target,
            "effect": effect,
            "params": _json_safe_value(params or {}),
        }
    )


def large_pool_insight_cache_path(cache_key):
    return LARGE_POOL_INSIGHT_CACHE_ROOT / f"{cache_key}.json"


def load_large_pool_insight_cache(cache_key, source_fingerprint):
    path = large_pool_insight_cache_path(cache_key)
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    meta = payload.get("metadata") if isinstance(payload, dict) else {}
    if not isinstance(meta, dict):
        return None
    if meta.get("cache_version") != LARGE_POOL_INSIGHT_CACHE_VERSION:
        return None
    if meta.get("source_fingerprint") != source_fingerprint:
        return None
    return payload


def save_large_pool_insight_cache(cache_key, metadata, payload, source_paths=None):
    LARGE_POOL_INSIGHT_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    path = large_pool_insight_cache_path(cache_key)
    out = {
        "metadata": _json_safe_value(metadata),
        "payload": _json_safe_value(payload),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    results_cache_fingerprint.register_cache_entry(
        kind="insight_json",
        cache_path=path,
        source_paths=source_paths or [],
        parameters={
            "table_type": metadata.get("table_type") if isinstance(metadata, dict) else None,
            "target": metadata.get("target") if isinstance(metadata, dict) else None,
            "effect": metadata.get("effect") if isinstance(metadata, dict) else None,
            "params": metadata.get("params") if isinstance(metadata, dict) else None,
            "filter_signature": metadata.get("filter_signature") if isinstance(metadata, dict) else None,
        },
        workspace_key=metadata.get("workspace_key", "main_experiments") if isinstance(metadata, dict) else "main_experiments",
    )
    return path


def _large_pool_cache_metadata(workspace_key, filter_signature, source_fingerprint, table_type, target=None, effect=None, params=None):
    return {
        "cache_version": LARGE_POOL_INSIGHT_CACHE_VERSION,
        "workspace_key": workspace_key,
        "filter_signature": filter_signature,
        "table_type": table_type,
        "target": target,
        "effect": effect,
        "params": _json_safe_value(params or {}),
        "source_fingerprint": source_fingerprint,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _get_or_compute_large_pool_cache(
    workspace_key,
    filter_signature,
    source_fingerprint,
    table_type,
    compute_fn,
    target=None,
    effect=None,
    params=None,
    source_paths=None,
    force_recompute=False,
):
    cache_key = large_pool_insight_cache_key(
        workspace_key=workspace_key,
        filter_signature=filter_signature,
        table_type=table_type,
        target=target,
        effect=effect,
        params=params,
    )
    cached = None if force_recompute else load_large_pool_insight_cache(cache_key, source_fingerprint)
    if cached is not None:
        return cached.get("payload") or {}, True
    payload = compute_fn()
    metadata = _large_pool_cache_metadata(
        workspace_key=workspace_key,
        filter_signature=filter_signature,
        source_fingerprint=source_fingerprint,
        table_type=table_type,
        target=target,
        effect=effect,
        params=params,
    )
    save_large_pool_insight_cache(cache_key, metadata, payload, source_paths=source_paths)
    return payload, False


def _render_cache_status(from_cache):
    st.caption("Loaded from persistent derived cache." if from_cache else "Computed once and saved to persistent derived cache.")


def _intervention_pair_payload(
    df,
    target,
    selected_effect=None,
    *,
    diversity_target="Overall",
    model_key="__all__",
    inter_metric="Centroid projection score",
    within_metric="Pairwise projection",
):
    specs = [
        s
        for s in _intervention_pair_specs()
        if selected_effect is None or s["effect"] == selected_effect
    ]
    rows = _pool_intervention_pair_rows_for_target(
        df,
        target,
        specs,
        diversity_target=diversity_target,
        model_key=model_key,
        inter_metric=inter_metric,
        within_metric=within_metric,
    )
    table_df = _format_intervention_pair_df(rows)
    corr_df = _intervention_pair_correlation_df(rows)
    return {
        "table_rows": _json_safe_records(table_df.to_dict("records") if not table_df.empty else []),
        "correlation_rows": _json_safe_records(corr_df.to_dict("records") if not corr_df.empty else []),
    }


def _render_cached_intervention_pair_payload(payload, selected_effect):
    st.markdown("**Intervention pairs**")
    st.caption(
        "Each intervention is split into concrete before/after pool pairs. The table keeps outcome deltas/support/signals "
        "plus known-unknown similarity delta, added-vs-known diversity, and within-known intra-class total delta."
    )
    st.markdown(f"#### {selected_effect}")
    table_rows = payload.get("table_rows") or []
    if not table_rows:
        st.info("No matched intervention-pair rows are available for the current filters.")
    else:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
    st.markdown("#### Diversity/outcome correlation")
    st.caption(
        "Computed across the visible intervention-pair rows for this scope using AUROC delta and retained CSA delta."
    )
    corr_rows = payload.get("correlation_rows") or []
    if not corr_rows:
        st.info("Not enough complete intervention-pair diversity values to compute correlations.")
    else:
        st.dataframe(pd.DataFrame(corr_rows), use_container_width=True, hide_index=True)


