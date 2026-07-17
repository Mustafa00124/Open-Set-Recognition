"""Results page formatting, labels, sorting, and styling helpers."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))
from dashboard.services.results.paths import normalize_method_folder_for_layout

def bind_context(ctx):
    globals().update(ctx)

def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _canonical_model_name(name):
    if name is None:
        return ""
    s = str(name).strip()
    if not s:
        return ""
    low = s.lower()
    if low in CLI_MODEL_FOLDER_TO_CANONICAL:
        return CLI_MODEL_FOLDER_TO_CANONICAL[low]
    return s


def _display_model(name):
    canon = _canonical_model_name(name)
    return MODEL_DISPLAY_NAMES.get(canon, canon or str(name or ""))


def _model_display_sort_key(name):
    canon = MODEL_DISPLAY_TO_CANONICAL.get(str(name), _canonical_model_name(name))
    return sort_key_for_order(canon, MODEL_DISPLAY_ORDER)


def _workspace_method_maps():
    train_to_alias = {}
    for alias in METHOD_DISPLAY_ORDER:
        if alias not in METHOD_ALIAS_TO_ABLATION:
            continue
        ablation = METHOD_ALIAS_TO_ABLATION[alias]
        train = ABLATION_TO_TRAIN_METHOD.get(ablation, ablation)
        train_to_alias[train] = alias
        train_to_alias[ablation] = alias
    for alias, ablation in METHOD_ALIAS_TO_ABLATION.items():
        train = ABLATION_TO_TRAIN_METHOD.get(ablation, ablation)
        train_to_alias.setdefault(train, alias)
        train_to_alias.setdefault(ablation, alias)
    return train_to_alias


TRAIN_TO_ALIAS = _workspace_method_maps()


def _display_method_sort_key(method_label):
    return sort_key_for_order(method_label, METHOD_DISPLAY_ORDER)


def _display_method(method_raw):
    base = str(method_raw or "").strip()
    if not base:
        return ""
    base = normalize_method_folder_for_layout(base, RESULT_DIR_DEFAULT)
    return TRAIN_TO_ALIAS.get(base, base)


def _pool_sort_key(pool_base):
    s = str(pool_base or "")
    s = s.strip().upper()
    if s == "FULL":
        s = "A"
    order = {chr(ord("A") + i): i for i in range(ord("U") - ord("A") + 1)}
    if s in order:
        return (0, order[s], s)
    return (1, s)


def _ordered_pool_labels(labels):
    return sorted(labels, key=lambda v: _pool_sort_key(v))


def _pool_variant_label(version, max_per_class):
    variant = str(version or "").strip()
    if variant:
        return variant
    raise ValueError("Missing pool_version for large result row")


def _pool_variant_sort_key(label):
    s = str(label or "").strip()
    if s.isdigit():
        return (0, int(s))
    return (1, s)


def _optimizer_display_sort_key(label):
    s = str(label or "").strip()
    low = s.lower()
    if low.startswith("sgd (momentum ") and low.endswith(")"):
        raw = s[len("sgd (momentum ") : -1]
        mom = _safe_float(raw)
        return (0, "sgd", mom if mom is not None else 999.0, s)
    return (0, low, -1.0, s)


def _format_dim_value(dim, value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if dim == "dataset":
        return DATASET_DISPLAY_NAMES.get(value, str(value))
    if dim == "cd_lr":
        return format_lr_value(value)
    if dim in {"weight_decay", "momentum"}:
        try:
            return f"{float(value):.3g}"
        except (TypeError, ValueError):
            return str(value)
    if dim == "knownness_score":
        return POSTHOC_SCORE_LABELS.get(str(value).lower(), str(value))
    return str(value)


def _dim_sort_key(dim, value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return (9, "")
    if dim == "dataset":
        order = {d: i for i, d in enumerate(LARGE_DATASETS_FIXED)}
        return (0, order.get(value, 999), str(value))
    if dim == "method_display":
        return (0,) + sort_key_for_order(value, METHOD_DISPLAY_ORDER)
    if dim == "model_display":
        return (0,) + _model_display_sort_key(value)
    if dim == "optimizer_display":
        return _optimizer_display_sort_key(value)
    if dim == "pool_base":
        return _pool_sort_key(value)
    if dim == "pool_variant":
        return (_pool_variant_sort_key(value), str(value))
    if dim == "knownness_score":
        raw = str(value).lower()
        return (POSTHOC_SCORE_NAMES.index(raw) if raw in POSTHOC_SCORE_NAMES else 999, str(value))
    if dim in {"epochs", "batch_size", "seed"}:
        return (0, int(value))
    if dim in {"cd_lr", "weight_decay", "momentum"}:
        return (0, float(value))
    return (0, str(value))


def _formatted_dim_sort_key(dim, label):
    if dim == "method_display":
        return sort_key_for_order(label, METHOD_DISPLAY_ORDER)
    if dim == "model_display":
        return _model_display_sort_key(label)
    if dim == "optimizer_display":
        return _optimizer_display_sort_key(label)
    if dim == "pool_base":
        return _pool_sort_key(label)
    if dim == "pool_variant":
        return (_pool_variant_sort_key(label), str(label))
    return (0, str(label))


def _table_dims_for_workspace(workspace_key="main_experiments"):
    dims = [(dim, label) for dim, label in TABLE_DIMS if dim != "dataset"]
    if workspace_key == "hp_ablation":
        existing = {dim for dim, _label in dims}
        dims.extend((dim, label) for dim, label in HP_ABLATION_ONLY_TABLE_DIMS if dim not in existing)
    return dims


def _graph_factor_dims_for_workspace(workspace_key="main_experiments"):
    dims = [(dim, label) for dim, label in GRAPH_FACTOR_DIMS if dim != "dataset"]
    if workspace_key == "hp_ablation":
        existing = {dim for dim, _label in dims}
        dims.extend((dim, label) for dim, label in HP_ABLATION_ONLY_GRAPH_FACTOR_DIMS if dim not in existing)
    return dims


def _metric_scale_for_display(metric_key, value):
    if value is None or pd.isna(value):
        return None
    return format_metric_value(metric_key, value)


def _display_metric_key(metric_key):
    return metric_key


def _auroc_option_label(option, datasets):
    if str(option).lower() == "all":
        return "All known classes"
    if option == "Overall":
        return "Overall"
    ds_list = [str(x) for x in datasets if str(x)]
    if len(ds_list) == 1:
        return _class_label_for_dataset(ds_list[0], option)
    return f"Class {option}"


def _format_wall_time_cell(mean, std, n):
    if mean is None or pd.isna(mean):
        return "-"

    def _fmt(seconds):
        try:
            s = float(seconds)
        except (TypeError, ValueError):
            return "-"
        if s < 60:
            return f"{s:.1f} s"
        if s < 3600:
            m = int(s // 60)
            rem = s - 60 * m
            return f"{m}m {rem:.1f}s" if rem >= 0.05 else f"{m}m"
        h = int(s // 3600)
        rem_min = (s % 3600) / 60.0
        return f"{h}h {rem_min:.1f}m" if rem_min >= 0.05 else f"{h}h"

    if n and n > 1:
        return f"{_fmt(mean)} +/- {_fmt(std or 0.0)} (n={n})"
    return _fmt(mean)


def _style_bold_max(df, id_col="Method", numeric_df=None):
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("-", ""):
            return None
        try:
            return float(s.split()[0].replace(",", ""))
        except Exception:
            return None

    def bold_max(s):
        if s.name == id_col:
            return [""] * len(s)
        if numeric_df is not None and s.name in numeric_df.columns:
            vals = pd.to_numeric(numeric_df[s.name], errors="coerce")
        else:
            vals = s.apply(_to_float)
        if vals.isna().all():
            return [""] * len(s)
        vals = vals.fillna(float("-inf"))
        m = vals.max()
        if m == float("-inf"):
            return [""] * len(s)
        return ["font-weight: 700; color: #ff9800;" if v == m else "" for v in vals]

    return df.style.apply(bold_max)


def _style_bold_min(df, id_col="Method", numeric_df=None):
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("-", ""):
            return None
        try:
            return float(s.split()[0].replace(",", ""))
        except Exception:
            return None

    def bold_min(s):
        if s.name == id_col:
            return [""] * len(s)
        if numeric_df is not None and s.name in numeric_df.columns:
            vals = pd.to_numeric(numeric_df[s.name], errors="coerce")
        else:
            vals = s.apply(_to_float)
        if vals.isna().all():
            return [""] * len(s)
        vals = vals.fillna(float("inf"))
        m = vals.min()
        if m == float("inf"):
            return [""] * len(s)
        return ["font-weight: 700; color: #ff9800;" if v == m else "" for v in vals]

    return df.style.apply(bold_min)


def _context_header(ctx_map, table_dims=None):
    table_dims = table_dims or TABLE_DIMS
    parts = []
    for dim, label in table_dims:
        if dim not in ctx_map:
            continue
        parts.append(f"{label}={_format_dim_value(dim, ctx_map[dim])}")
    return " | ".join(parts)


def _geometry_factor_tabs(key_suffix, workspace_key="main_experiments"):
    table_dims = _table_dims_for_workspace(workspace_key)
    row_labels = [lbl for _, lbl in table_dims]
    row_label_to_dim = {lbl: dim for dim, lbl in table_dims}
    selected_row_label = st.radio(
        "Row factor",
        options=row_labels,
        horizontal=True,
        key=f"large_geom_row_factor_{key_suffix}",
    )
    row_dim = row_label_to_dim[selected_row_label]
    col_dims = [(d, lbl) for d, lbl in table_dims if d != row_dim]
    return row_dim, col_dims


def _format_optional_float(value):
    return f"{float(value):.2f}" if value is not None and not pd.isna(value) else "-"


def _correlation_strength_label(value):
    if value is None or pd.isna(value):
        return "-"
    abs_value = abs(float(value))
    if abs_value >= 0.70:
        strength = "strong"
    elif abs_value >= 0.40:
        strength = "moderate"
    elif abs_value >= 0.20:
        strength = "weak"
    else:
        strength = "minimal"
    direction = "positive" if float(value) > 0 else "negative" if float(value) < 0 else "flat"
    return f"{strength} {direction}"


def _format_wide_summary_df(rows):
    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    for col in df_out.columns:
        if col.startswith("_") or col in {"Target", "Intervention", "AUROC Δ", "Increase AUROC", "Increase CSA"} or col.endswith("support") or col in {"Strongest intervention", "Best pool", "Worst pool"}:
            continue
        df_out[col] = df_out[col].map(lambda x: f"{float(x):.2f}" if x is not None and not pd.isna(x) else "-")
    return df_out.drop(columns=[c for c in df_out.columns if c.startswith("_")], errors="ignore")


def _sort_wide_effect_rows(rows, sort_label):
    if not rows:
        return rows
    if sort_label == "Best signal":
        return sorted(rows, key=lambda r: float(r.get("Best signal") or -1.0), reverse=True)
    key = f"{sort_label} signal"
    return sorted(rows, key=lambda r: float(r.get(key) or -1.0), reverse=True)


def _format_delta_df(rows):
    if not rows:
        return pd.DataFrame()
    df_out = pd.DataFrame(rows)
    for col in ("Mean delta", "Median delta", "Mean AUROC", "Std", "Signal score"):
        if col in df_out.columns:
            df_out[col] = df_out[col].map(lambda x: f"{float(x):.2f}" if x is not None and not pd.isna(x) else "-")
    return df_out.drop(columns=[c for c in ("_support_ratio",) if c in df_out.columns])


