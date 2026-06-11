"""Results page averaged graph rendering."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))
from dashboard.services.results import artifacts as results_artifacts
from dashboard.services.results import cache_fingerprint as results_cache_fingerprint


def bind_context(ctx):
    globals().update(ctx)


def _graph_png_path(base_dir: Path, seed):
    return results_artifacts.graph_png_path(base_dir, seed)


def _confusion_png_path(base_dir: Path, seed):
    return results_artifacts.confusion_png_path(base_dir, seed)


def _confusion_json_path(base_dir: Path, seed):
    return results_artifacts.confusion_json_path(base_dir, seed)


def _known_unknown_auroc_matrix_png_path(base_dir: Path, seed):
    return results_artifacts.known_unknown_auroc_matrix_png_path(base_dir, seed)


def _json_safe_cache_value(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            return _json_safe_cache_value(value.item())
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if pd.notna(value) else None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def _result_json_source(path_text):
    path = Path(str(path_text or ""))
    try:
        stat = path.stat()
        return {
            "path": str(path.resolve()),
            "mtime_ns": int(stat.st_mtime_ns),
            "size": int(stat.st_size),
        }
    except OSError:
        return {"path": str(path), "missing": True}


def _average_graph_cache_key(factor_dim, factor_value, rows):
    sources = [_result_json_source(row.get("json_path")) for row in rows]
    payload = {
        "cache_version": RESULTS_AVERAGE_GRAPH_CACHE_VERSION,
        "factor_dim": factor_dim,
        "factor_value": _json_safe_cache_value(factor_value),
        "sources": sorted(sources, key=lambda item: item.get("path", "")),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _safe_float_value(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if pd.notna(out) else None


def _percent_metric_value(value):
    out = _safe_float_value(value)
    if out is None:
        return None
    return out * 100.0 if 0.0 <= out <= 1.0 else out


def _read_result_series(json_path):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    series = {
        "train_loss": defaultdict(list),
        "cs_accuracy": defaultdict(list),
        "auroc": defaultdict(list),
    }
    train_loss = payload.get("train_loss") or []
    if isinstance(train_loss, list):
        for idx, value in enumerate(train_loss, start=1):
            val = _safe_float_value(value)
            if val is not None:
                series["train_loss"][idx].append(val)

    val_history = payload.get("val_history") or []
    if isinstance(val_history, list):
        for item in val_history:
            if not isinstance(item, dict):
                continue
            epoch = _safe_float_value(item.get("epoch"))
            if epoch is None:
                continue
            epoch_key = int(epoch) if float(epoch).is_integer() else epoch
            csa = _safe_float_value(item.get("cs_accuracy"))
            if csa is not None:
                series["cs_accuracy"][epoch_key].append(csa)
            auroc = _percent_metric_value(item.get("auroc"))
            if auroc is not None:
                series["auroc"][epoch_key].append(auroc)

    if not any(series[name] for name in series):
        return None
    return series


def _aggregate_series(rows):
    combined = {
        "train_loss": defaultdict(list),
        "cs_accuracy": defaultdict(list),
        "auroc": defaultdict(list),
    }
    used_paths = set()
    for row in rows:
        json_path = row.get("json_path")
        if not json_path:
            continue
        series = _read_result_series(json_path)
        if series is None:
            continue
        used_paths.add(str(json_path))
        for metric_name, by_epoch in series.items():
            for epoch, values in by_epoch.items():
                combined[metric_name][epoch].extend(values)

    out = {}
    for metric_name, by_epoch in combined.items():
        points = []
        for epoch in sorted(by_epoch.keys()):
            vals = [v for v in by_epoch.get(epoch, []) if v is not None and pd.notna(v)]
            if not vals:
                continue
            ser = pd.Series(vals, dtype=float)
            points.append(
                {
                    "epoch": epoch,
                    "mean": float(ser.mean()),
                    "std": float(ser.std(ddof=0)) if len(ser) > 1 else 0.0,
                    "n": int(len(ser)),
                }
            )
        out[metric_name] = points
    return out, len(used_paths)


def _add_metric_panel(fig, points, *, row, col, name, color, y_title):
    if not points:
        fig.add_annotation(
            text="No data",
            xref=f"x{col if col > 1 else ''} domain",
            yref=f"y{col if col > 1 else ''} domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            row=row,
            col=col,
        )
        return

    x_vals = [p["epoch"] for p in points]
    means = [p["mean"] for p in points]
    stds = [p["std"] for p in points]
    has_band = any(p["n"] > 1 and p["std"] > 0 for p in points)
    if has_band:
        lower = [m - s for m, s in zip(means, stds)]
        upper = [m + s for m, s in zip(means, stds)]
        fig.add_scatter(
            x=x_vals,
            y=lower,
            mode="lines",
            line={"width": 0, "color": color},
            showlegend=False,
            hoverinfo="skip",
            row=row,
            col=col,
        )
        fig.add_scatter(
            x=x_vals,
            y=upper,
            mode="lines",
            line={"width": 0, "color": color},
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.14)",
            showlegend=False,
            hoverinfo="skip",
            row=row,
            col=col,
        )
    fig.add_scatter(
        x=x_vals,
        y=means,
        mode="lines",
        name=name,
        line={"color": color, "width": 2.5},
        showlegend=False,
        row=row,
        col=col,
    )
    fig.update_xaxes(title_text="Epoch", row=row, col=col)
    fig.update_yaxes(title_text=y_title, row=row, col=col)


def _hex_to_rgb(color):
    s = str(color or "#000000").lstrip("#")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))


def _write_average_graph_png_pillow(path, label, factor_label, series, used_run_count):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 2700, 840
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    title_font = font
    panel_font = font
    title = f"{factor_label}: {label} | averaged runs n={used_run_count}"
    draw.text((60, 34), title, fill=(24, 24, 27, 255), font=title_font)

    panels = [
        ("Train loss", "Loss", series.get("train_loss", []), "#2563eb"),
        ("CS accuracy", "CS accuracy (%)", series.get("cs_accuracy", []), "#16a34a"),
        ("AUROC", "AUROC (%)", series.get("auroc", []), "#dc2626"),
    ]
    panel_w = 800
    panel_h = 600
    panel_top = 150
    panel_lefts = [70, 950, 1830]

    for (panel_title, y_title, points, color), left in zip(panels, panel_lefts):
        top = panel_top
        right = left + panel_w
        bottom = top + panel_h
        plot_left = left + 80
        plot_right = right - 30
        plot_top = top + 60
        plot_bottom = bottom - 70
        color_rgb = _hex_to_rgb(color)

        draw.text((left, top), panel_title, fill=(24, 24, 27, 255), font=panel_font)
        draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline=(212, 212, 216, 255), width=2)
        for frac in (0.25, 0.5, 0.75):
            y = plot_top + int((plot_bottom - plot_top) * frac)
            draw.line((plot_left, y, plot_right, y), fill=(228, 228, 231, 255), width=1)

        draw.text((plot_left, bottom - 30), "Epoch", fill=(82, 82, 91, 255), font=font)
        draw.text((left, plot_top - 28), y_title, fill=(82, 82, 91, 255), font=font)
        if not points:
            draw.text(
                ((plot_left + plot_right) // 2 - 25, (plot_top + plot_bottom) // 2),
                "No data",
                fill=(113, 113, 122, 255),
                font=font,
            )
            continue

        x_vals = [float(p["epoch"]) for p in points]
        means = [float(p["mean"]) for p in points]
        stds = [float(p["std"]) for p in points]
        band_lower = [m - s for m, s in zip(means, stds)]
        band_upper = [m + s for m, s in zip(means, stds)]
        y_vals = means + band_lower + band_upper
        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        if x_min == x_max:
            x_min -= 1.0
            x_max += 1.0
        if y_min == y_max:
            y_min -= 0.5
            y_max += 0.5
        y_pad = (y_max - y_min) * 0.08
        y_min -= y_pad
        y_max += y_pad

        def px(x):
            return plot_left + int((float(x) - x_min) / (x_max - x_min) * (plot_right - plot_left))

        def py(y):
            return plot_bottom - int((float(y) - y_min) / (y_max - y_min) * (plot_bottom - plot_top))

        draw.text((plot_left, plot_bottom + 8), f"{x_min:g}", fill=(113, 113, 122, 255), font=font)
        draw.text((plot_right - 40, plot_bottom + 8), f"{x_max:g}", fill=(113, 113, 122, 255), font=font)
        draw.text((left + 8, plot_top - 4), f"{y_max:.3g}", fill=(113, 113, 122, 255), font=font)
        draw.text((left + 8, plot_bottom - 10), f"{y_min:.3g}", fill=(113, 113, 122, 255), font=font)

        if any(p["n"] > 1 and p["std"] > 0 for p in points) and len(points) > 1:
            lower_pts = [(px(x), py(y)) for x, y in zip(x_vals, band_lower)]
            upper_pts = [(px(x), py(y)) for x, y in zip(x_vals, band_upper)]
            draw.polygon(lower_pts + list(reversed(upper_pts)), fill=(*color_rgb, 35))

        line_pts = [(px(x), py(y)) for x, y in zip(x_vals, means)]
        if len(line_pts) == 1:
            x, y = line_pts[0]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(*color_rgb, 255))
        else:
            draw.line(line_pts, fill=(*color_rgb, 255), width=5, joint="curve")

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def _write_average_graph_png(path, label, factor_label, rows):
    from plotly.subplots import make_subplots

    series, used_run_count = _aggregate_series(rows)
    if used_run_count <= 0:
        return None, 0

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Train loss", "CS accuracy", "AUROC"),
        horizontal_spacing=0.08,
    )
    _add_metric_panel(
        fig,
        series.get("train_loss", []),
        row=1,
        col=1,
        name="Train loss",
        color="#2563eb",
        y_title="Loss",
    )
    _add_metric_panel(
        fig,
        series.get("cs_accuracy", []),
        row=1,
        col=2,
        name="CS accuracy",
        color="#16a34a",
        y_title="CS accuracy (%)",
    )
    _add_metric_panel(
        fig,
        series.get("auroc", []),
        row=1,
        col=3,
        name="AUROC",
        color="#dc2626",
        y_title="AUROC (%)",
    )
    fig.update_layout(
        title=f"{factor_label}: {label} | averaged runs n={used_run_count}",
        template="plotly_white",
        width=1350,
        height=420,
        margin={"l": 55, "r": 30, "t": 80, "b": 55},
        font={"size": 14},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.write_image(str(path), format="png", scale=2)
    except ValueError as exc:
        if "kaleido" not in str(exc).lower():
            raise
        _write_average_graph_png_pillow(path, label, factor_label, series, used_run_count)
    return path, used_run_count


def _factor_groups(df, factor_dim):
    groups = defaultdict(list)
    for row in df.to_dict("records"):
        value = row.get(factor_dim)
        groups[value].append(row)
    return [
        (value, groups[value])
        for value in sorted(groups.keys(), key=lambda item: _dim_sort_key(factor_dim, item))
    ]


def _dataset_scope_for_rows(rows):
    datasets = sorted({str(row.get("dataset")) for row in rows if row.get("dataset") is not None})
    if datasets == ["cifar10-100"]:
        return "cifar10-100"
    if datasets == ["mnist-emnist"]:
        return "mnist-emnist"
    if datasets == ["cifar10-100", "mnist-emnist"]:
        return "all"
    return "custom"


def _average_graph_png_for_group(factor_dim, factor_value, rows, *, workspace_key="main_experiments"):
    cache_key = _average_graph_cache_key(factor_dim, factor_value, rows)
    path = RESULTS_AVERAGE_GRAPH_CACHE_ROOT / f"{cache_key}.png"
    label = _format_dim_value(factor_dim, factor_value)
    source_paths = [row.get("json_path") for row in rows if row.get("json_path")]
    params = {
        "factor_dim": factor_dim,
        "factor_value": _json_safe_cache_value(factor_value),
        "factor_label": GRAPH_DIM_LABELS[factor_dim],
        "label": label,
    }
    if path.is_file():
        results_cache_fingerprint.register_cache_entry(
            kind="average_graph",
            cache_path=path,
            source_paths=source_paths,
            parameters=params,
            workspace_key=workspace_key,
            dataset_scope=_dataset_scope_for_rows(rows),
        )
        return path, len(rows), True, None
    try:
        rendered_path, used_run_count = _write_average_graph_png(
            path,
            label,
            GRAPH_DIM_LABELS[factor_dim],
            rows,
        )
    except Exception as exc:
        return None, 0, False, f"{type(exc).__name__}: {exc}"
    if rendered_path is None:
        return None, 0, False, None
    results_cache_fingerprint.register_cache_entry(
        kind="average_graph",
        cache_path=rendered_path,
        source_paths=source_paths,
        parameters=params,
        workspace_key=workspace_key,
        dataset_scope=_dataset_scope_for_rows(rows),
    )
    return rendered_path, used_run_count, False, None


def _render_averaged_loss_graphs(df, factor_dim, *, workspace_key="main_experiments"):
    grouped = _factor_groups(df, factor_dim)
    if not grouped:
        st.info("No runs matched the current filters.")
        return

    st.caption(
        "Averaged from `train_loss` and `val_history` in the current filtered result JSONs. "
        f"Cache: `{RESULTS_AVERAGE_GRAPH_CACHE_ROOT}`."
    )
    for factor_value, rows in grouped:
        label = _format_dim_value(factor_dim, factor_value)
        png_path, used_run_count, from_cache, error = _average_graph_png_for_group(
            factor_dim,
            factor_value,
            rows,
            workspace_key=workspace_key,
        )
        st.markdown(f"### {GRAPH_DIM_LABELS[factor_dim]}: {label}")
        if error:
            st.error(f"Could not render averaged graph: `{error}`")
            continue
        if png_path is None:
            st.info("No `train_loss` or `val_history` series found for this group.")
            continue
        cache_label = "cached" if from_cache else "generated"
        st.caption(f"{used_run_count} result JSON run(s), {cache_label}.")
        st.image(str(png_path), use_container_width=True)


def _render_graphs(df, workspace_key="main_experiments"):
    factor_label = st.radio(
        "Comparison factor",
        options=[label for _, label in GRAPH_FACTOR_DIMS],
        horizontal=True,
    )
    factor_dim = next(dim for dim, label in GRAPH_FACTOR_DIMS if label == factor_label)
    st.markdown("### Averaged Loss and Scores")
    _render_averaged_loss_graphs(df, factor_dim, workspace_key=workspace_key)
