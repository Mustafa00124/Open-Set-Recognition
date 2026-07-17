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


def _result_series_json_path(row):
    json_path_text = row.get("json_path") if isinstance(row, dict) else None
    seed = row.get("seed") if isinstance(row, dict) else None
    if json_path_text and seed is not None:
        result_json = Path(str(json_path_text))
        candidate = result_json.parent.parent / "graphs" / f"loss_and_scores_seed_{seed}.json"
        if candidate.is_file():
            return candidate

    graph_path_text = row.get("graph_path") if isinstance(row, dict) else None
    if graph_path_text:
        candidate = Path(str(graph_path_text)).with_suffix(".json")
        if candidate.is_file():
            return candidate

    return None


def _series_source_paths_for_row(row):
    paths = []
    series_json = _result_series_json_path(row)
    if series_json is not None:
        paths.append(series_json)
    json_path = row.get("json_path")
    if json_path:
        paths.append(Path(str(json_path)))
    return paths


def _average_graph_cache_key(factor_dim, factor_value, rows):
    sources = []
    for row in rows:
        row_sources = _series_source_paths_for_row(row)
        if row_sources:
            sources.extend(_result_json_source(path) for path in row_sources)
        else:
            sources.append(_result_json_source(row.get("json_path")))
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

    val_epochs = payload.get("val_epoch") or payload.get("validation_epoch") or []
    if isinstance(val_epochs, list):
        flattened_metrics = (
            ("cs_accuracy", payload.get("val_cs_accuracy") or payload.get("val_known_accuracy") or []),
            ("auroc", payload.get("val_auroc") or []),
        )
        for metric_name, values in flattened_metrics:
            if not isinstance(values, list):
                continue
            for epoch, value in zip(val_epochs, values):
                epoch = _safe_float_value(epoch)
                if epoch is None:
                    continue
                epoch_key = int(epoch) if float(epoch).is_integer() else epoch
                val = _percent_metric_value(value) if metric_name == "auroc" else _safe_float_value(value)
                if val is not None:
                    series[metric_name][epoch_key].append(val)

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
        json_path = _result_series_json_path(row) or row.get("json_path")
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


def _add_metric_panel(fig, points, *, row, col, name, color, y_title, showlegend=False, annotate_empty=True):
    if not points:
        if annotate_empty:
            fig.add_annotation(
                text="No data",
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
            fillcolor=_hex_to_rgba(color, 0.14),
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
        line={"color": color, "width": 4},
        showlegend=showlegend,
        row=row,
        col=col,
    )
    fig.update_xaxes(title_text="Epoch", row=row, col=col)
    fig.update_yaxes(title_text=y_title, row=row, col=col)


def _hex_to_rgb(color):
    s = str(color or "#000000").lstrip("#")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))


def _hex_to_rgba(color, alpha):
    r, g, b = _hex_to_rgb(color)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _write_average_graph_png_pillow(path, label, factor_label, series, used_run_count):
    from PIL import Image, ImageDraw, ImageFont

    def load_font(size, bold=False):
        candidates = ["arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
        for candidate in candidates:
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
        return ImageFont.load_default()

    width, height = 2200, 1700
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    font = load_font(28)
    tick_font = load_font(24)
    title_font = load_font(38, bold=True)
    panel_font = load_font(32, bold=True)
    title = f"{factor_label}: {label} | averaged runs n={used_run_count}"
    draw.text((70, 46), title, fill=(24, 24, 27, 255), font=title_font)

    panels = [
        ("Train loss", "Loss", [("Train loss", series.get("train_loss", []), "#2563eb")]),
        (
            "CS accuracy and AUROC",
            "Score (%)",
            [
                ("CS accuracy", series.get("cs_accuracy", []), "#16a34a"),
                ("AUROC", series.get("auroc", []), "#dc2626"),
            ],
        ),
    ]
    panel_w = width - 140
    panel_h = 660
    panel_left = 70
    panel_tops = [150, 910]

    for (panel_title, y_title, traces), top in zip(panels, panel_tops):
        left = panel_left
        right = left + panel_w
        bottom = top + panel_h
        plot_left = left + 150
        plot_right = right - 60
        plot_top = top + 82
        plot_bottom = bottom - 105

        draw.text((left, top), panel_title, fill=(24, 24, 27, 255), font=panel_font)
        draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline=(212, 212, 216, 255), width=2)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot_top + int((plot_bottom - plot_top) * frac)
            draw.line((plot_left, y, plot_right, y), fill=(228, 228, 231, 255), width=1)

        draw.text((plot_left, bottom - 48), "Epoch", fill=(82, 82, 91, 255), font=font)
        draw.text((left, plot_top - 42), y_title, fill=(82, 82, 91, 255), font=font)

        all_points = [point for _name, points, _color in traces for point in points]
        if not all_points:
            draw.text(
                ((plot_left + plot_right) // 2 - 60, (plot_top + plot_bottom) // 2),
                "No data",
                fill=(113, 113, 122, 255),
                font=font,
            )
            continue

        x_all = [float(p["epoch"]) for p in all_points]
        y_all = []
        for _name, points, _color in traces:
            means = [float(p["mean"]) for p in points]
            stds = [float(p["std"]) for p in points]
            y_all.extend(means)
            y_all.extend(m - s for m, s in zip(means, stds))
            y_all.extend(m + s for m, s in zip(means, stds))
        x_min, x_max = min(x_all), max(x_all)
        y_min, y_max = min(y_all), max(y_all)
        if x_min == x_max:
            x_min -= 1.0
            x_max += 1.0
        if y_min == y_max:
            y_min -= 0.5
            y_max += 0.5
        y_pad = (y_max - y_min) * 0.08
        y_min -= y_pad
        y_max += y_pad
        if y_title.endswith("(%)"):
            y_min = max(0.0, y_min)
            y_max = min(100.0, max(y_max, 1.0))

        def px(x):
            return plot_left + int((float(x) - x_min) / (x_max - x_min) * (plot_right - plot_left))

        def py(y):
            return plot_bottom - int((float(y) - y_min) / (y_max - y_min) * (plot_bottom - plot_top))

        for value in (y_min, y_min + (y_max - y_min) * 0.25, y_min + (y_max - y_min) * 0.5, y_min + (y_max - y_min) * 0.75, y_max):
            y = py(value)
            draw.text((left + 18, y - 14), f"{value:.3g}", fill=(82, 82, 91, 255), font=tick_font)
        draw.text((plot_left, plot_bottom + 18), f"{x_min:g}", fill=(82, 82, 91, 255), font=tick_font)
        draw.text((plot_right - 60, plot_bottom + 18), f"{x_max:g}", fill=(82, 82, 91, 255), font=tick_font)

        legend_x = plot_right - 350
        legend_y = top + 18
        for idx, (name, points, color) in enumerate(traces):
            if not points:
                continue
            color_rgb = _hex_to_rgb(color)
            y = legend_y + idx * 42
            draw.line((legend_x, y + 15, legend_x + 55, y + 15), fill=(*color_rgb, 255), width=7)
            draw.text((legend_x + 72, y), name, fill=(24, 24, 27, 255), font=font)

        for _name, points, color in traces:
            if not points:
                continue
            color_rgb = _hex_to_rgb(color)
            x_vals = [float(p["epoch"]) for p in points]
            means = [float(p["mean"]) for p in points]
            stds = [float(p["std"]) for p in points]
            band_lower = [m - s for m, s in zip(means, stds)]
            band_upper = [m + s for m, s in zip(means, stds)]
            if any(p["n"] > 1 and p["std"] > 0 for p in points) and len(points) > 1:
                lower_pts = [(px(x), py(y)) for x, y in zip(x_vals, band_lower)]
                upper_pts = [(px(x), py(y)) for x, y in zip(x_vals, band_upper)]
                draw.polygon(lower_pts + list(reversed(upper_pts)), fill=(*color_rgb, 35))

            line_pts = [(px(x), py(y)) for x, y in zip(x_vals, means)]
            if len(line_pts) == 1:
                x, y = line_pts[0]
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(*color_rgb, 255))
            else:
                draw.line(line_pts, fill=(*color_rgb, 255), width=7, joint="curve")

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def _plot_matplotlib_metric(ax, points, *, name, color, show_band=True):
    if not points:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", color="#71717a")
        return

    x_vals = [p["epoch"] for p in points]
    means = [p["mean"] for p in points]
    stds = [p["std"] for p in points]
    if show_band and any(p["n"] > 1 and p["std"] > 0 for p in points):
        lower = [m - s for m, s in zip(means, stds)]
        upper = [m + s for m, s in zip(means, stds)]
        ax.fill_between(x_vals, lower, upper, color=color, alpha=0.16, linewidth=0)
    ax.plot(x_vals, means, color=color, linewidth=3.0, label=name)


def _write_average_graph_png_matplotlib(path, label, factor_label, series, used_run_count):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.style.use("default")
    fig, axes = plt.subplots(2, 1, figsize=(18, 12), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{factor_label}: {label} | averaged runs n={used_run_count}", fontsize=22, fontweight="bold", x=0.055, ha="left")

    ax_loss, ax_scores = axes
    _plot_matplotlib_metric(
        ax_loss,
        series.get("train_loss", []),
        name="Train loss",
        color="#2563eb",
    )
    ax_loss.set_title("Train loss", loc="left", fontsize=18, fontweight="bold")
    ax_loss.set_ylabel("Loss", fontsize=15)
    ax_loss.set_xlabel("Epoch", fontsize=15)
    ax_loss.legend(loc="upper right", fontsize=13, frameon=False)

    _plot_matplotlib_metric(
        ax_scores,
        series.get("cs_accuracy", []),
        name="CS accuracy",
        color="#16a34a",
    )
    _plot_matplotlib_metric(
        ax_scores,
        series.get("auroc", []),
        name="AUROC",
        color="#dc2626",
    )
    ax_scores.set_title("CS accuracy and AUROC", loc="left", fontsize=18, fontweight="bold")
    ax_scores.set_ylabel("Score (%)", fontsize=15)
    ax_scores.set_xlabel("Epoch", fontsize=15)
    ax_scores.legend(loc="upper right", fontsize=13, frameon=False)

    for ax in axes:
        ax.grid(True, alpha=0.28, linewidth=0.9)
        ax.tick_params(axis="both", labelsize=13)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#d4d4d8")
        ax.spines["bottom"].set_color("#d4d4d8")

    if series.get("cs_accuracy") or series.get("auroc"):
        values = [p["mean"] for key in ("cs_accuracy", "auroc") for p in series.get(key, [])]
        if values:
            y_min = max(0, min(values) - 2.5)
            y_max = min(100, max(values) + 2.5)
            if y_min < y_max:
                ax_scores.set_ylim(y_min, y_max)

    fig.subplots_adjust(left=0.075, right=0.975, top=0.91, bottom=0.07, hspace=0.38)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _write_average_graph_png(path, label, factor_label, rows):
    series, used_run_count = _aggregate_series(rows)
    if used_run_count <= 0:
        return None, 0

    try:
        _write_average_graph_png_matplotlib(path, label, factor_label, series, used_run_count)
    except Exception:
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
    if datasets == ["imagenet"]:
        return "imagenet"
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


def _artifact_row_label(row):
    parts = [
        str(row.get("method_display") or row.get("method") or ""),
        str(row.get("dataset") or ""),
        f"pool {row.get('pool_base')}{row.get('pool_variant')}",
        str(row.get("model_display") or row.get("model") or ""),
        str(row.get("optimizer_display") or row.get("optimizer") or ""),
        f"epochs {row.get('epochs')}",
        f"bs {row.get('batch_size')}",
        f"lr {row.get('cd_lr')}",
    ]
    momentum = row.get("momentum")
    try:
        if pd.notna(momentum):
            parts.append(f"mom {float(momentum):.3g}")
    except Exception:
        pass
    seed = row.get("seed")
    if seed is not None:
        parts.append(f"seed {seed}")
    return " | ".join(p for p in parts if p)


def _artifact_sort_columns(df):
    preferred = [
        "dataset",
        "method_display",
        "pool_base",
        "pool_variant",
        "model_display",
        "optimizer",
        "epochs",
        "batch_size",
        "cd_lr",
        "momentum",
        "seed",
    ]
    return [col for col in preferred if col in df.columns]


def _render_artifact_graph_groups(df, factor_dim, *, artifact_col, title, empty_message, workspace_key="main_experiments"):
    if artifact_col not in df.columns:
        st.info(empty_message)
        return

    available = df.copy()
    available = available[available[artifact_col].apply(lambda path: bool(path) and Path(str(path)).is_file())].copy()
    if available.empty:
        st.info(empty_message)
        return

    st.markdown(f"### {title}")
    st.caption("Per-run saved artifact images for the current filtered rows.")
    grouped = _factor_groups(available, factor_dim)
    for group_idx, (factor_value, rows) in enumerate(grouped):
        label = _format_dim_value(factor_dim, factor_value)
        group_df = pd.DataFrame(rows)
        sort_cols = _artifact_sort_columns(group_df)
        if sort_cols:
            group_df = group_df.sort_values(sort_cols, kind="stable")
        group_df = group_df.reset_index(drop=True)
        st.markdown(f"#### {GRAPH_DIM_LABELS[factor_dim]}: {label}")
        row_options = list(range(len(group_df)))
        selected_idx = st.selectbox(
            "Run",
            options=row_options,
            format_func=lambda idx: _artifact_row_label(group_df.iloc[idx]),
            key=f"{workspace_key}_{artifact_col}_{factor_dim}_{group_idx}_{_json_safe_cache_value(factor_value)}",
        )
        row = group_df.iloc[int(selected_idx)]
        path = Path(str(row.get(artifact_col)))
        if path.is_file():
            st.caption(_artifact_row_label(row))
            st.image(str(path), use_container_width=True)
        else:
            st.info("The selected run does not have this saved image.")


def _dataset_label(dataset):
    label_map = {
        "cifar10-100": "CIFAR10+100",
        "mnist-emnist": "MNIST+EMNIST",
        "imagenet": "ImageNet-128",
    }
    return label_map.get(str(dataset), str(dataset))


def _dataset_options(df):
    present = {str(value) for value in df.get("dataset", pd.Series(dtype=object)).dropna().tolist()}
    ordered = [dataset for dataset in LARGE_DATASETS_FIXED if dataset in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def _render_graphs(df, workspace_key="main_experiments"):
    visualization = st.radio(
        "Visualization",
        options=["Loss", "Confusion matrix", "Known vs unknown AUROC"],
        horizontal=True,
        key=f"{workspace_key}_graph_visualization",
    )
    if df.empty:
        st.info("No rows matched the current filters.")
        return
    dataset_df = df.copy()
    dataset_options = _dataset_options(dataset_df)
    if dataset_options:
        st.caption(f"Dataset: **{_dataset_label(dataset_options[0])}**")

    graph_factor_dims = [
        (dim, label)
        for dim, label in _graph_factor_dims_for_workspace(workspace_key)
        if dim != "dataset"
    ]
    factor_label = st.radio(
        "Comparison factor",
        options=[label for _, label in graph_factor_dims],
        horizontal=True,
        key=f"{workspace_key}_{visualization}_graph_factor",
    )
    factor_dim = next(dim for dim, label in graph_factor_dims if label == factor_label)
    if visualization == "Loss":
        st.markdown("### Averaged Loss and Scores")
        _render_averaged_loss_graphs(dataset_df, factor_dim, workspace_key=workspace_key)
    elif visualization == "Confusion matrix":
        _render_artifact_graph_groups(
            dataset_df,
            factor_dim,
            artifact_col="confusion_path",
            title="Confusion Matrices",
            empty_message="No confusion matrix images found for the selected dataset and filters.",
            workspace_key=workspace_key,
        )
    else:
        _render_artifact_graph_groups(
            dataset_df,
            factor_dim,
            artifact_col="known_unknown_auroc_matrix_path",
            title="Known vs Unknown AUROC Matrices",
            empty_message="No known-vs-unknown AUROC matrix images found for the selected dataset and filters.",
            workspace_key=workspace_key,
        )
