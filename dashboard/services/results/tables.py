"""LaTeX and legacy table-building helpers for result dictionaries.

This module keeps table export logic outside Streamlit. It supports the old
full-file LaTeX generation workflow from result dictionaries and also provides
small, reusable DataFrame-to-LaTeX helpers for per-table exports in the Results
dashboard.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from dashboard.services.results.metrics import unpack_aggregate_seeds
from dashboard.services.results.paths import known_folder_leaf


def latex_escape(value) -> str:
    """Escape common LaTeX-sensitive characters for table text."""
    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def escape_tex(s: str) -> str:
    """Escape LaTeX-sensitive characters in simple table labels."""
    return latex_escape(s)


def flatten_column_label(column) -> str:
    """Return a readable single-line label for normal or MultiIndex columns."""
    if isinstance(column, tuple):
        return " / ".join(str(part) for part in column if str(part) != "")
    return str(column)


def dataframe_to_latex_table(df, *, caption=None, label=None, align=None, bold_cells=None):
    """
    Convert a display DataFrame into a copyable LaTeX table.

    The function uses the already-rendered DataFrame values, so it works for
    normal tables, summary tables, grouped MultiIndex columns, and diagnostic
    tables without needing metric-specific knowledge. ``bold_cells`` is an
    optional set of ``(row_index, column_index)`` display positions that should
    be wrapped in ``\\textbf{...}``, typically copied from a pandas Styler.
    """
    if df is None or df.empty:
        return ""
    display_df = df.copy()
    headers = [flatten_column_label(col) for col in display_df.columns]
    col_spec = align or ("l" + "c" * max(0, len(headers) - 1))
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
    ]
    if caption:
        lines.append(f"\\caption{{{latex_escape(caption)}}}")
    if label:
        lines.append(f"\\label{{{latex_escape(label)}}}")
    lines.extend(
        [
            r"\begin{tabular}{" + col_spec + r"}",
            r"\hline",
            " & ".join(latex_escape(header) for header in headers) + r" \\",
            r"\hline",
        ]
    )
    bold_cells = set(bold_cells or [])
    for row_pos, (_idx, row) in enumerate(display_df.iterrows()):
        cells = []
        for col_pos, col in enumerate(display_df.columns):
            value = row[col]
            cell = "-" if value is None else latex_escape(value)
            if (row_pos, col_pos) in bold_cells and cell != "-":
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)



def method_sort_key(method: str):
    if method == "none":
        return (0, method)
    if str(method).startswith("both_"):
        return (2, method)
    return (1, method)


def known_folder_to_title(known_folder: str) -> str:
    """Format flat or grouped known-folder keys for UI/table titles."""
    if not known_folder:
        return known_folder
    parts = str(known_folder).replace("\\", "/").split("/")
    leaf = known_folder_leaf(known_folder)
    label = leaf
    if leaf.startswith("Known_"):
        label = leaf.replace("Known_", "", 1).replace("_", ", ")
    prefix = " / ".join(parts[:-1]).replace("_", " ")
    return f"{prefix} / {label}" if prefix else label


def discover_configs(data):
    """
    From loaded data, return (model, optimizer) -> {methods, by_known}.

    by_known[known_folder] is a sorted list of (dataset, epochs). Epochs are
    merged at the model/optimizer discovery level.
    """
    configs = {}
    for cfg_key, key_metrics in data.items():
        if len(cfg_key) < 3:
            continue
        model, optimizer, epochs = cfg_key[:3]
        key = (model, optimizer)
        if key not in configs:
            configs[key] = {"methods": set(), "by_known": defaultdict(set)}
        for (method, dataset, known_folder) in key_metrics:
            if any(key_metrics[(method, dataset, known_folder)].values()):
                configs[key]["methods"].add(method)
                configs[key]["by_known"][known_folder].add((dataset, epochs))

    result = {}
    for (model, optimizer), cfg in configs.items():
        if not cfg["methods"] or not cfg["by_known"]:
            continue
        result[(model, optimizer)] = {
            "methods": sorted(cfg["methods"]),
            "by_known": {
                known_folder: sorted(cfg["by_known"][known_folder], key=lambda item: (item[0], item[1]))
                for known_folder in sorted(cfg["by_known"].keys())
            },
        }
    return result


def build_latex_table_for_config(
    data_config,
    metric: str,
    metric_label: str,
    methods_order,
    columns_order,
    model: str,
    optimizer: str,
    known_classes_title: str,
):
    """Build LaTeX table lines for one model/optimizer/metric/known-set config."""
    if not methods_order or not columns_order:
        return []

    methods_order = sorted(methods_order, key=method_sort_key)
    col_spec = "|l|" + "c|" * len(columns_order)
    header_cells = ["\\textbf{Method}"]
    for dataset, epochs in columns_order:
        header_cells.append(f"\\textbf{{{escape_tex(dataset)} ({epochs})}}")

    col_max = [None] * len(columns_order)
    for col_idx, (dataset, epochs) in enumerate(columns_order):
        best = None
        for method in methods_order:
            vals = data_config.get((method, dataset, epochs), {}).get(metric, [])
            mean, _, _ = unpack_aggregate_seeds(vals)
            if mean is None:
                continue
            if best is None or mean > best:
                best = mean
        col_max[col_idx] = best

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        f"\\caption{{{metric_label} --- Known classes: {escape_tex(known_classes_title)}. "
        f"Model: {model}, optimizer={escape_tex(optimizer)}.}}",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\hline",
        " & ".join(header_cells) + r" \\",
        r"\hline",
    ]

    for method in methods_order:
        row_cells = [escape_tex(method)]
        for col_idx, (dataset, epochs) in enumerate(columns_order):
            vals = data_config.get((method, dataset, epochs), {}).get(metric, [])
            mean, std, n = unpack_aggregate_seeds(vals)
            if mean is None:
                cell = "x"
            else:
                val_str = f"{mean:.2f} $\\pm$ {std:.2f} \\,(n={n})" if n > 1 else f"{mean:.2f}"
                cell = f"\\textbf{{{val_str}}}" if col_max[col_idx] is not None and mean == col_max[col_idx] else val_str
            row_cells.append(cell)
        lines.append(" & ".join(row_cells) + r" \\")
        lines.append(r"\hline")

    lines.extend([r"\end{tabular}", r"\end{table}", ""])
    return lines


def write_default_latex_tables(
    data,
    *,
    out_path: Path | str = "latex_table.txt",
    model_filter: str = "SimpleCNN2",
    optimizer_filter=("adam", "sgd"),
    metrics_info=(("cs_accuracy", "CS accuracy (closed-set, \\%)"), ("auroc", "AUROC")),
):
    """Write the legacy LaTeX table output."""
    configs = discover_configs(data)
    all_lines = []
    for metric_key, metric_label in metrics_info:
        for model, optimizer in sorted(configs.keys(), key=lambda item: (item[0], item[1])):
            if model != model_filter or optimizer not in optimizer_filter:
                continue
            methods = configs[(model, optimizer)]["methods"]
            by_known = configs[(model, optimizer)]["by_known"]
            data_config_per_known = {}
            for cfg_key, key_metrics in data.items():
                if len(cfg_key) < 3:
                    continue
                m, o, epochs = cfg_key[:3]
                if (m, o) != (model, optimizer):
                    continue
                for (method, dataset, known_folder), metrics in key_metrics.items():
                    data_config_per_known.setdefault(known_folder, {})[(method, dataset, epochs)] = metrics
            for known_folder, columns_order in by_known.items():
                table_lines = build_latex_table_for_config(
                    data_config_per_known.get(known_folder, {}),
                    metric_key,
                    metric_label,
                    methods,
                    columns_order,
                    model,
                    optimizer,
                    known_folder_to_title(known_folder),
                )
                all_lines.extend(table_lines)
    if not all_lines:
        return False
    out = Path(out_path)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines))
    return True


def main():
    """CLI-compatible entrypoint for writing the legacy LaTeX table file."""
    import os

    from dashboard.services.results.loading import load_all_results

    result_dir = os.environ.get("RESULT_DIR", "results/main_experiments")
    data = load_all_results(result_dir)
    if not data:
        print(f"No result JSONs found under {result_dir}. Expected structure:")
        print(
            "  result_dir / method / dataset / Known_<classes> / model / optimizer / "
            "epochs_<N> / result_json / results_seed_*.json"
        )
        print(
            "  result_dir / method / dataset / <group> / <variant> / Known_<classes> / "
            "model / optimizer / epochs_<N> / result_json / results_seed_*.json"
        )
        return

    configs = discover_configs(data)
    if not configs:
        print("No configurations with data found.")
        return

    if not write_default_latex_tables(data):
        print("No tables generated (no metrics found).")
        return
    print("Wrote LaTeX tables to latex_table.txt")


_escape_tex = escape_tex
_method_sort_key = method_sort_key
_known_folder_to_title = known_folder_to_title


if __name__ == "__main__":
    main()
