"""
Read OSR result JSONs from result_dir and build LaTeX tables.

Directory layout (current):
  result_dir / method / dataset / Known_<classes> / model / optimizer / epochs_<N> / result_json / results_seed_*.json
  result_dir / method / dataset / <group> / <variant> / Known_<classes> / model / optimizer / epochs_<N> / result_json / results_seed_*.json

Tables:
  - One table per (model, optimizer, metric, known_classes). Epochs are merged (no separate table per epoch).
  - Rows   = methods (vertical)
  - Cols   = dataset (epochs), e.g. mnist (20), cifar10 (100); known classes in table title.
  - Cells  = mean ± std over seeds for that metric
  - All tables written to latex_table.txt
"""
import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def _escape_tex(s: str) -> str:
    """Escape LaTeX-sensitive characters in a simple way (underscores for now)."""
    return s.replace("_", r"\_")


def _method_sort_key(method: str):
    """
    Custom ordering:
      1) 'none' (no positives/negatives)
      2) other methods that are not 'both_*'
      3) 'both_*' methods
    """
    if method == "none":
        return (0, method)
    if method.startswith("both_"):
        return (2, method)
    return (1, method)


def _parse_result_rel_parts(rel_parts):
    """
    Parse saved-result relative path parts for both flat and grouped known-class layouts.
    """
    rel = tuple(rel_parts)
    if len(rel) < 8:
        return None
    epochs_idx = None
    for i, part in enumerate(rel):
        if str(part).startswith("epochs_"):
            epochs_idx = i
            break
    if epochs_idx is None or epochs_idx < 5:
        return None
    method = rel[0]
    dataset = rel[1]
    model = rel[epochs_idx - 2]
    optimizer = rel[epochs_idx - 1]
    known_parts = rel[2:epochs_idx - 2]
    if not known_parts:
        return None
    known_folder = "/".join(known_parts)
    epochs_folder = rel[epochs_idx]
    return method, dataset, known_folder, model, optimizer, epochs_folder


def _known_folder_leaf(known_folder: str) -> str:
    """Return trailing Known_* segment when present."""
    if not known_folder:
        return known_folder
    parts = str(known_folder).replace("\\", "/").split("/")
    for part in reversed(parts):
        if part.startswith("Known_"):
            return part
    return parts[-1] if parts else known_folder


def load_all_results(result_dir: str = "results/main_experiments"):
    """
    Scan result_dir recursively for result_json/results_seed_*.json.

    Returns:
      data[(model, optimizer, epochs)][(method, dataset, known_folder)][metric] = list of values (over seeds)
    """
    result_path = Path(result_dir)
    if not result_path.is_dir():
        return {}

    # (model, optimizer, epochs) -> (method, dataset, known_folder) -> metric -> list of values
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for json_path in result_path.rglob("result_json/results_seed_*.json"):
        try:
            rel = json_path.relative_to(result_path).parts
            parsed = _parse_result_rel_parts(rel)
            if parsed is None:
                continue
            method, dataset, known_folder, model, optimizer, epochs_folder = parsed

            try:
                epochs = int(epochs_folder.replace("epochs_", ""))
            except ValueError:
                continue

            with open(json_path, "r") as f:
                js = json.load(f)

            batch_size = js.get("batch_size")
            cd_lr = js.get("cd_lr")
            config_key = (model, optimizer, epochs, batch_size, cd_lr)
            row_col_key = (method, dataset, known_folder)

            # Metrics saved by main.py (known_accuracy, auroc, aupr_in, aupr_out, unknown_accuracy, BLS, EVT, oscr, fpr95)
            metric_keys = (
                "known_accuracy", "auroc", "aupr_in", "aupr_out", "unknown_accuracy",
                "unknown_accuracy_bls", "unknown_accuracy_evt", "oscr", "fpr95",
            )
            for key in metric_keys:
                val = js.get(key)
                if isinstance(val, (int, float)):
                    data[config_key][row_col_key][key].append(float(val))
        except Exception as e:
            print(f"Skip {json_path}: {e}")
            continue

    return dict(data)


def aggregate_seeds(values):
    """Return (mean, std) for a list of values. std=0 if single value."""
    if not values:
        return None, None
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr)) if len(arr) > 1 else 0.0
    return mean, std


def _known_folder_to_title(known_folder: str) -> str:
    """Format flat or grouped known-folder keys for UI/table titles."""
    if not known_folder:
        return known_folder
    parts = str(known_folder).replace("\\", "/").split("/")
    leaf = _known_folder_leaf(known_folder)
    label = leaf
    if leaf.startswith("Known_"):
        label = leaf.replace("Known_", "", 1).replace("_", ", ")
    prefix = " / ".join(parts[:-1]).replace("_", " ")
    return f"{prefix} / {label}" if prefix else label


def discover_configs(data):
    """
    From loaded data, return (model, optimizer) -> { methods, by_known }
    where by_known[known_folder] = sorted list of (dataset, epochs). Merges across epochs.
    """
    configs = {}
    for cfg_key, key_metrics in data.items():
        if len(cfg_key) >= 3:
            model, optimizer, epochs = cfg_key[:3]
        else:
            continue
        # Group by (model, optimizer) only
        key = (model, optimizer)
        if key not in configs:
            configs[key] = {"methods": set(), "by_known": defaultdict(set)}
        methods = configs[key]["methods"]
        by_known = configs[key]["by_known"]
        for (method, dataset, known_folder) in key_metrics:
            if any(key_metrics[(method, dataset, known_folder)].values()):
                methods.add(method)
                by_known[known_folder].add((dataset, epochs))
        # Don't add empty configs here; we'll normalize below
    # Normalize: sort by_known values (dataset, epochs) e.g. (cifar10, 100) before (mnist, 20) by dataset then epochs
    result = {}
    for (model, optimizer), cfg in configs.items():
        if not cfg["methods"] or not cfg["by_known"]:
            continue
        result[(model, optimizer)] = {
            "methods": sorted(cfg["methods"]),
            "by_known": {
                kf: sorted(cfg["by_known"][kf], key=lambda x: (x[0], x[1]))
                for kf in sorted(cfg["by_known"].keys())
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
    """
    Build LaTeX table lines for one (model, optimizer, metric, known set). Epochs merged.

    data_config: dict (method, dataset, epochs) -> metric -> list of values (one known set only)
    methods_order: sorted list of methods (rows)
    columns_order: sorted list of (dataset, epochs) for column headers, e.g. [("mnist", 20), ("cifar10", 100)]
    known_classes_title: e.g. "0, 1, 2, 3, 4" for table caption
    """
    if not methods_order or not columns_order:
        return []

    # Apply custom method ordering
    methods_order = sorted(methods_order, key=_method_sort_key)

    # Column spec: Method + one column per (dataset, epochs)
    col_spec = "|l|" + "c|" * len(columns_order)
    header_cells = ["\\textbf{Method}"]
    for (dataset, epochs) in columns_order:
        header_cells.append(f"\\textbf{{{_escape_tex(dataset)} ({epochs})}}")

    # First pass: find column-wise maxima to bold best values
    col_max = [None] * len(columns_order)
    for col_idx, (dataset, epochs) in enumerate(columns_order):
        best = None
        for method in methods_order:
            vals = data_config.get((method, dataset, epochs), {}).get(metric, [])
            mean, _ = aggregate_seeds(vals)
            if mean is None:
                continue
            if best is None or mean > best:
                best = mean
        col_max[col_idx] = best

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(
        f"\\caption{{{metric_label} --- Known classes: {_escape_tex(known_classes_title)}. "
        f"Model: {model}, optimizer={_escape_tex(optimizer)}.}}"
    )
    lines.append(r"\begin{tabular}{" + col_spec + r"}")
    lines.append(r"\hline")
    lines.append(" & ".join(header_cells) + r" \\")
    lines.append(r"\hline")

    for method in methods_order:
        row_cells = [f"{_escape_tex(method)}"]
        for col_idx, (dataset, epochs) in enumerate(columns_order):
            vals = data_config.get((method, dataset, epochs), {}).get(metric, [])
            mean, std = aggregate_seeds(vals)
            if mean is None:
                cell = "x"
            else:
                if std > 0:
                    val_str = f"{mean:.2f} $\\pm$ {std:.2f}"
                else:
                    val_str = f"{mean:.2f}"
                if col_max[col_idx] is not None and mean == col_max[col_idx]:
                    cell = f"\\textbf{{{val_str}}}"
                else:
                    cell = val_str
            row_cells.append(cell)
        lines.append(" & ".join(row_cells) + r" \\")
        lines.append(r"\hline")

    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")  # blank line between tables
    return lines


def main():
    import os

    result_dir = os.environ.get("RESULT_DIR", "results/main_experiments")

    data = load_all_results(result_dir)
    if not data:
        print(f"No result JSONs found under {result_dir}. Expected structure:")
        print(
            "  result_dir / method / dataset / Known_<classes> / model / optimizer / epochs_<N> / result_json / results_seed_*.json"
        )
        print(
            "  result_dir / method / dataset / <group> / <variant> / Known_<classes> / model / optimizer / epochs_<N> / result_json / results_seed_*.json"
        )
        return

    configs = discover_configs(data)
    if not configs:
        print("No configurations with data found.")
        return

    # Only known_accuracy and AUROC tables; SimpleCNN2 only; adam and sgd only
    MODEL_FILTER = "SimpleCNN2"
    OPTIMIZER_FILTER = ("adam", "sgd")
    metrics_info = [
        ("known_accuracy", "Known-class accuracy (\\%)"),
        ("auroc", "AUROC"),
    ]

    all_lines = []
    # First all known_accuracy tables, then all AUROC tables
    for metric_key, metric_label in metrics_info:
        # Sort configs by (model, optimizer); filter to SimpleCNN2, adam/sgd
        for (model, optimizer) in sorted(configs.keys(), key=lambda x: (x[0], x[1])):
            if model != MODEL_FILTER or optimizer not in OPTIMIZER_FILTER:
                continue
            methods = configs[(model, optimizer)]["methods"]
            by_known = configs[(model, optimizer)]["by_known"]
            # Aggregate data from all epochs for this (model, optimizer)
            data_config_per_known = {}  # known_folder -> (method, dataset, epochs) -> metrics
            for (m, o, epochs), key_metrics in data.items():
                if (m, o) != (model, optimizer):
                    continue
                for (method, dataset, known_folder), metrics in key_metrics.items():
                    if known_folder not in data_config_per_known:
                        data_config_per_known[known_folder] = {}
                    data_config_per_known[known_folder][(method, dataset, epochs)] = metrics

            for known_folder, columns_order in by_known.items():
                data_config = data_config_per_known.get(known_folder, {})
                known_classes_title = _known_folder_to_title(known_folder)

                table_lines = build_latex_table_for_config(
                    data_config,
                    metric_key,
                    metric_label,
                    methods,
                    columns_order,
                    model,
                    optimizer,
                    known_classes_title,
                )
                if table_lines:
                    all_lines.extend(table_lines)

    if not all_lines:
        print("No tables generated (no metrics found).")
        return

    out_path = Path("latex_table.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(all_lines))
    print(f"Wrote LaTeX tables to {out_path}")


if __name__ == "__main__":
    main()
