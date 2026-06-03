"""
Read OSR result JSONs from result_dir and build LaTeX tables.

Directory layout (current):
  result_dir / method / dataset / Known_<classes> / model / optimizer / epochs_<N> / hparams / ... / result_json / results_seed_*.json
  result_dir / method / dataset / <N_known> / <variant> / model / optimizer / epochs_<N> / hparams / ... / result_json / results_seed_*.json
  Legacy grouped trees may include an extra Known_<classes> folder under variant; readers accept both.

Tables:
  - One table per (model, optimizer, metric, known_classes). Epochs are merged (no separate table per epoch).
  - Rows   = methods (vertical)
  - Cols   = dataset (epochs), e.g. mnist (20), cifar10 (100); known classes in table title.
  - Cells  = mean ± std (n seeds) when n > 1; else mean only
  - All tables written to latex_table.txt
"""
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
import re


PAIRWISE_AUROC_PREFIX = "pairwise_auroc_train_"
PAIRWISE_AUROC_POSTHOC_PREFIX = "pairwise_auroc_"
POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")
POSTHOC_METRIC_BASES = ("auroc", "fpr95", "aupr_in", "aupr_out")


def _pairwise_token(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return str(int(value))
    except Exception:
        return str(value)


def pairwise_auroc_metric_key(train_class, test_class):
    return f"{PAIRWISE_AUROC_PREFIX}{_pairwise_token(train_class)}_test_{_pairwise_token(test_class)}"


def pairwise_auroc_posthoc_metric_key(score_name, train_class, test_class):
    return f"{PAIRWISE_AUROC_POSTHOC_PREFIX}{score_name}_train_{_pairwise_token(train_class)}_test_{_pairwise_token(test_class)}"


def parse_pairwise_auroc_metric_key(metric_key):
    if not isinstance(metric_key, str):
        return None
    m2 = re.match(r"^pairwise_auroc_([a-zA-Z0-9_]+)_train_(all|-?\d+)_test_(all|-?\d+)$", metric_key)
    if m2:
        score_name = m2.group(1)
        if score_name in POSTHOC_SCORE_NAMES:
            train_class = m2.group(2)
            test_class = m2.group(3)
            train_class = "all" if train_class == "all" else int(train_class)
            test_class = "all" if test_class == "all" else int(test_class)
            return score_name, train_class, test_class
    m = re.match(r"^pairwise_auroc_train_(all|-?\d+)_test_(all|-?\d+)$", metric_key)
    if not m:
        return None
    train_class = m.group(1)
    test_class = m.group(2)
    train_class = "all" if train_class == "all" else int(train_class)
    test_class = "all" if test_class == "all" else int(test_class)
    return train_class, test_class


def is_pairwise_auroc_metric(metric_key):
    return parse_pairwise_auroc_metric_key(metric_key) is not None


def iter_pairwise_auroc_metric_values(js):
    yield from _iter_pairwise_payload_values(js.get("pairwise_auroc"), None)
    yield from _iter_pairwise_payload_values(js.get("pairwise_auroc_train_all"), None)
    posthoc_payload = js.get("pairwise_auroc_posthoc")
    if isinstance(posthoc_payload, dict):
        for score_name in POSTHOC_SCORE_NAMES:
            yield from _iter_pairwise_payload_values(posthoc_payload.get(score_name), score_name)
    posthoc_train_all = js.get("pairwise_auroc_posthoc_train_all")
    if isinstance(posthoc_train_all, dict):
        for score_name in POSTHOC_SCORE_NAMES:
            yield from _iter_pairwise_payload_values(posthoc_train_all.get(score_name), score_name)


def _iter_pairwise_payload_values(payload, score_name=None):
    if not isinstance(payload, dict):
        return
    train_classes = payload.get("train_classes") or []
    test_classes = payload.get("test_classes") or []
    matrix = payload.get("matrix") or []
    for row_idx, test_class in enumerate(test_classes):
        if row_idx >= len(matrix) or not isinstance(matrix[row_idx], list):
            continue
        row = matrix[row_idx]
        for col_idx, train_class in enumerate(train_classes):
            if col_idx >= len(row):
                continue
            val = row[col_idx]
            if isinstance(val, (int, float)):
                if score_name is None:
                    yield pairwise_auroc_metric_key(train_class, test_class), float(val)
                else:
                    yield pairwise_auroc_posthoc_metric_key(score_name, train_class, test_class), float(val)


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


def _normalize_method_folder_for_layout(method, result_dir):
    """
    Main / HP ablation layouts no longer use a _kplus1 suffix on the top-level method folder
    (integration mode is under hparams/neg_integration_*). Merge legacy paths when loading.

    Also strips _kk and _contrastive suffixes for the same flat workspaces (legacy folder names).
    Negative / SSL ablation trees keep full method folder names so k vs k+1 do not collide.
    """
    rd = str(result_dir or "").replace("\\", "/")
    rd_l = rd.lower()
    flat = (
        "main_experiments" in rd_l
        or "hp_ablation" in rd_l
        or "positive_ablation" in rd_l
        or rd_l.rstrip("/").endswith("hp_ablation")
        or rd_l.rstrip("/").endswith("positive_ablation")
    )
    if not flat or not isinstance(method, str):
        return method
    s = method
    for suffix in ("_contrastive", "_kplus1", "_kk"):
        if s.endswith(suffix):
            return s[: -len(suffix)]
    return s


def _strip_scale_bucket_prefix(rel_parts):
    """Drop leading small/ or large/ when present (matches main_experiments / hp_ablation / negative_ablation layout)."""
    rel = tuple(rel_parts)
    if len(rel) >= 2 and rel[0] in ("small", "large"):
        return rel[1:]
    return rel


def _parse_result_rel_parts(rel_parts):
    """
    Parse saved-result relative path parts for both flat and grouped known-class layouts.
    """
    rel = _strip_scale_bucket_prefix(rel_parts)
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


def _parse_numeric_suffix(token: str, prefix: str):
    """Parse '<prefix><number>' tokens like 'weight_decay_0.0001'."""
    if not isinstance(token, str) or not token.startswith(prefix):
        return None
    raw = token[len(prefix):].strip()
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _extract_hparams_from_rel_parts(rel_parts):
    """
    Best-effort extraction of HP metadata from path tokens.
    Supports segments such as:
      batch_size_16, lr_0.001, weight_decay_0, momentum_0.9
    """
    out = {
        "batch_size": None,
        "cd_lr": None,
        "weight_decay": None,
        "momentum": None,
    }
    for part in rel_parts:
        if not isinstance(part, str):
            continue
        if out["batch_size"] is None and part.startswith("batch_size_"):
            m = re.match(r"^batch_size_(\d+)$", part)
            if m:
                out["batch_size"] = int(m.group(1))
            continue
        if out["cd_lr"] is None and part.startswith("lr_"):
            out["cd_lr"] = _parse_numeric_suffix(part, "lr_")
            continue
        if out["weight_decay"] is None and part.startswith("weight_decay_"):
            out["weight_decay"] = _parse_numeric_suffix(part, "weight_decay_")
            continue
        if out["momentum"] is None and part.startswith("momentum_"):
            out["momentum"] = _parse_numeric_suffix(part, "momentum_")
            continue
    return out


def load_all_results(result_dir: str = "results/main_experiments"):
    """
    Scan result_dir recursively for result_json/results_seed_*.json.

    Returns:
      data[(model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum)]
          [(method, dataset, known_folder)][metric] = list of values (over seeds)
    """
    result_path = Path(result_dir)
    if not result_path.is_dir():
        return {}

    # (model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum)
    #   -> (method, dataset, known_folder) -> metric -> list of values
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for json_path in result_path.rglob("result_json/results_seed_*.json"):
        try:
            rel = json_path.relative_to(result_path).parts
            parsed = _parse_result_rel_parts(rel)
            if parsed is None:
                continue
            method, dataset, known_folder, model, optimizer, epochs_folder = parsed
            method = _normalize_method_folder_for_layout(method, result_dir)

            try:
                epochs = int(epochs_folder.replace("epochs_", ""))
            except ValueError:
                continue

            with open(json_path, "r") as f:
                js = json.load(f)

            hp_from_path = _extract_hparams_from_rel_parts(rel)
            batch_size = js.get("batch_size", hp_from_path["batch_size"])
            cd_lr = js.get("cd_lr", hp_from_path["cd_lr"])
            weight_decay = js.get("weight_decay", hp_from_path["weight_decay"])
            momentum = js.get("momentum", hp_from_path["momentum"])
            config_key = (model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum)
            row_col_key = (method, dataset, known_folder)

            metric_keys = (
                "cs_accuracy",
                "os_accuracy",
                "unknown_accuracy",
                "auroc",
                "auroc_mls",
                "auroc_msp",
                "auroc_energy",
                "auroc_mds",
                "aupr_in",
                "aupr_out",
                "aupr_in_mls",
                "aupr_in_msp",
                "aupr_in_energy",
                "aupr_in_mds",
                "aupr_out_mls",
                "aupr_out_msp",
                "aupr_out_energy",
                "aupr_out_mds",
                "oscr",
                "fpr95",
                "fpr95_mls",
                "fpr95_msp",
                "fpr95_energy",
                "fpr95_mds",
                "os_accuracy_bls",
                "os_accuracy_evt",
                "unknown_accuracy_bls",
                "unknown_accuracy_evt",
            )
            for key in metric_keys:
                val = metric_value_from_result_json(js, key)
                if val is not None:
                    data[config_key][row_col_key][key].append(val)
            for key, val in iter_pairwise_auroc_metric_values(js):
                data[config_key][row_col_key][key].append(val)
        except Exception as e:
            print(f"Skip {json_path}: {e}")
            continue

    return dict(data)


def metric_value_from_result_json(js: dict, metric_key: str):
    """Extract one metric from a results_seed JSON using canonical keys only."""

    def _f(v):
        return float(v) if isinstance(v, (int, float)) else None

    if metric_key == "cs_accuracy":
        return _f(js.get("cs_accuracy"))
    if metric_key == "os_accuracy":
        return _f(js.get("os_accuracy"))
    if metric_key == "unknown_accuracy":
        if "os_accuracy" in js or "cs_accuracy" in js:
            return _f(js.get("unknown_accuracy"))
        return None
    if metric_key == "os_accuracy_bls":
        return _f(js.get("os_accuracy_bls"))
    if metric_key == "os_accuracy_evt":
        return _f(js.get("os_accuracy_evt"))
    if metric_key == "unknown_accuracy_bls":
        if "os_accuracy_bls" in js:
            return _f(js.get("unknown_accuracy_bls"))
        return None
    if metric_key == "unknown_accuracy_evt":
        if "os_accuracy_evt" in js:
            return _f(js.get("unknown_accuracy_evt"))
        return None
    posthoc = _posthoc_metric_from_key(js, metric_key)
    if posthoc is not None:
        return posthoc
    pair = parse_pairwise_auroc_metric_key(metric_key)
    if pair is not None:
        if len(pair) == 3:
            score_name, train_class, test_class = pair
            target_key = pairwise_auroc_posthoc_metric_key(score_name, train_class, test_class)
        else:
            train_class, test_class = pair
            target_key = pairwise_auroc_metric_key(train_class, test_class)
        for key, val in iter_pairwise_auroc_metric_values(js):
            if key == target_key:
                return val
        return None
    return _f(js.get(metric_key))


def _posthoc_metric_from_key(js: dict, metric_key: str):
    if not isinstance(metric_key, str):
        return None
    posthoc = js.get("posthoc_metrics")
    if not isinstance(posthoc, dict):
        return None
    for base in POSTHOC_METRIC_BASES:
        prefix = f"{base}_"
        if not metric_key.startswith(prefix):
            continue
        score_name = metric_key[len(prefix):]
        if score_name not in POSTHOC_SCORE_NAMES:
            continue
        payload = posthoc.get(score_name)
        if isinstance(payload, dict):
            val = payload.get(base)
            return float(val) if isinstance(val, (int, float)) else None
    return None


def aggregate_seeds(values):
    """Return (mean, std, n) for a list of values. n = number of seeds; std=0 if n<=1."""
    if not values:
        return None, None, 0
    arr = np.array(values, dtype=float)
    n = int(len(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr)) if n > 1 else 0.0
    return mean, std, n


def unpack_aggregate_seeds(values):
    """Return (mean, std, n); accepts aggregate_seeds output whether it is 2- or 3-tuple (older installs)."""
    out = aggregate_seeds(values)
    if isinstance(out, (tuple, list)) and len(out) == 3:
        return out[0], out[1], out[2]
    if isinstance(out, (tuple, list)) and len(out) == 2:
        mean, std = out
        n = len(values) if values else 0
        return mean, std, n
    return None, None, 0


def format_mean_std_cell(mean, std, n, decimals=2):
    """
    Format a results table cell: mean only if n<=1; otherwise mean ± std (n seeds).
    """
    if mean is None:
        return "—"
    fmt = f"{{:.{decimals}f}}"
    mstr = fmt.format(mean)
    if n is not None and n > 1:
        sstr = fmt.format(std if std is not None else 0.0)
        return f"{mstr} ± {sstr} (n={n})"
    return mstr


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
            mean, _, _ = unpack_aggregate_seeds(vals)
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
            mean, std, n = unpack_aggregate_seeds(vals)
            if mean is None:
                cell = "x"
            else:
                if n > 1:
                    val_str = f"{mean:.2f} $\\pm$ {std:.2f} \\,(n={n})"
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

    # CS accuracy and AUROC tables; SimpleCNN2 only; adam and sgd only
    MODEL_FILTER = "SimpleCNN2"
    OPTIMIZER_FILTER = ("adam", "sgd")
    metrics_info = [
        ("cs_accuracy", "CS accuracy (closed-set, \\%)"),
        ("auroc", "AUROC"),
    ]

    all_lines = []
    # First all CS-accuracy tables, then all AUROC tables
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
