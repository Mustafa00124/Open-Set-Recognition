"""
Shared analytics helpers: dataset labels, metric direction, formatting, and table styling.
Used by the Results & Analytics page and the Insights module.
"""
import pandas as pd
import numpy as np

SMALL_DATASETS_FIXED = []
LARGE_DATASETS_FIXED = ["cifar10-100", "mnist-emnist", "imagenet"]
ALL_DATASETS_FIXED = SMALL_DATASETS_FIXED + LARGE_DATASETS_FIXED
DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "mnist-emnist": "MNIST+Letters",
    "fashion-mnist": "FMNIST",
    "cifar10": "CIF10",
    "cifar10-100": "C10+100",
    "cifar100": "CIF100",
    "svhn": "SVHN",
    "tiny-imagenet": "TinyIm",
    "imagenet": "ImageNet-64",
}

METHOD_DISPLAY_ORDER = ["Basic", "Positive", "Negative", "Combined"]
MODEL_DISPLAY_ORDER = [
    "SimpleCNN",
    "SimpleCNN2",
    "SimpleCNN3",
    "SimpleCNN4",
    "SimpleCNN5",
    "SimpleCNNImageNet",
    "SimpleCNN2ImageNet",
    "SimpleCNN3ImageNet",
    "SimpleCNN4ImageNet",
    "SimpleCNN5ImageNet",
    "VGG11BN",
    "VGG13BN",
    "VGG16BN",
    "ResNet18Custom",
    "ResNet34Custom",
    "ResNet50Custom",
]


def canonical_epoch_for_dataset(dataset: str) -> int:
    """
    Single training length per dataset for Results & Analytics tables (not combinatorial across epochs).
    CIFAR-10 uses 100; MNIST, FMNIST, and SVHN use 20. Other datasets default to 100.
    """
    d = str(dataset).strip()
    if d in ("cifar10", "cifar10-100"):
        return 100
    if d in ("mnist", "mnist-emnist", "emnist", "fashion-mnist", "svhn"):
        return 20
    if d == "cifar100":
        return 100
    if d == "tiny-imagenet":
        return 100
    if d == "imagenet":
        return 100
    return 100

# Hyperparameter pill presets — keep in sync with `home.py` experiment sidebar (batch/LR/WD/momentum/epochs).
SIDEBAR_HP_BATCH_SIZES = (16, 32, 64, 128, 256)
SIDEBAR_HP_LR_PRESETS = (0.1, 0.01, 0.001, 0.0001)
SIDEBAR_HP_WEIGHT_DECAY = (0.0, 1e-6, 1e-5, 1e-4, 1e-3)
SIDEBAR_HP_MOMENTUM_SGD = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SIDEBAR_HP_EPOCHS_PRESETS = (1, 20, 100)


def merge_int_hp_presets_with_discovered(presets, discovered):
    """Presets in home order, then sorted extra ints from results (e.g. custom batch or epochs)."""
    preset_list = [int(p) for p in presets]
    s = set(preset_list)
    extras = sorted({int(x) for x in discovered if x is not None} - s)
    return preset_list + extras


def merge_float_hp_presets_with_discovered(presets, discovered, atol=1e-9):
    """Presets in home order, then sorted extra floats from results not near any preset."""
    preset_list = [float(p) for p in presets]

    def near_preset(fx):
        return any(abs(fx - p) <= atol for p in preset_list)

    extra = []
    for x in discovered or []:
        if x is None:
            continue
        fx = float(x)
        if near_preset(fx):
            continue
        if any(abs(fx - e) <= atol for e in extra):
            continue
        extra.append(fx)
    extra.sort()
    return preset_list + extra


def metric_is_lower_better(metric_key):
    return metric_key in {"fpr95"}


def metric_direction_word(metric_key):
    return "lowest" if metric_is_lower_better(metric_key) else "highest"


def sort_metric_df(df, metric_key, score_col="mean_score"):
    ascending = metric_is_lower_better(metric_key)
    return df.sort_values(by=[score_col], ascending=ascending, kind="mergesort")


def sort_key_for_order(value, order, transform=None):
    """Return a stable sort key for values that should follow a custom reference order."""
    ref = transform(value) if transform is not None else value
    order_map = order if isinstance(order, dict) else {v: i for i, v in enumerate(order)}
    idx = order_map.get(ref, len(order_map))
    return (idx, str(ref))


def _is_auroc_like_metric(metric_key: str):
    return metric_key == "auroc" or str(metric_key).startswith("pairwise_auroc_train_")


def metric_value_for_display(metric_key: str, value):
    """Scale stored metrics for dashboard display only. AUROC is stored in [0, 1]; show as [0, 100] like accuracies."""
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    if _is_auroc_like_metric(metric_key):
        return x * 100.0
    return x


def format_metric_value(metric_key, value):
    if value is None:
        return "—"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(x):
        return "—"
    v = metric_value_for_display(metric_key, x)
    if v is None:
        return "—"
    if metric_key in {"aupr_in", "aupr_out", "oscr", "fpr95"}:
        return f"{v:.4f}"
    if _is_auroc_like_metric(metric_key):
        return f"{v:.2f}"
    return f"{v:.2f}"


def format_run_cell_mean_std(metric_key, mean, std, n, decimals=2):
    """
    Results-table cell: mean, or mean ± std (n seeds) for the dashboard.
    When *metric_key* is AUROC-like, scale mean and std by 100 (display only; JSON stays [0,1]).
    """
    if mean is None:
        return "—"
    scale = 100.0 if _is_auroc_like_metric(metric_key) else 1.0
    try:
        m = float(mean) * scale
    except (TypeError, ValueError):
        return "—"
    fmt = f"{{:.{decimals}f}}"
    mstr = fmt.format(m)
    if n is not None and n > 1:
        try:
            s = float(std if std is not None else 0.0) * scale
        except (TypeError, ValueError):
            s = 0.0
        sstr = fmt.format(s)
        return f"{mstr} ± {sstr} (n={n})"
    return mstr


def format_lr_value(value):
    if value is None:
        return "—"
    try:
        return f"{float(value):.2e}"
    except Exception:
        return str(value)


def accent_value(value):
    return f":orange[**{value}**]"


def style_pvals(df, p_col="PR(>F)"):
    def _color(v):
        try:
            x = float(v)
        except Exception:
            return ""
        return "color: #16a34a; font-weight: 600;" if x < 0.05 else "color: #dc2626; font-weight: 600;"

    if p_col in df.columns:
        return df.style.map(_color, subset=[p_col])
    return df.style
