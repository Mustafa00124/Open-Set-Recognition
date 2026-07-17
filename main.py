"""
Centralized Open Set Recognition (OSR).

Train on a subset of classes (known_classes). Unknown = all other classes.
Methods: none (baseline), pos (positive only), n_<types> (negative only), b_<types> (both). Types: cp, f, fup, sh, ssh.
  - none: baseline (no augmentations).
  - negative_<types>: only negative augmentations, e.g. negative_cutpaste_fgsm. Positive aug = none.
  - positive_<aug>: only positive (no negatives). Use pos/p_ra for paired RandAugment, p_legacy for old single-view RandAugment.
  - pos: positive only (paired RandAugment), no config. n_<types> / b_<types>: negative or both; only negative types after underscore (cp, f, fup, sh, ssh).

Evaluation: (1) accuracy on unknown classes (rejection rate), (2) AUROC from energy/unknownness scores.
"""
import os
# Allow duplicate OpenMP runtime (e.g. PyTorch + NumPy) to avoid crash before saving results
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataloading.dataloader import (
    get_osr_centralized_loaders,
    num_classes_total_for_dataset,
    num_eval_label_space_for_dataset,
)
from dataloading.imagenet_manifest import IMAGENET_KNOWN_CLASSES
from study.known_layouts import get_known_path_parts
from study.known_layouts import describe_class_name
from models.models import (
    SimpleCNN,
    SimpleCNN2,
    SimpleCNN3,
    SimpleCNN4,
    SimpleCNN5,
    SimpleCNNImageNet,
    SimpleCNN2ImageNet,
    SimpleCNN3ImageNet,
    SimpleCNN4ImageNet,
    SimpleCNN5ImageNet,
    VGG11BN,
    VGG13BN,
    VGG16BN,
    ResNet18Custom,
    ResNet34Custom,
    ResNet50Custom,
)
from methods.algorithms import (
    train_osr_centralized,
    parse_negative_method,
)
from eval.evaluation import copy_extended_eval_metrics_to_results_out, evaluate_centralized_osr
from methods.augmentations.custom_negatives import generate_permutations


# Short positive token -> internal name for get_transform (positive aug)
POS_SHORT_TO_INTERNAL = {
    "ra": "pair:rand-augment",
    "ra2": "pair:rand-augment-v2",
    "ra3": "pair:rand-augment-v3",
    "ra4": "pair:rand-augment-v4",
    "ra5": "pair:rand-augment-v5",
    "legacy": "rand-augment",
    "original": "rand-augment",
    "duplicate": "pair:duplicate",
    "rot": "pair:rotate",
    "rotate": "pair:rotate",
    "tx": "pair:translate-x",
    "translate_x": "pair:translate-x",
    "translate-x": "pair:translate-x",
    "ty": "pair:translate-y",
    "translate_y": "pair:translate-y",
    "translate-y": "pair:translate-y",
    "translate": "pair:translate",
    "rt": "pair:rotate-translate",
    "rotate_translate": "pair:rotate-translate",
    "rotate-translate": "pair:rotate-translate",
    "autocontrast": "pair:autocontrast",
    "auto_contrast": "pair:autocontrast",
    "auto-contrast": "pair:autocontrast",
    "equalize": "pair:equalize",
    "invert": "pair:invert",
    "posterize": "pair:posterize",
    "solarize": "pair:solarize",
    "solarize_add": "pair:solarize-add",
    "solarize-add": "pair:solarize-add",
    "color": "pair:color",
    "contrast": "pair:contrast",
    "brightness": "pair:brightness",
    "sharpness": "pair:sharpness",
    "shear": "pair:shear",
    "shear_x": "pair:shear-x",
    "shear-x": "pair:shear-x",
    "shear_y": "pair:shear-y",
    "shear-y": "pair:shear-y",
    "cutout": "pair:cutout-small",
    "cutout_small": "pair:cutout-small",
    "cutout-small": "pair:cutout-small",
    "cutout_abs": "pair:cutout-abs",
    "cutout-abs": "pair:cutout-abs",
    "cifar_cutout": "pair:cutout-abs",
    "cifar-cutout": "pair:cutout-abs",
}
# Internal name -> full display name (for augmentations_full in JSON)
AUGMENTATION_FULL_NAMES = {
    "cutpaste": "CutPaste",
    "cutout": "OpenCutout",
    "cutmix": "OpenCutmix",
    "mixup": "OpenMixup",
    "fgsm": "FGSM",
    "fgsm_until_positive": "FGSM until positive",
    "shuffle": "Shuffle",
    "smoothshuffle": "Smooth shuffle",
    "rand-augment": "RandAugment",
    "pair:rand-augment": "Original + RandAugment",
    "pair:rand-augment-v2": "Original + curated RandAugment v2",
    "pair:rand-augment-v3": "Original + curated RandAugment v3",
    "pair:rand-augment-v4": "Original + curated RandAugment v4",
    "pair:rand-augment-v5": "Original + curated RandAugment v5",
    "pair:duplicate": "Original + duplicate",
    "pair:rotate": "Original + rotate",
    "pair:translate-x": "Original + translate-x",
    "pair:translate-y": "Original + translate-y",
    "pair:translate": "Original + translate",
    "pair:rotate-translate": "Original + rotate+translate",
    "pair:autocontrast": "Original + AutoContrast",
    "pair:equalize": "Original + Equalize",
    "pair:invert": "Original + Invert",
    "pair:posterize": "Original + Posterize",
    "pair:solarize": "Original + Solarize",
    "pair:solarize-add": "Original + SolarizeAdd",
    "pair:color": "Original + Color",
    "pair:contrast": "Original + Contrast",
    "pair:brightness": "Original + Brightness",
    "pair:sharpness": "Original + Sharpness",
    "pair:shear": "Original + ShearX/Y",
    "pair:shear-x": "Original + ShearX",
    "pair:shear-y": "Original + ShearY",
    "pair:cutout-abs": "Original + CutoutAbs",
    "pair:cutout-small": "Original + Cutout small",
    "randaug_neg": "RandAug (negatives)",
    "bnw": "Black/white/noise",
    "noise": "Black/white/noise",
    "black": "Black/white/noise",
    "white": "Black/white/noise",
}

_BANK_NEG_TYPE_TO_AUG_INDEX = {
    "mixup": 0,
    "cutout": 1,
    "cutmix": 2,
    "shuffle": 3,
}


def _normalize_positive_aug(pos_token):
    """Map positive method tokens to internal positive augmentation specs."""
    if not pos_token or pos_token == "none":
        return "none"
    if pos_token in ("pos",):
        return "pair:rand-augment"
    if pos_token in POS_SHORT_TO_INTERNAL:
        return POS_SHORT_TO_INTERNAL[pos_token]
    if pos_token == "rand-augment":
        return "rand-augment"
    if pos_token.startswith("pair:"):
        return pos_token
    return "none"


def parse_method(method_str):
    """
    Parse method into (negative_method, positive_aug).
    - none -> ('none', 'none')
    - pos -> ('none', 'pair:rand-augment')          # main positive: original + RandAugment
    - p_ra -> ('none', 'pair:rand-augment')         # same as pos, explicit ablation alias
    - p_legacy / p_original -> ('none', 'rand-augment') # original/old single-view positive implementation
    - n_cp, n_sh, n_cp_f, n_sh_fup -> ('n_*', 'none')   # negative only; types after n_
    - b_cp, b_sh, b_cp_f, b_sh_fup -> ('n_*', 'pair:rand-augment')   # both; types after b_ are negatives only, pos implied
    Long names (negative_*, positive_*, both_*_positive_*) still accepted.
    """
    s = method_str.strip()
    # Legacy alias kept for backward compatibility.
    if s == "openmix":
        return "openmix_og", "none"
    if s == "openmix_og":
        return "openmix_og", "none"
    if s == "openmix_bank":
        return "openmix_bank", "none"
    if s == "negative":
        return "openmix_bank", "none"
    if s == "openmix_bank_ra":
        return "openmix_bank", "pair:rand-augment"
    if s == "none":
        return "none", "none"
    # Positive only: pos (no suffix; positive has no config)
    if s == "pos":
        return "none", "pair:rand-augment"
    if s in ("p_legacy", "p_original"):
        return "none", "rand-augment"
    # Short: n_<neg_types>
    if s.startswith("n_"):
        return s, "none"
    # Long: negative_*
    if s.startswith("negative_"):
        return s, "none"
    if s.startswith("negatives_"):
        return s, "none"
    # Positive ablation aliases: p_ra is paired RandAugment; p_legacy is the old single-view path.
    if s.startswith("p_"):
        return "none", _normalize_positive_aug(s[2:].strip() or "ra")
    if s.startswith("positive_"):
        return "none", _normalize_positive_aug(s[len("positive_"):].strip() or "rand-augment")
    # Both: b_<neg_types> — rest is negative types only; positive still uses the legacy RandAugment path.
    if s.startswith("b_"):
        rest = s[2:].strip()
        if rest:
            neg_method = "n_" + rest if not rest.startswith("n_") else rest
            return neg_method, "pair:rand-augment"
        return "none", "none"
    # Long: both_*_positive_*
    if s.startswith("both_"):
        rest = s[len("both_"):].strip()
        if "_positive_" in rest:
            idx = rest.index("_positive_")
            neg_part = rest[:idx].strip()
            if neg_part and not neg_part.startswith("n_") and not neg_part.startswith("negative_"):
                neg_part = "n_" + neg_part
            return neg_part or "none", _normalize_positive_aug(rest[idx + len("_positive_"):].strip())
        if rest:
            return "n_" + rest if not rest.startswith("n_") else rest, "pair:rand-augment"
        return "none", "none"
    return s, "none"


def bank_active_augs_for_negative_method(method_str, dataset=None):
    """
    Return ordered bank aug indices for bank-backed n_* methods, else None.
    Eligible tokens: mixup/cutout/cutmix/shuffle, or MNIST-family mixup/shuffle/bnw.
    """
    neg_types = parse_negative_method(method_str) or []
    if not neg_types:
        return None
    ds = str(dataset or "").lower()
    if ds in {"mnist", "mnist-emnist", "emnist", "fashion-mnist"}:
        index_map = {"mixup": (0,), "shuffle": (1,), "bnw": (2, 3, 4)}
    else:
        index_map = {k: (v,) for k, v in _BANK_NEG_TYPE_TO_AUG_INDEX.items()}
    if not set(neg_types).issubset(set(index_map.keys())):
        return None
    out = []
    for t in neg_types:
        for i in index_map[t]:
            if i not in out:
                out.append(i)
    return out if out else None


def _bank_active_aug_groups_for_dataset(active_indices, dataset=None, n_aug=None):
    """
    Convert flat active bank indices into top-level sampling families.
    MNIST-family banks store BNW as three physical slots, but it should sample as one family.
    """
    active = [int(i) for i in (active_indices or [])]
    if not active:
        return None
    ds = str(dataset or "").lower()
    if ds not in {"mnist", "mnist-emnist", "emnist", "fashion-mnist"} or int(n_aug or 0) != 5:
        return [[i] for i in active]

    groups = []
    active_set = set(active)
    for i in (0, 1):
        if i in active_set:
            groups.append([i])
    bnw = [i for i in (2, 3, 4) if i in active_set]
    if bnw:
        groups.append(bnw)
    return groups or None


def get_augmentations_full(method_str):
    """
    Return a list of full augmentation names used by this method (for JSON augmentations_full).
    E.g. 'n_cp_f' -> ['CutPaste', 'FGSM']; 'pos' -> ['curated RandAugment v2']; 'b_sh_fup' -> ['Shuffle', 'FGSM until positive', 'RandAugment'].
    """
    from methods.algorithms import parse_negative_method
    neg_method, pos_aug = parse_method(method_str)
    full_list = []
    if neg_method and neg_method not in ("none", "openmix_og", "openmix_bank"):
        neg_types = parse_negative_method(neg_method)
        if neg_types:
            full_list.extend(AUGMENTATION_FULL_NAMES.get(t, t) for t in neg_types)
    if pos_aug and pos_aug != "none":
        full_list.append(AUGMENTATION_FULL_NAMES.get(pos_aug, pos_aug))
    ms = str(method_str or "").strip()
    if ms in ("openmix", "openmix_og", "openmix_bank", "negative", "openmix_bank_ra"):
        full_list.extend(["OpenMixup", "OpenCutout (GrabCut)", "OpenCutmix (GrabCut)"])
    if ms in ("openmix_bank", "negative", "openmix_bank_ra"):
        full_list.append("Negative bank (precomputed aug slots; --openmix_bank_active_augs)")
    return full_list


def _fmt_float_for_path(x):
    """Compact, filesystem-safe float token (e.g. 0.001 -> 1e-03)."""
    try:
        return f"{float(x):.3g}"
    except Exception:
        return str(x)


def _hyperparam_path_parts(args, has_negatives, integration_mode):
    """
    Build stable nested folder segments for key run hyperparameters.
    """
    parts = [
        f"batch_size_{args.batch_size}",
        f"lr_{_fmt_float_for_path(args.cd_lr)}",
        f"weight_decay_{_fmt_float_for_path(args.weight_decay)}",
        f"dropout_{_fmt_float_for_path(args.dropout)}",
        f"label_smoothing_{_fmt_float_for_path(args.label_smoothing)}",
        f"sampling_mode_{str(getattr(args, 'sampling_mode', 'uniform')).strip().lower()}",
        f"use_batchnorm_{1 if bool(args.use_batchnorm) else 0}",
        f"momentum_{_fmt_float_for_path(args.momentum)}",
        f"grid_size_{args.grid_size}",
    ]
    if has_negatives:
        parts.append(f"neg_integration_{integration_mode}")
    if args.ssl_method != "none":
        parts.append(f"ssl_method_{args.ssl_method}")
        parts.append(f"ssl_epochs_{args.ssl_epochs}")
        parts.append(f"ssl_lr_{_fmt_float_for_path(args.ssl_lr)}")
    m = str(getattr(args, "method", "") or "").strip()
    if m in ("openmix_bank", "negative", "openmix_bank_ra"):
        oa = str(getattr(args, "openmix_bank_active_augs", "all") or "all").strip().lower()
        if oa not in ("all", "", "*"):
            safe = oa.replace(",", "-").replace(" ", "")
            parts.append(f"bank_active_{safe}")
    return parts


def _flat_method_folder_layout(result_dir):
    """Main / HP ablation: one top-level method folder (openmix, neg1, …); neg_integration is under hparams/."""
    rd = str(result_dir or "").replace("\\", "/").lower()
    return (
        "main_experiments" in rd
        or "hp_ablation" in rd
        or "positive_ablation" in rd
        or rd.rstrip("/").endswith("hp_ablation")
        or rd.rstrip("/").endswith("positive_ablation")
    )


def _method_label_for_saved_results(method_str, result_dir):
    """
    Normalize method labels for saved outputs in main experiments.
    Keeps UI/storage aligned with dashboard aliases: Basic/none, MLS/pos, OpenMix, neg, both.
    """
    s = str(method_str or "").strip()
    if s == "openmix_bank_ra":
        return "combined"
    if s == "openmix_bank":
        return "negative"
    rd = str(result_dir).replace("\\", "/")
    if "positive_ablation" in rd:
        return method_str
    if "main_experiments" not in rd and "hp_ablation" not in rd and "positive_ablation" not in rd:
        return method_str
    if s in ("openmix", "openmix_og"):
        return "openmix"
    if s == "none":
        return "none"
    if s == "pos" or s.startswith("p_") or s.startswith("positive_"):
        return "pos"
    if s.startswith("n_sh_f") or s.startswith("negative_shuffle_fgsm"):
        return "neg1"
    if s == "n_sh":
        return "neg1"
    if s.startswith("n_sh_") and not s.startswith("n_ssh"):
        if s[len("n_sh_") :].isdigit():
            return "neg1"
    if s == "negative_shuffle":
        return "neg1"
    if s.startswith("negative_shuffle_") and not s.startswith("negative_shuffle_f"):
        if s[len("negative_shuffle_") :].isdigit():
            return "neg1"
    if s.startswith("n_") or s.startswith("negative_") or s.startswith("negatives_"):
        return "neg"
    if s.startswith("b_") or s.startswith("both_"):
        return "both"
    return s


def _save_known_unknown_auroc_matrix(pairwise_auroc, dataset, out_dir, seed):
    """
    Save pairwise known-vs-test class AUROC as a standalone JSON and PNG artifact.
    Rows are test classes, columns are trained known classes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_classes = [int(c) for c in (pairwise_auroc or {}).get("train_classes", [])]
    test_classes = [int(c) for c in (pairwise_auroc or {}).get("test_classes", [])]
    matrix = (pairwise_auroc or {}).get("matrix", [])
    train_labels = [describe_class_name(dataset, c) for c in train_classes]
    test_labels = [describe_class_name(dataset, c) for c in test_classes]

    json_path = out_dir / f"known_unknown_auroc_matrix_seed_{seed}.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "train_classes": train_classes,
                "test_classes": test_classes,
                "train_class_labels": train_labels,
                "test_class_labels": test_labels,
                "matrix": matrix,
            },
            f,
            indent=2,
        )

    if not train_classes or not test_classes or not matrix:
        return json_path, None

    arr = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in matrix],
        dtype=float,
    )
    if arr.ndim != 2 or arr.shape != (len(test_classes), len(train_classes)):
        return json_path, None

    png_path = out_dir / f"known_unknown_auroc_matrix_seed_{seed}.png"
    fig, ax = plt.subplots(
        figsize=(max(6, len(train_classes) * 0.7), max(5, len(test_classes) * 0.35))
    )
    im = ax.imshow(arr, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(train_classes)))
    ax.set_yticks(np.arange(len(test_classes)))
    ax.set_xticklabels(train_labels)
    ax.set_yticklabels(test_labels)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isnan(arr[i, j]):
                text, color = "-", "white"
            else:
                text = f"{arr[i, j]:.2f}"
                color = "black" if arr[i, j] > 0.65 else "white"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=7)
    ax.set_xlabel("Trained known class")
    ax.set_ylabel("Test class")
    ax.set_title("Known/Unknown Pairwise AUROC Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AUROC")
    fig.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()
    return json_path, png_path


def _openmix_bank_path_stem(args):
    """One bank per (dataset, gc, nv): full training set; rows indexed by global train index."""
    nv = int(getattr(args, "openmix_bank_num_versions", 5))
    gc = int(getattr(args, "openmix_max_grabcut", 32))
    ds = str(getattr(args, "dataset", "")).lower()
    stem_ds = "cifar10" if ds == "cifar10-100" else ("mnist" if ds == "mnist-emnist" else args.dataset)
    return f"{stem_ds}_fulltrain_gc{gc}_nv{nv}"


def _openmix_bank_dataset_stem(args):
    return _openmix_bank_path_stem(args).split("_fulltrain_gc", 1)[0]


def _openmix_bank_root(args):
    return Path(args.datadir) / "openmix_neg_banks" / _openmix_bank_dataset_stem(args)


def _openmix_bank_paths(args):
    """Full 6-type bank (`_a6.pt`) vs legacy 3-type (`.pt`)."""
    root = _openmix_bank_root(args)
    stem = _openmix_bank_path_stem(args)
    legacy_root = Path(args.datadir) / "openmix_neg_banks"
    return root / f"{stem}_a6.pt", root / f"{stem}.pt", legacy_root / f"{stem}_a6.pt", legacy_root / f"{stem}.pt"


def _resolve_openmix_bank_read_path(args):
    if getattr(args, "openmix_bank_path", None):
        return Path(args.openmix_bank_path)
    p6, p3, legacy_p6, legacy_p3 = _openmix_bank_paths(args)
    for candidate in (p6, p3, legacy_p6, legacy_p3):
        if candidate.is_file():
            return candidate
    return p6


def _openmix_bank_write_path(args):
    """Where a rebuild saves: extended `_a6.pt` unless user set an explicit path."""
    if getattr(args, "openmix_bank_path", None):
        return Path(args.openmix_bank_path)
    p6 = _openmix_bank_paths(args)[0]
    return p6


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Centralized OSR: method = none | pos | n_<types> | b_<types> (e.g. n_sh, b_cp_f)."
    )

    parser.add_argument('--init_seed', type=int, default=0, help='Random seed')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Dataset')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=8, help='DataLoader worker processes for train/test loading.')
    parser.add_argument('--cd_lr', type=float, default=0.01, help='Classifier learning rate')
    parser.add_argument('--epochs_classifier', type=int, default=10, help='Epochs for classifier')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    parser.add_argument('--datadir', type=str, default='./data', help='Data directory (folder in project root)')
    parser.add_argument('--model', type=str, default='SimpleCNN2',
                        help='Model: SimpleCNN..5, vgg11, vgg13, vgg16, resnet18, resnet34, resnet50')

    # OSR partition and method
    parser.add_argument('--num_known_classes', type=int, default=5,
                        help='Number of known classes (first num_known_classes in 0..K-1). Ignored if --known_classes is set.')
    parser.add_argument('--known_classes', type=str, default=None,
                        help='Class selection: comma-separated list (e.g. "2,3,4,5") OR single integer N for first N classes (e.g. "5" -> [0,1,2,3,4]). Overrides num_known_classes.')
    parser.add_argument('--method', type=str, default='none',
                        help='Method: none | pos | openmix_og | openmix_bank | openmix_bank_ra | n_<types> | b_<types>. '
                             'openmix_og: legacy on-the-fly OpenMix (slow; reference only). '
                             'openmix_bank: bank negatives, no RandAug. openmix_bank_ra: same bank + RandAug on positives (saved as "combined").')
    parser.add_argument('--openmix_max_grabcut', type=int, default=32,
                        help='Max images per batch to run GrabCut for OpenCutout/OpenCutmix (speed).')
    parser.add_argument('--openmix_bank_path', type=str, default=None,
                        help='Path to precomputed negative bank (.pt). Default: .../openmix_neg_banks/<dataset>/<dataset>_fulltrain_gc*_nv*_a6.pt '
                             '(one bank for all training images; batch indices are global train indices).')
    parser.add_argument('--openmix_bank_rebuild', action='store_true',
                        help='Rebuild OpenMix negative bank on disk even if --openmix_bank_path exists.')
    parser.add_argument('--openmix_bank_num_versions', type=int, default=5,
                        help='Stochastic versions V per aug family; full bank shape [N,6,V,C,H,W] (legacy files [N,3,V,C,H,W]).')
    parser.add_argument(
        '--openmix_bank_active_augs',
        type=str,
        default='0,1,2,3',
        help='Comma-separated aug indices used when sampling negatives (0=openmixup .. 5=cutpaste). '
             'Default: 0,1,2,3 (OpenMixup, OpenCutout, OpenCutmix, Shuffle). '
             '"all" = uniform over all types present in the file. Legacy 3-type banks only use 0,1,2.',
    )

    # Negative transformation options (for negative_* methods)
    parser.add_argument('--neg_epsilon', type=float, default=0.5, help='FGSM epsilon')
    parser.add_argument('--neg_alpha', type=float, default=0.002, help='FGSM step size')
    parser.add_argument('--neg_iters', type=int, default=20, help='FGSM iterations (fixed-step FGSM)')
    parser.add_argument('--neg_iters_until_positive', type=int, default=100, help='Max FGSM steps for fgsm_until_positive (stop early when classified as source class)')
    parser.add_argument('--grid_size', type=int, default=2, help='Grid size for shuffle')
    parser.add_argument('--permutation_path', type=str, default=str(Path(__file__).resolve().parent / 'data' / 'openmix_neg_banks' / 'permutations.pt'), help='Path for shuffle permutations')
    parser.add_argument('--no_kplus1', action='store_true',
                        help='For negative methods: use k heads and zero-logit loss for negatives (eval via max logit). Default: use k+1 heads and assign negatives to unknown class.')
    parser.add_argument('--neg_loss_lambda', type=float, default=1.0,
                        help='Weight for negative zero-logit loss when using --no_kplus1. Total loss = CE(pos) + lambda * E~(neg). Default: 1.0.')
    parser.add_argument('--neg_integration', type=str, default='kplus1', choices=['kplus1', 'k', 'kk'],
                        help='Negative / bank integration: kplus1 (unknown head 0), k (k-head energy on negs), kk (2k heads).')
    parser.add_argument('--kplus1_auroc_eval', type=str, default='mls', choices=['mls', 'unknown_head'],
                        help='AUROC knownness source for k+1 evaluation: mls (max known-class logit, default) or unknown_head (1 - P(unknown)).')
    # Deprecated (ignored): dashboard / old grids may still pass these; OSR contrastive integration was removed.
    parser.add_argument('--contrastive_lambda', type=float, default=0.2, help=argparse.SUPPRESS)
    parser.add_argument('--contrastive_margin', type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_method', type=str, default='none', help=argparse.SUPPRESS)
    parser.add_argument('--ssl_epochs', type=int, default=10, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_lr', type=float, default=1e-3, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_weight_decay', type=float, default=1e-5, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_temperature', type=float, default=0.2, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_mask_ratio', type=float, default=0.4, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_mask_block_size', type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument('--ssl_freeze_backbone', action='store_true', help=argparse.SUPPRESS)

    # Optimization
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout probability used in model classifier heads.')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing factor for CrossEntropyLoss.')
    parser.add_argument(
        '--sampling_mode',
        type=str,
        default='uniform',
        choices=['uniform', 'class_balanced', 'class_imbalanced'],
        help='Train sampling mode over known classes.',
    )
    parser.add_argument(
        '--max_train_samples_per_known_class',
        type=int,
        default=0,
        help='If >0, cap training samples to this many per known class (0 = no cap).',
    )
    parser.add_argument(
        '--max_test_samples_per_known_class',
        type=int,
        default=0,
        help='If >0, cap test samples to this many per known class where supported (0 = no cap).',
    )
    parser.add_argument('--pool', type=str, default=None, help='Optional pool identifier for large-dataset pathing (e.g. A, Full).')
    parser.add_argument('--pool_version', type=str, default=None, help='Optional pool version identifier (e.g. 1 or 2).')
    parser.add_argument('--use_batchnorm', type=int, default=1, choices=[0, 1], help='Use BatchNorm layers in SimpleCNN variants (1=on, 0=off).')
    parser.add_argument('--momentum', type=float, default=0.9)

    # Output
    parser.add_argument('--no_save_results', action='store_true',
                        help='Do not save any results to disk (no result_dir, no classifier; for quick testing).')
    parser.add_argument('--save_classifier', action='store_true', help='Save model weights (ignored if --no_save_results)')
    parser.add_argument('--result_dir', type=str, default='results/main_experiments/large', help='Output directory (used only when saving results)')
    parser.add_argument('--save_sample_images', action='store_true',
                        help='Save sample visuals: pos/neg pairs, or for openmix under .../<dataset>/openmix/ (original, openmixup, opencutout_*, opencutmix_*).')
    parser.add_argument('--no_bls_evt', action='store_true', help='Do not compute BLS/EVT unknown accuracy (skip train_loader in evaluation)')
    parser.add_argument('--debug_invariants', action='store_true',
                        help='Enable strict runtime checks (label/shape/metric contracts) as they are added during code review. Off by default; no-op until checks are wired.')
    parser.add_argument('--progress_file', type=str, default=None,
                        help='If set, write current epoch/total_epochs/loss here for dashboard progress (JSON, overwritten each epoch).')

    parser.add_argument(
        '--eval_only',
        action='store_true',
        help='Skip training: load checkpoint under --run_dir, run evaluation, write result_json (and confusion matrix).',
    )
    parser.add_argument(
        '--run_dir',
        type=str,
        default=None,
        help='Experiment directory containing model_weights/ (same folder layout as training output). Required with --eval_only.',
    )

    return parser.parse_args(argv)


def normalize_model_name(name):
    """Map dashboard / class-style names to CLI names expected by build_model."""
    if name is None:
        return name
    key = str(name).strip()
    aliases = {
        "VGG11BN": "vgg11",
        "VGG13BN": "vgg13",
        "VGG16BN": "vgg16",
        "ResNet18Custom": "resnet18",
        "ResNet34Custom": "resnet34",
        "ResNet50Custom": "resnet50",
        "SCNNImageNet": "SimpleCNNImageNet",
        "SCNN2ImageNet": "SimpleCNN2ImageNet",
        "SCNN3ImageNet": "SimpleCNN3ImageNet",
        "SCNN4ImageNet": "SimpleCNN4ImageNet",
        "SCNN5ImageNet": "SimpleCNN5ImageNet",
    }
    return aliases.get(key, key)


def build_model(args, channels, size, out_dim):
    n_k = 16
    model = normalize_model_name(getattr(args, "model", None))
    dataset = str(getattr(args, "dataset", "") or "").lower()
    dropout = float(getattr(args, "dropout", 0.0))
    use_batchnorm = bool(getattr(args, "use_batchnorm", 1))
    if hasattr(args, "model"):
        args.model = model
    imagenet_scnn = {
        "SimpleCNN": SimpleCNNImageNet,
        "SimpleCNNImageNet": SimpleCNNImageNet,
        "SimpleCNN2": SimpleCNN2ImageNet,
        "SimpleCNN2ImageNet": SimpleCNN2ImageNet,
        "SimpleCNN3": SimpleCNN3ImageNet,
        "SimpleCNN3ImageNet": SimpleCNN3ImageNet,
        "SimpleCNN4": SimpleCNN4ImageNet,
        "SimpleCNN4ImageNet": SimpleCNN4ImageNet,
        "SimpleCNN5": SimpleCNN5ImageNet,
        "SimpleCNN5ImageNet": SimpleCNN5ImageNet,
    }
    if dataset == "imagenet" and model in imagenet_scnn:
        image_model = imagenet_scnn[model]
        if hasattr(args, "model"):
            args.model = image_model.__name__
        return image_model(
            in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm
        )
    if model == 'SimpleCNN':
        return SimpleCNN(
            in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm
        )
    if model == 'SimpleCNN2':
        return SimpleCNN2(
            in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm
        )
    if model == 'SimpleCNN3':
        return SimpleCNN3(
            in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm
        )
    if model == 'SimpleCNN4':
        return SimpleCNN4(
            in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm
        )
    if model == 'SimpleCNN5':
        return SimpleCNN5(
            in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm
        )
    if model == 'vgg11':
        return VGG11BN(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == 'vgg13':
        return VGG13BN(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == 'vgg16':
        return VGG16BN(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == 'resnet18':
        return ResNet18Custom(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == 'resnet34':
        return ResNet34Custom(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == 'resnet50':
        return ResNet50Custom(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    raise NotImplementedError(f"Model {model} not supported.")


def _parse_saved_run_parts(rel_parts):
    """Parse relative path under a workspace result root (same layout as model_weights parent)."""
    rel = tuple(rel_parts)
    if len(rel) >= 2 and rel[0] in ("small", "large"):
        rel = rel[1:]
    if len(rel) < 7:
        return None
    epochs_idx = None
    for i, part in enumerate(rel):
        if str(part).startswith("epochs_"):
            epochs_idx = i
            break
    if epochs_idx is None or epochs_idx < 5:
        return None
    path_method = rel[0]
    dataset = rel[1]
    known_folder = "/".join(rel[2 : epochs_idx - 2])
    model = rel[epochs_idx - 2]
    optimizer = rel[epochs_idx - 1]
    if not known_folder:
        return None
    epochs_folder = rel[epochs_idx]
    try:
        epochs = int(str(epochs_folder).split("_", 1)[1])
    except (IndexError, ValueError):
        return None
    after_epochs = rel[epochs_idx + 1 :]
    if after_epochs and after_epochs[0] == "hparams":
        hparams_ordered = tuple(after_epochs[1:])
    else:
        hparams_ordered = tuple(after_epochs)
    return path_method, dataset, known_folder, model, optimizer, epochs, hparams_ordered


def _hparam_tokens_apply_to_args(args, hparams_ordered):
    """Fill args from path tokens (batch_size, lr, grid_size, neg_integration, ...)."""
    for t in hparams_ordered:
        if not isinstance(t, str):
            continue
        if t.startswith("batch_size_"):
            args.batch_size = int(t.split("_", 2)[2])
        elif t.startswith("lr_"):
            args.cd_lr = float(t[3:])
        elif t.startswith("weight_decay_"):
            args.weight_decay = float(t[len("weight_decay_") :])
        elif t.startswith("dropout_"):
            args.dropout = float(t[len("dropout_") :])
        elif t.startswith("label_smoothing_"):
            args.label_smoothing = float(t[len("label_smoothing_") :])
        elif t.startswith("sampling_mode_"):
            args.sampling_mode = t[len("sampling_mode_") :]
        elif t.startswith("use_batchnorm_"):
            args.use_batchnorm = int(t[len("use_batchnorm_") :])
        elif t.startswith("momentum_"):
            args.momentum = float(t[len("momentum_") :])
        elif t.startswith("grid_size_"):
            args.grid_size = int(t.split("_", 2)[2])
        elif t.startswith("neg_integration_"):
            args.neg_integration = t[len("neg_integration_") :]
        elif t.startswith("contrastive_lambda_"):
            args.contrastive_lambda = float(t[len("contrastive_lambda_") :])
        elif t.startswith("contrastive_margin_"):
            args.contrastive_margin = float(t[len("contrastive_margin_") :])
        elif t.startswith("ssl_method_"):
            args.ssl_method = t[len("ssl_method_") :]
        elif t.startswith("ssl_epochs_"):
            args.ssl_epochs = int(t[len("ssl_epochs_") :])
        elif t.startswith("ssl_lr_"):
            args.ssl_lr = float(t[len("ssl_lr_") :])


def _find_result_root_for_run_dir(project_root: Path, run_dir: Path):
    from study.workspaces import iter_workspace_eval_roots

    run_dir = run_dir.resolve()
    for rd in iter_workspace_eval_roots(project_root):
        try:
            return rd.resolve(), run_dir.relative_to(rd.resolve())
        except ValueError:
            continue
    raise SystemExit(
        f"--run_dir {run_dir} is not under a known workspace results directory (see experiments/workspaces.py)."
    )


def _run_eval_only(args):
    """Load weights from run_dir, run evaluate_centralized_osr, save result_json and confusion matrix."""
    from study.known_layouts import resolve_known_classes_value

    if not getattr(args, "run_dir", None):
        raise SystemExit("--run_dir is required with --eval_only")
    project_root = Path.cwd().resolve()
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"--run_dir is not a directory: {run_dir}")

    result_root, rel = _find_result_root_for_run_dir(project_root, run_dir)
    parsed = _parse_saved_run_parts(rel.parts)
    if parsed is None:
        raise SystemExit(f"Could not parse run_dir relative to result root: {rel}")
    path_method, dataset, known_folder, model_name, optimizer_name, epochs_clf, hparams_ordered = parsed

    args.result_dir = str(result_root.relative_to(project_root)).replace("\\", "/")
    args.dataset = dataset
    args.model = model_name
    args.optimizer = optimizer_name
    args.epochs_classifier = int(epochs_clf)
    _hparam_tokens_apply_to_args(args, hparams_ordered)

    args.method = path_method
    js_path = run_dir / "result_json" / f"results_seed_{args.init_seed}.json"
    js = None
    if js_path.is_file():
        with open(js_path, "r", encoding="utf-8") as f:
            js = json.load(f)
    if js:
        args.dataset = js.get("dataset", args.dataset)
        args.model = js.get("model", args.model)
        args.epochs_classifier = int(js.get("epochs", args.epochs_classifier))
        args.batch_size = int(js.get("batch_size", args.batch_size))
        args.cd_lr = float(js.get("cd_lr", args.cd_lr))
        args.weight_decay = float(js.get("weight_decay", args.weight_decay))
        args.dropout = float(js.get("dropout", args.dropout))
        args.label_smoothing = float(js.get("label_smoothing", args.label_smoothing))
        args.sampling_mode = str(js.get("sampling_mode", args.sampling_mode))
        args.use_batchnorm = int(js.get("use_batchnorm", args.use_batchnorm))
        args.momentum = float(js.get("momentum", args.momentum))
        if js.get("neg_integration") is not None:
            args.neg_integration = js.get("neg_integration")
        if js.get("kplus1_auroc_eval") is not None:
            args.kplus1_auroc_eval = js.get("kplus1_auroc_eval")
        if js.get("ssl_method") is not None:
            args.ssl_method = js.get("ssl_method", "none") or "none"
        if js.get("ssl_epochs") is not None:
            args.ssl_epochs = int(js.get("ssl_epochs", args.ssl_epochs))
        if js.get("contrastive_lambda") is not None:
            args.contrastive_lambda = float(js.get("contrastive_lambda", args.contrastive_lambda))
        if js.get("contrastive_margin") is not None:
            args.contrastive_margin = float(js.get("contrastive_margin", args.contrastive_margin))
        if isinstance(js.get("known_classes"), list) and js["known_classes"]:
            args.known_classes = ",".join(str(int(x)) for x in js["known_classes"])

    if not args.known_classes:
        kc = resolve_known_classes_value(dataset, known_folder.replace("\\", "/"))
        if not kc:
            raise SystemExit(
                "Could not resolve known_classes from folder; add results_seed_*.json or pass --known_classes."
            )
        args.known_classes = kc

    path_method_raw = str(args.method).strip()
    method_for_parse = path_method_raw
    for suffix in ("_kplus1", "_kk"):
        if method_for_parse.endswith(suffix):
            method_for_parse = method_for_parse[: -len(suffix)]
            break
    full_method = path_method_raw
    negative_method, positive_aug = parse_method(method_for_parse)
    args.method = negative_method
    args.method_display = full_method
    neg_types = parse_negative_method(negative_method) or []
    if "shuffle" in neg_types or "smoothshuffle" in neg_types or "randaug_neg" in neg_types:
        full_method = f"{full_method}_{args.grid_size}"
        args.method_display = full_method

    np.random.seed(args.init_seed)
    torch.manual_seed(args.init_seed)
    random.seed(args.init_seed)

    run_start = time.perf_counter()

    if args.dataset == 'tiny-imagenet':
        num_classes_total = 200
    elif args.dataset == 'imagenet':
        num_classes_total = 110
    elif args.dataset in ('cifar100', 'cifar10+cifar100'):
        num_classes_total = 100
        if args.dataset == 'cifar10+cifar100':
            num_classes_total = 110
    else:
        num_classes_total = 10

    num_eval_labels = num_eval_label_space_for_dataset(args.dataset)

    if args.known_classes:
        parts = [c.strip() for c in args.known_classes.split(',') if c.strip()]
        if len(parts) == 1 and parts[0].isdigit():
            n = int(parts[0])
            known_classes = list(range(n))
            k = n
        else:
            known_classes = [int(c) for c in parts]
            k = len(known_classes)
    else:
        known_classes = list(range(args.num_known_classes))
        k = args.num_known_classes

    is_openmix = method_for_parse in ("openmix", "openmix_og")
    is_openmix_bank = method_for_parse in ("openmix_bank", "negative", "openmix_bank_ra")
    has_negatives = parse_negative_method(args.method) is not None
    if js and js.get("kplus1") is True:
        has_negatives = True
    if not has_negatives and any(str(t).startswith("neg_integration_") for t in hparams_ordered):
        has_negatives = True
    if is_openmix:
        integration_mode = "kplus1"
        args.neg_integration = integration_mode
        args.kplus1 = True
        out_dim = k + 1
    elif is_openmix_bank:
        integration_mode = getattr(args, "neg_integration", "kplus1")
        if getattr(args, "no_kplus1", False) and integration_mode == "kplus1":
            integration_mode = "k"
        args.neg_integration = integration_mode
        args.kplus1 = integration_mode == "kplus1"
        if integration_mode == "kplus1":
            out_dim = k + 1
        elif integration_mode == "kk":
            out_dim = 2 * k
        else:
            out_dim = k
    elif has_negatives:
        integration_mode = getattr(args, "neg_integration", "kplus1")
        if getattr(args, "no_kplus1", False) and integration_mode == "kplus1":
            integration_mode = "k"
        args.neg_integration = integration_mode
        args.kplus1 = integration_mode == "kplus1"
        if integration_mode == "kplus1":
            out_dim = k + 1
        elif integration_mode == "kk":
            out_dim = 2 * k
        else:
            out_dim = k
    else:
        integration_mode = "none"
        args.neg_integration = integration_mode
        args.kplus1 = False
        out_dim = k
    args.num_known_classes = k

    channels, size = (
        (3, 32) if args.dataset in ['svhn', 'cifar10', 'cifar100', 'cifar10-100', 'cifar10+cifar100']
        else (3, 28) if args.dataset in ['mnist', 'mnist-emnist', 'emnist', 'fashion-mnist']
        else (3, 32) if args.dataset == 'tiny-imagenet'
        else (3, 64) if args.dataset == 'imagenet'
        else (3, 224)
    )

    if has_negatives and (
        'shuffle' in (parse_negative_method(args.method) or []) or
        'smoothshuffle' in (parse_negative_method(args.method) or []) or
        'randaug_neg' in (parse_negative_method(args.method) or [])
    ):
        if not Path(args.permutation_path).exists():
            generate_permutations(grid_size=args.grid_size, save_path=args.permutation_path)

    train_loader, test_loader, _ = get_osr_centralized_loaders(
        args.dataset,
        args.datadir,
        known_classes=known_classes,
        train_bs=args.batch_size,
        test_bs=256,
        drop_last=False,
        positive_aug=positive_aug,
        args=args,
        return_train_sample_index=False,
    )

    model = build_model(args, channels, size, out_dim)
    device = torch.device(args.device)
    ckpt_path = run_dir / "model_weights" / f"model_seed_{args.init_seed}.pt"
    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.to(device)

    eval_train_loader = None if getattr(args, 'no_bls_evt', False) else train_loader
    results = evaluate_centralized_osr(
        model, test_loader, known_classes, has_negatives or is_openmix or is_openmix_bank, device,
        num_total_classes=num_eval_labels,
        use_kplus1=args.kplus1,
        integration_mode=integration_mode,
        train_loader=eval_train_loader,
        kplus1_auroc_eval=args.kplus1_auroc_eval,
    )

    wall_time_seconds = round(time.perf_counter() - run_start, 3)
    print(f"Eval-only complete: seed={args.init_seed} AUROC={results['auroc']:.4f} (wall {wall_time_seconds}s)")

    base_dir = run_dir
    result_json_dir = base_dir / "result_json"
    confusion_matrix_dir = base_dir / "confusion_matrix"
    known_unknown_auroc_matrix_dir = base_dir / "known_unknown_auroc_matrix"
    for d in (result_json_dir, confusion_matrix_dir, known_unknown_auroc_matrix_dir):
        d.mkdir(parents=True, exist_ok=True)

    seed = args.init_seed
    method_saved = _method_label_for_saved_results(full_method, args.result_dir)
    results_out = {
        'method': method_saved,
        'augmentations_full': get_augmentations_full(full_method),
        'wall_time_seconds': wall_time_seconds,
        'eval_only': True,
        'dataset': args.dataset,
        'model': args.model,
        'num_known_classes': k,
        'known_classes': known_classes,
        'epochs': args.epochs_classifier,
        'batch_size': args.batch_size,
        'cd_lr': args.cd_lr,
        'weight_decay': args.weight_decay,
        'dropout': args.dropout,
        'label_smoothing': args.label_smoothing,
        'sampling_mode': str(getattr(args, 'sampling_mode', 'uniform')),
        'max_train_samples_per_known_class': int(getattr(args, 'max_train_samples_per_known_class', 0) or 0),
        'pool': str(getattr(args, 'pool', '') or ''),
        'pool_version': str(getattr(args, 'pool_version', '') or ''),
        'use_batchnorm': int(args.use_batchnorm),
        'momentum': args.momentum,
        'seed': seed,
        'neg_integration': integration_mode if (has_negatives or is_openmix or is_openmix_bank) else None,
        'kplus1_auroc_eval': args.kplus1_auroc_eval if (has_negatives or is_openmix or is_openmix_bank) else None,
        'kplus1': args.kplus1 if (has_negatives or is_openmix or is_openmix_bank) else None,
        'neg_loss_lambda': getattr(args, 'neg_loss_lambda', 1.0)
        if ((has_negatives or is_openmix_bank) and integration_mode == 'k')
        else None,
        'ssl_method': args.ssl_method,
        'ssl_epochs': args.ssl_epochs if args.ssl_method != 'none' else None,
        'ssl_freeze_backbone': bool(args.ssl_freeze_backbone) if args.ssl_method != 'none' else None,
        'ssl_pretrain_final_loss': None,
        'cs_accuracy': results['cs_accuracy'],
        'os_accuracy': results['os_accuracy'],
        'unknown_accuracy': results['unknown_accuracy'],
        'known_accuracy': results['cs_accuracy'],
        'auroc': results['auroc'],
        'fpr95': results['fpr95'],
        'aupr_in': results['aupr_in'],
        'aupr_out': results['aupr_out'],
        'oscr': results['oscr'],
        'score_type': results['score_type'],
        'pairwise_auroc': results.get('pairwise_auroc', {}),
    }
    copy_extended_eval_metrics_to_results_out(results, results_out)

    json_path = result_json_dir / f"results_seed_{seed}.json"
    with open(json_path, 'w') as f:
        json.dump(results_out, f, indent=4)
    print(f"Wrote {json_path}")

    try:
        cm = np.array(results['confusion_matrix'])
        row_labels = results.get('confusion_matrix_row_labels', [f"row_{i}" for i in range(cm.shape[0])])
        col_labels = results.get('confusion_matrix_col_labels', [f"col_{j}" for j in range(cm.shape[1])])
        cm_json_path = confusion_matrix_dir / f"confusion_matrix_seed_{seed}.json"
        with open(cm_json_path, 'w') as f:
            json.dump({
                'confusion_matrix': cm.tolist(),
                'confusion_matrix_row_labels': list(row_labels),
                'confusion_matrix_col_labels': list(col_labels),
            }, f, indent=2)
        cm_path = confusion_matrix_dir / f"confusion_matrix_seed_{seed}.png"
        n_rows, n_cols = cm.shape
        fig, ax = plt.subplots(figsize=(max(6, n_cols * 0.7), max(5, n_rows * 0.5)))
        ax.imshow(cm, cmap='Blues')
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ax.set_xticklabels(col_labels)
        ax.set_yticklabels(row_labels)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        cm_max = cm.max()
        for i in range(n_rows):
            for j in range(n_cols):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="black" if cm[i, j] < cm_max / 2 else "white")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix (eval_only)")
        fig.tight_layout()
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Warning: could not save confusion matrix: {e}")

    try:
        _save_known_unknown_auroc_matrix(
            results.get("pairwise_auroc", {}),
            args.dataset,
            known_unknown_auroc_matrix_dir,
            seed,
        )
    except Exception as e:
        print(f"Warning: could not save known/unknown AUROC matrix: {e}")


def main():
    args = get_args()
    if "main_experiments" in str(getattr(args, "result_dir", "")).replace("\\", "/").lower():
        args.sampling_mode = "uniform"
    if getattr(args, "eval_only", False):
        _run_eval_only(args)
        return
    full_method = args.method
    negative_method, positive_aug = parse_method(args.method)
    args.method = negative_method
    bank_active_from_neg_method = bank_active_augs_for_negative_method(args.method, dataset=args.dataset)
    if bank_active_from_neg_method is not None:
        # For n_mixup/n_cutout/n_cutmix/n_shuffle/pool4 variants, train via precomputed bank sampling.
        args.method = "openmix_bank"
        args.openmix_bank_active_augs = ",".join(str(i) for i in bank_active_from_neg_method)
        print(
            f"Bank-backed negatives for {negative_method}: "
            f"openmix_bank_active_augs={args.openmix_bank_active_augs}"
        )
    elif parse_negative_method(negative_method) is not None:
        raise SystemExit(
            "On-the-fly MLS negative methods are disabled. "
            "Use bank-backed negatives only (n_mixup, n_cutout, n_cutmix, n_shuffle, n_pool4_*), "
            "or use openmix_bank/openmix_bank_ra directly."
        )
    # Keep original method name for sample image paths so b_* and n_* are saved in different folders.
    args.method_display = full_method
    # If using shuffle-based negatives (or randaug_neg which uses shuffle), append grid size to the method name for result dirs.
    neg_types = parse_negative_method(negative_method) or []
    if "shuffle" in neg_types or "smoothshuffle" in neg_types or "randaug_neg" in neg_types:
        full_method = f"{full_method}_{args.grid_size}"
        args.method_display = full_method

    np.random.seed(args.init_seed)
    torch.manual_seed(args.init_seed)
    random.seed(args.init_seed)

    run_start = time.perf_counter()

    # Dataset dimensions
    if args.dataset == 'tiny-imagenet':
        num_classes_total = 200
    elif args.dataset == 'imagenet':
        num_classes_total = 110
    elif args.dataset == 'cifar100':
        num_classes_total = 100
    elif args.dataset == 'cifar10+cifar100':
        num_classes_total = 110
    else:
        num_classes_total = 10

    num_eval_labels = num_eval_label_space_for_dataset(args.dataset)

    if args.known_classes:
        parts = [c.strip() for c in args.known_classes.split(',') if c.strip()]
        if not parts:
            raise ValueError("--known_classes must be non-empty (e.g. '2,3,4,5' or '5' for first 5 classes)")
        if len(parts) == 1 and parts[0].isdigit():
            n = int(parts[0])
            if n < 1 or n > num_classes_total:
                raise ValueError(f"known_classes scalar must be in [1, {num_classes_total}] for {args.dataset}")
            known_classes = list(range(n))
            k = n
        else:
            known_classes = [int(c) for c in parts]
            for c in known_classes:
                if c < 0 or c >= num_classes_total:
                    raise ValueError(f"Each class in known_classes must be in [0, {num_classes_total - 1}] for {args.dataset}")
            k = len(known_classes)
    else:
        if args.num_known_classes < 1 or args.num_known_classes > num_classes_total:
            raise ValueError(f"num_known_classes must be in [1, {num_classes_total}] for {args.dataset}")
        known_classes = list(range(args.num_known_classes))
        k = args.num_known_classes
    is_openmix = str(full_method).strip() in ("openmix", "openmix_og")
    is_openmix_bank = (
        str(full_method).strip() in ("openmix_bank", "negative", "openmix_bank_ra")
        or bank_active_from_neg_method is not None
    )
    has_negatives = parse_negative_method(args.method) is not None
    if is_openmix:
        integration_mode = "kplus1"
        args.neg_integration = integration_mode
        args.kplus1 = True
        out_dim = k + 1
    elif is_openmix_bank:
        integration_mode = getattr(args, "neg_integration", "kplus1")
        if getattr(args, "no_kplus1", False) and integration_mode == "kplus1":
            integration_mode = "k"
        args.neg_integration = integration_mode
        args.kplus1 = integration_mode == "kplus1"
        if integration_mode == "kplus1":
            out_dim = k + 1
        elif integration_mode == "kk":
            out_dim = 2 * k
        else:
            out_dim = k
    elif has_negatives:
        integration_mode = getattr(args, "neg_integration", "kplus1")
        if getattr(args, "no_kplus1", False) and integration_mode == "kplus1":
            integration_mode = "k"
        args.neg_integration = integration_mode
        args.kplus1 = (integration_mode == "kplus1")
        if integration_mode == "kplus1":
            out_dim = k + 1
        elif integration_mode == "kk":
            out_dim = 2 * k
        else:
            out_dim = k
    else:
        integration_mode = "none"
        args.neg_integration = integration_mode
        args.kplus1 = False
        out_dim = k
    args.num_known_classes = k

    channels, size = (
        (3, 32) if args.dataset in ['svhn', 'cifar10', 'cifar100', 'cifar10-100', 'cifar10+cifar100']
        else (3, 28) if args.dataset in ['mnist', 'mnist-emnist', 'emnist', 'fashion-mnist']
        else (3, 32) if args.dataset == 'tiny-imagenet'
        else (3, 64) if args.dataset == 'imagenet'
        else (3, 224)
    )

    if has_negatives and (
        'shuffle' in (parse_negative_method(args.method) or []) or
        'smoothshuffle' in (parse_negative_method(args.method) or []) or
        'randaug_neg' in (parse_negative_method(args.method) or [])
    ):
        if not Path(args.permutation_path).exists():
            generate_permutations(grid_size=args.grid_size, save_path=args.permutation_path)

    print(f"Centralized OSR: dataset={args.dataset}, method={full_method}, known_classes={known_classes}")
    device = torch.device(args.device)
    # openmix_bank: one disk bank per (dataset, gc, nv) over **full** train set; batches index rows by **global** train index.
    if is_openmix_bank:
        from methods.openmix.openmix_train import (
            parse_openmix_bank_active_augs,
            precompute_openmix_negative_bank,
        )
        read_path = _resolve_openmix_bank_read_path(args)
        write_path = _openmix_bank_write_path(args)
        # Bank built with deterministic transforms (positive_aug none) so tensors align with full-train order.
        # Missing file -> precompute here; present -> load from read_path (same as `python -m dataloading.precompute_openmix_banks`).
        if args.openmix_bank_rebuild or not read_path.is_file():
            _is_imagenet_bank = str(args.dataset).lower() == "imagenet"
            _full_kc = list(IMAGENET_KNOWN_CLASSES) if _is_imagenet_bank else list(range(num_classes_total_for_dataset(args.dataset)))
            bank_loader_args = copy.copy(args)
            if _is_imagenet_bank:
                bank_loader_args.pool = "canonical"
                bank_loader_args.pool_version = "canonical"
            det_loader, _, _ = get_osr_centralized_loaders(
                args.dataset,
                args.datadir,
                known_classes=_full_kc,
                train_bs=args.batch_size,
                test_bs=256,
                drop_last=False,
                positive_aug="none",
                args=bank_loader_args,
            )
            perm_resolved = str(Path(args.permutation_path).resolve())
            print(f"Precomputing OpenMix negative bank (this may take a while) -> {write_path}")
            _ds_lower = str(args.dataset).lower()
            _bank_ds = "cifar10" if _ds_lower == "cifar10-100" else ("mnist" if _ds_lower == "mnist-emnist" else args.dataset)
            precompute_openmix_negative_bank(
                det_loader.dataset,
                _bank_ds,
                device,
                max_grabcut=int(args.openmix_max_grabcut),
                out_path=str(write_path),
                num_stochastic_versions=int(args.openmix_bank_num_versions),
                grid_size=int(args.grid_size),
                perm_path=perm_resolved,
                bank_dtype="float16" if str(args.dataset).lower() == "imagenet" else "float32",
                dense_bank_row_indices=_is_imagenet_bank,
            )
            read_path = write_path
        else:
            print(f"OpenMix bank: using existing file {read_path}")
        try:
            payload = torch.load(read_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(read_path, map_location="cpu")
        if payload.get("bank_indexing") not in {"global_train", "canonical_train"}:
            print(
                "Warning: OpenMix bank file has no supported bank_indexing (legacy layout?). "
                "Training expects global train indices; rebuild with --openmix_bank_rebuild if batches misalign."
            )
        bank_t = payload["bank"]
        exp_v = int(getattr(args, "openmix_bank_num_versions", 5))
        if bank_t.dim() != 6:
            raise SystemExit(f"OpenMix bank: expected 6D tensor [N,A,V,C,H,W]; got dim {bank_t.dim()} {tuple(bank_t.shape)}")
        n_aug = int(bank_t.size(1))
        if n_aug < 1:
            raise SystemExit(
                f"OpenMix bank: expected at least one augmentation type on dim 1; got A={n_aug} shape {tuple(bank_t.shape)}"
            )
        got_v = int(payload["num_stochastic_versions"]) if "num_stochastic_versions" in payload else int(bank_t.size(2))
        if got_v != exp_v:
            raise SystemExit(
                f"OpenMix bank incompatible: expected V={exp_v} (dim 2); "
                f"got shape {tuple(bank_t.shape)}, payload num_stochastic_versions={payload.get('num_stochastic_versions')}. "
                f"Use --openmix_bank_rebuild or match --openmix_bank_num_versions."
            )
        try:
            if (
                str(args.openmix_bank_active_augs).strip() == "0,1,2,3"
                and str(args.dataset).lower() in {"mnist", "mnist-emnist", "emnist", "fashion-mnist"}
                and n_aug == 5
            ):
                args.openmix_bank_active_augs = "0,1,2,3,4"
            active = parse_openmix_bank_active_augs(args.openmix_bank_active_augs, n_aug)
        except ValueError as e:
            raise SystemExit(f"openmix_bank_active_augs: {e}") from e
        args._openmix_bank_active_indices = active
        args._openmix_bank_active_groups = _bank_active_aug_groups_for_dataset(
            active, dataset=args.dataset, n_aug=n_aug
        )
        valid_mask = payload.get("valid_mask")
        if valid_mask is not None:
            args._openmix_negative_bank_valid_mask = valid_mask.cpu()
        else:
            args._openmix_negative_bank_valid_mask = None
        # Full bank stays on CPU; training gathers per-batch negatives on CPU then copies [B,C,H,W] to GPU.
        args._openmix_negative_bank_tensor = bank_t.cpu()
        args.openmix_bank_path = str(read_path.resolve())

    # Training loader: openmix_bank needs (x,y,index) so build_custom_openmix_batch_from_bank can index the bank.
    train_loader, test_loader, _ = get_osr_centralized_loaders(
        args.dataset,
        args.datadir,
        known_classes=known_classes,
        train_bs=args.batch_size,
        test_bs=256,
        drop_last=False,
        positive_aug=positive_aug,
        args=args,
        return_train_sample_index=bool(is_openmix_bank),
    )

    model = build_model(args, channels, size, out_dim)
    ssl_history = []
    # OpenMix bank remains on CPU (see build_custom_openmix_batch_from_bank); do not move N×A×V×C×H×W to CUDA.

    loss_history, loss_neg_history, val_history = train_osr_centralized(
        model, train_loader, args, device,
        test_loader=test_loader,
        known_classes=known_classes,
        method=args.method,
        num_total_classes=num_eval_labels,
        eval_every=5,
    )
    eval_train_loader = None if getattr(args, 'no_bls_evt', False) else train_loader
    results = evaluate_centralized_osr(
        model, test_loader, known_classes, has_negatives or is_openmix or is_openmix_bank, device,
        num_total_classes=num_eval_labels,
        use_kplus1=args.kplus1,
        integration_mode=integration_mode,
        train_loader=eval_train_loader,
        kplus1_auroc_eval=args.kplus1_auroc_eval,
    )

    print('Centralized OSR run complete.')
    print(f"  CS accuracy (closed-set): {results['cs_accuracy']:.2f}%")
    print(f"  OS accuracy (balanced binary): {results['os_accuracy']:.2f}%")
    print(f"  Unknown-sample accuracy (reject unknowns): {results['unknown_accuracy']:.2f}%")
    print(f"  AUROC ({results['score_type']}): {results['auroc']:.4f}")
    print(f"  FPR95 ({results['score_type']}): {results['fpr95']:.4f}")
    print(f"  AUPR-in: {results['aupr_in']:.4f}  AUPR-out: {results['aupr_out']:.4f}")
    print(f"  OSCR ({results['score_type']}): {results['oscr']:.4f}")

    wall_time_seconds = round(time.perf_counter() - run_start, 3)
    print(f"  Wall time (this run): {wall_time_seconds:.3f} s")

    save_results = not getattr(args, 'no_save_results', False)
    if save_results:
        # results / method / dataset / (Known_<classes> | N_known/variantX) / model / optimizer / epochs_<N> / hparams / ... / result_json | ...
        # Main & HP ablation: single folder per method (openmix, neg1, …); neg_integration_* lives under hparams/.
        # Negative / SSL ablation workspaces: keep path suffixes so k vs kk vs kplus1 do not collide.
        mode_suffix = {
            "kplus1": "_kplus1",
            "k": "",
            "kk": "_kk",
        }.get(integration_mode, "")
        method_saved = _method_label_for_saved_results(full_method, args.result_dir)
        if _flat_method_folder_layout(args.result_dir):
            path_method = method_saved
        elif is_openmix:
            path_method = f"{method_saved}_kplus1"
        elif is_openmix_bank:
            path_method = f"{method_saved}{mode_suffix}"
        else:
            path_method = f"{method_saved}{mode_suffix}" if has_negatives else method_saved
        if str(args.dataset).lower() in ("cifar10-100", "mnist-emnist", "cifar10+cifar100", "tiny-imagenet", "imagenet") and str(getattr(args, "pool", "") or "").strip():
            pool_name = str(args.pool).strip()
            pool_ver = str(getattr(args, "pool_version", "") or "").strip()
            pool_key = f"pool_{pool_name}{pool_ver}".replace(" ", "_")
            known_path_parts = [pool_key]
        else:
            known_path_parts = get_known_path_parts(args.dataset, known_classes)
        hp_parts = _hyperparam_path_parts(
            args,
            has_negatives or is_openmix or is_openmix_bank,
            integration_mode if (has_negatives or is_openmix_bank) else "kplus1",
        )
        base_dir = (
            Path(args.result_dir)
            / path_method
            / args.dataset
            / Path(*known_path_parts)
            / args.model
            / args.optimizer
            / f"epochs_{args.epochs_classifier}"
            / "hparams"
            / Path(*hp_parts)
        ).resolve()
        result_json_dir = base_dir / "result_json"
        confusion_matrix_dir = base_dir / "confusion_matrix"
        known_unknown_auroc_matrix_dir = base_dir / "known_unknown_auroc_matrix"
        model_weights_dir = base_dir / "model_weights"
        graphs_dir = base_dir / "graphs"
        for d in (result_json_dir, confusion_matrix_dir, known_unknown_auroc_matrix_dir, model_weights_dir, graphs_dir):
            d.mkdir(parents=True, exist_ok=True)

        seed = args.init_seed
        results_out = {
            'method': method_saved,
            'augmentations_full': get_augmentations_full(full_method),
            'wall_time_seconds': wall_time_seconds,
            'dataset': args.dataset,
            'model': args.model,
            'num_known_classes': k,
            'known_classes': known_classes,
            'epochs': args.epochs_classifier,
            'batch_size': args.batch_size,
            'cd_lr': args.cd_lr,
            'weight_decay': args.weight_decay,
            'dropout': args.dropout,
            'label_smoothing': args.label_smoothing,
            'sampling_mode': str(getattr(args, 'sampling_mode', 'uniform')),
            'max_train_samples_per_known_class': int(getattr(args, 'max_train_samples_per_known_class', 0) or 0),
            'max_test_samples_per_known_class': int(getattr(args, 'max_test_samples_per_known_class', 0) or 0),
            'pool': str(getattr(args, 'pool', '') or ''),
            'pool_version': str(getattr(args, 'pool_version', '') or ''),
            'use_batchnorm': int(args.use_batchnorm),
            'momentum': args.momentum,
            'seed': seed,
            'neg_integration': integration_mode if (has_negatives or is_openmix or is_openmix_bank) else None,
            'kplus1_auroc_eval': args.kplus1_auroc_eval if (has_negatives or is_openmix or is_openmix_bank) else None,
            'kplus1': args.kplus1 if (has_negatives or is_openmix or is_openmix_bank) else None,
            'openmix_bank_path': getattr(args, "openmix_bank_path", None) if is_openmix_bank else None,
            'openmix_bank_active_augs': getattr(args, "openmix_bank_active_augs", None) if is_openmix_bank else None,
            'neg_loss_lambda': getattr(args, 'neg_loss_lambda', 1.0)
            if ((has_negatives or is_openmix_bank) and integration_mode == 'k')
            else None,
            'ssl_method': args.ssl_method,
            'ssl_epochs': args.ssl_epochs if args.ssl_method != 'none' else None,
            'ssl_freeze_backbone': bool(args.ssl_freeze_backbone) if args.ssl_method != 'none' else None,
            'ssl_pretrain_final_loss': (ssl_history[-1]['loss'] if ssl_history else None),
            'cs_accuracy': results['cs_accuracy'],
            'os_accuracy': results['os_accuracy'],
            'unknown_accuracy': results['unknown_accuracy'],
            'known_accuracy': results['cs_accuracy'],
            'auroc': results['auroc'],
            'fpr95': results['fpr95'],
            'aupr_in': results['aupr_in'],
            'aupr_out': results['aupr_out'],
            'oscr': results['oscr'],
            'score_type': results['score_type'],
            'pairwise_auroc': results.get('pairwise_auroc', {}),
        }
        copy_extended_eval_metrics_to_results_out(results, results_out)
        json_path = result_json_dir / f"results_seed_{seed}.json"
        with open(json_path, 'w') as f:
            json.dump(results_out, f, indent=4)

        try:
            cm = np.array(results['confusion_matrix'])
            row_labels = results.get('confusion_matrix_row_labels', [f"row_{i}" for i in range(cm.shape[0])])
            col_labels = results.get('confusion_matrix_col_labels', [f"col_{j}" for j in range(cm.shape[1])])
            cm_json_path = confusion_matrix_dir / f"confusion_matrix_seed_{seed}.json"
            with open(cm_json_path, 'w') as f:
                json.dump({
                    'confusion_matrix': cm.tolist(),
                    'confusion_matrix_row_labels': list(row_labels),
                    'confusion_matrix_col_labels': list(col_labels),
                }, f, indent=2)
            cm_path = confusion_matrix_dir / f"confusion_matrix_seed_{seed}.png"
            n_rows, n_cols = cm.shape
            fig, ax = plt.subplots(figsize=(max(6, n_cols * 0.7), max(5, n_rows * 0.5)))
            im = ax.imshow(cm, cmap='Blues')
            ax.set_xticks(np.arange(n_cols))
            ax.set_yticks(np.arange(n_rows))
            ax.set_xticklabels(col_labels)
            ax.set_yticklabels(row_labels)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
            cm_max = cm.max()
            for i in range(n_rows):
                for j in range(n_cols):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm_max / 2 else "white")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title("Confusion matrix (true = known/unknown_*, pred = known/unknown)")
            fig.tight_layout()
            plt.savefig(cm_path, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Warning: could not save confusion matrix (JSON/PNG): {e}")

        try:
            _save_known_unknown_auroc_matrix(
                results.get("pairwise_auroc", {}),
                args.dataset,
                known_unknown_auroc_matrix_dir,
                seed,
            )
        except Exception as e:
            print(f"Warning: could not save known/unknown AUROC matrix (JSON/PNG): {e}")

        graph_json_path = graphs_dir / f"loss_and_scores_seed_{seed}.json"
        try:
            graph_data = {
                'train_loss': [float(x) for x in loss_history],
                'epoch': list(range(1, len(loss_history) + 1)),
            }
            if loss_neg_history:
                graph_data['train_loss_negative'] = [float(x) for x in loss_neg_history]
            if val_history:
                graph_data['val_epoch'] = [v['epoch'] for v in val_history]
                graph_data['val_cs_accuracy'] = [v['cs_accuracy'] for v in val_history]
                graph_data['val_os_accuracy'] = [v['os_accuracy'] for v in val_history]
                graph_data['val_unknown_accuracy'] = [v['unknown_accuracy'] for v in val_history]
                graph_data['val_known_accuracy'] = graph_data['val_cs_accuracy']
                graph_data['val_auroc'] = [v['auroc'] for v in val_history]
                graph_data['val_aupr_in'] = [v['aupr_in'] for v in val_history]
                graph_data['val_aupr_out'] = [v['aupr_out'] for v in val_history]
                if val_history and 'os_accuracy_bls' in val_history[0]:
                    graph_data['val_os_accuracy_bls'] = [v['os_accuracy_bls'] for v in val_history]
                if val_history and 'os_accuracy_evt' in val_history[0]:
                    graph_data['val_os_accuracy_evt'] = [v['os_accuracy_evt'] for v in val_history]
                if val_history and 'unknown_accuracy_bls' in val_history[0]:
                    graph_data['val_unknown_accuracy_bls'] = [v['unknown_accuracy_bls'] for v in val_history]
                if val_history and 'unknown_accuracy_evt' in val_history[0]:
                    graph_data['val_unknown_accuracy_evt'] = [v['unknown_accuracy_evt'] for v in val_history]
            with open(graph_json_path, 'w') as f:
                json.dump(graph_data, f, indent=2)
        except Exception as e:
            print(f"Warning: could not save loss/scores JSON to {graph_json_path}: {e}")

        graph_path = graphs_dir / f"loss_and_scores_seed_{seed}.png"
        try:
            fig, (ax_loss, ax_scores) = plt.subplots(2, 1, figsize=(10, 8), sharex=False)
            epochs_x = list(range(1, len(loss_history) + 1))
            ax_loss.plot(epochs_x, loss_history, 'b-', linewidth=2, label='Train loss (total)')
            if loss_neg_history:
                ax_loss.plot(epochs_x, loss_neg_history, 'r-', linewidth=2, label='Train loss (negative)')
            ax_loss.set_ylabel('Loss')
            ax_loss.set_title('Train loss vs epoch')
            ax_loss.legend(loc='upper right')
            ax_loss.grid(True, alpha=0.3)

            if val_history:
                ep = [v['epoch'] for v in val_history]
                ax_scores.plot(ep, [v['cs_accuracy'] for v in val_history], 'g-o', label='Validation acc (%)', markersize=6)
                ax_scores.plot(ep, [v['auroc'] * 100 for v in val_history], 'm-^', label='AUROC (x100)', markersize=6)
            ax_scores.set_xlabel('Epoch')
            ax_scores.set_ylabel('Score')
            ax_scores.set_title('Validation: accuracy & AUROC')
            ax_scores.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
            ax_scores.grid(True, alpha=0.3)
            fig.tight_layout(rect=[0, 0, 0.82, 1])
            plt.savefig(graph_path, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Warning: could not save loss/scores graph to {graph_path}: {e}")

        if args.save_classifier:
            model_path = model_weights_dir / f"model_seed_{seed}.pt"
            torch.save(model.state_dict(), model_path)
            print(f"Results saved to {base_dir} (JSON, confusion matrix, graphs, model: {model_path})")
        else:
            print(f"Results saved to {base_dir} (JSON, confusion matrix, graphs)")
    else:
        print("Results not saved (--no_save_results).")


if __name__ == '__main__':
    main()


