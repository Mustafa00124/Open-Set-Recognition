from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from methods.algorithms import parse_negative_method, train_osr_centralized
from dataloading.dataloader import get_osr_centralized_loaders, num_classes_total_for_dataset, num_eval_label_space_for_dataset
from dataloading.imagenet_manifest import IMAGENET_KNOWN_CLASSES
from eval.evaluation import evaluate_centralized_osr
from study.known_layouts import get_known_path_parts
from geometric.utils.ssl_embedding_training import train_contrastive_positive_embedding
from models.models import (
    ResNet18Custom,
    ResNet34Custom,
    ResNet50Custom,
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
)

from methods.augmentations.custom_negatives import generate_permutations

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _safe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _write_loss_curve_png(path, loss_history, loss_neg_history=None, val_history=None):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping loss curve PNG; matplotlib unavailable: {exc}", flush=True)
        return False

    epochs = list(range(1, len(loss_history) + 1))
    fig, ax_loss = plt.subplots(figsize=(8, 4.5), dpi=150)
    if epochs:
        ax_loss.plot(epochs, loss_history, label="Train loss", color="#1f77b4", linewidth=2)
    if loss_neg_history:
        neg_epochs = list(range(1, len(loss_neg_history) + 1))
        ax_loss.plot(neg_epochs, loss_neg_history, label="Negative loss", color="#ff7f0e", linewidth=1.6)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.25)

    val_history = val_history or []
    val_epochs = [int(v.get("epoch")) for v in val_history if v.get("epoch") is not None]
    cs_values = [_safe_float(v.get("cs_accuracy")) for v in val_history if v.get("epoch") is not None]
    os_values = [_safe_float(v.get("os_accuracy")) for v in val_history if v.get("epoch") is not None]
    if val_epochs and any(v is not None for v in cs_values + os_values):
        ax_acc = ax_loss.twinx()
        if any(v is not None for v in cs_values):
            ax_acc.plot(val_epochs, cs_values, label="CS accuracy", color="#2ca02c", linestyle="--", linewidth=1.5)
        if any(v is not None for v in os_values):
            ax_acc.plot(val_epochs, os_values, label="OS accuracy", color="#d62728", linestyle="--", linewidth=1.5)
        ax_acc.set_ylabel("Accuracy (%)")
        handles1, labels1 = ax_loss.get_legend_handles_labels()
        handles2, labels2 = ax_acc.get_legend_handles_labels()
        ax_loss.legend(handles1 + handles2, labels1 + labels2, loc="best")
    else:
        ax_loss.legend(loc="best")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


POS_SHORT_TO_INTERNAL = {
    "ra": "rand-augment",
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
}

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
    "pair:duplicate": "Original + duplicate",
    "pair:rotate": "Original + rotate",
    "pair:translate-x": "Original + translate-x",
    "pair:translate-y": "Original + translate-y",
    "pair:translate": "Original + translate",
    "pair:rotate-translate": "Original + rotate+translate",
    "randaug_neg": "RandAug (negatives)",
}

_BANK_NEG_TYPE_TO_AUG_INDEX = {
    "mixup": 0,
    "cutout": 1,
    "cutmix": 2,
    "shuffle": 3,
}


def normalize_model_name(name):
    key = str(name).strip() if name is not None else name
    return {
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
    }.get(key, key)


def build_model(args, channels, size, out_dim):
    n_k = 16
    model = normalize_model_name(getattr(args, "model", None))
    dataset = str(getattr(args, "dataset", "") or "").lower()
    dropout = float(getattr(args, "dropout", 0.0) or 0.0)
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
            in_channels=channels,
            input_size=size,
            n_kernels=n_k,
            out_dim=out_dim,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
        )
    if model == "SimpleCNN":
        return SimpleCNN(channels, size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm)
    if model == "SimpleCNN2":
        return SimpleCNN2(channels, size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm)
    if model == "SimpleCNN3":
        return SimpleCNN3(channels, size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm)
    if model == "SimpleCNN4":
        return SimpleCNN4(channels, size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm)
    if model == "SimpleCNN5":
        return SimpleCNN5(channels, size, n_kernels=n_k, out_dim=out_dim, dropout=dropout, use_batchnorm=use_batchnorm)
    if model == "vgg11":
        return VGG11BN(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == "vgg13":
        return VGG13BN(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == "vgg16":
        return VGG16BN(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == "resnet18":
        return ResNet18Custom(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == "resnet34":
        return ResNet34Custom(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    if model == "resnet50":
        return ResNet50Custom(in_channels=channels, input_size=size, out_dim=out_dim, dropout=dropout)
    raise NotImplementedError(f"Model {model} not supported.")


def _normalize_positive_aug(pos_token):
    if not pos_token or pos_token == "none":
        return "none"
    if pos_token == "pos":
        return "pair:rand-augment"
    if pos_token in POS_SHORT_TO_INTERNAL:
        return POS_SHORT_TO_INTERNAL[pos_token]
    if pos_token == "rand-augment":
        return "rand-augment"
    if str(pos_token).startswith("pair:"):
        return pos_token
    return "none"


def parse_method(method_str):
    s = str(method_str or "none").strip()
    if s == "openmix_og":
        return "openmix_og", "none"
    if s in ("openmix_bank", "negative"):
        return "openmix_bank", "none"
    if s == "openmix_bank_ra":
        return "openmix_bank", "pair:rand-augment"
    if s == "none":
        return "none", "none"
    if s == "pos":
        return "none", "pair:rand-augment"
    if s.startswith("p_"):
        return "none", _normalize_positive_aug(s[2:].strip() or "ra")
    if s.startswith("positive_"):
        return "none", _normalize_positive_aug(s[len("positive_") :].strip() or "rand-augment")
    if s.startswith("n_") or s.startswith("negative_") or s.startswith("negatives_"):
        return s, "none"
    if s.startswith("b_"):
        rest = s[2:].strip()
        return (("n_" + rest) if rest and not rest.startswith("n_") else rest or "none"), "pair:rand-augment"
    return s, "none"


def bank_active_augs_for_negative_method(method_str):
    neg_types = parse_negative_method(method_str) or []
    if not neg_types or not set(neg_types).issubset(set(_BANK_NEG_TYPE_TO_AUG_INDEX)):
        return None
    out = []
    for t in neg_types:
        idx = _BANK_NEG_TYPE_TO_AUG_INDEX[t]
        if idx not in out:
            out.append(idx)
    return out or None


def get_augmentations_full(method_str):
    neg_method, pos_aug = parse_method(method_str)
    full = []
    neg_types = parse_negative_method(neg_method) or []
    full.extend(AUGMENTATION_FULL_NAMES.get(t, t) for t in neg_types)
    if pos_aug and pos_aug != "none":
        full.append(AUGMENTATION_FULL_NAMES.get(pos_aug, pos_aug))
    ms = str(method_str or "").strip()
    if ms in ("openmix_bank", "negative"):
        full.append("Negative bank")
    if ms == "openmix_bank_ra":
        full.extend(["Negative bank", "RandAugment"])
    return full


def _fmt_float_for_path(x):
    try:
        return f"{float(x):.3g}"
    except Exception:
        return str(x)


def _hyperparam_path_parts(args, has_negatives, integration_mode):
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
    method = str(getattr(args, "method", "") or "").strip()
    if method in ("openmix_bank", "negative", "openmix_bank_ra"):
        active = str(getattr(args, "openmix_bank_active_augs", "all") or "all").strip().lower()
        if active not in ("all", "", "*"):
            parts.append(f"bank_active_{active.replace(',', '-').replace(' ', '')}")
    return parts


def _saved_method_label(method_str):
    s = str(method_str or "").strip()
    if s in ("ssl", "contrastive_ssl", "ssl_contrastive", "contrastive_positive", "simclr"):
        return "ssl"
    if s == "openmix_bank_ra":
        return "combined"
    if s in ("openmix_bank", "negative"):
        return "negative"
    return s


def _openmix_bank_path_stem(args):
    nv = int(getattr(args, "openmix_bank_num_versions", 5))
    gc = int(getattr(args, "openmix_max_grabcut", 32))
    ds = str(getattr(args, "dataset", "")).lower()
    stem_ds = (
        "cifar10"
        if ds == "cifar10-100"
        else ("mnist" if ds == "mnist-emnist" else ("mnist_emnist" if ds == "mnist+emnist" else args.dataset))
    )
    return f"{stem_ds}_fulltrain_gc{gc}_nv{nv}"


def _openmix_bank_dataset_stem(args):
    return _openmix_bank_path_stem(args).split("_fulltrain_gc", 1)[0]


def _openmix_bank_root(args):
    return Path(args.datadir) / "openmix_neg_banks" / _openmix_bank_dataset_stem(args)


def _openmix_bank_paths(args):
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


def _is_ssl_embedding_run(args) -> bool:
    method = str(getattr(args, "method", "") or "").strip().lower()
    ssl_method = str(getattr(args, "ssl_method", "none") or "none").strip().lower()
    return method in {"ssl", "contrastive_ssl", "ssl_contrastive", "contrastive_positive", "simclr"} or ssl_method not in {
        "",
        "none",
        "off",
        "false",
        "0",
    }


def _ssl_hyperparam_path_parts(args) -> list[str]:
    return [
        f"batch_size_{args.batch_size}",
        f"ssl_method_{str(args.ssl_method or 'contrastive_positive')}",
        f"ssl_epochs_{int(args.ssl_epochs)}",
        f"ssl_lr_{_fmt_float_for_path(args.ssl_lr)}",
        f"ssl_weight_decay_{_fmt_float_for_path(args.ssl_weight_decay)}",
        f"ssl_temperature_{_fmt_float_for_path(args.ssl_temperature)}",
        f"ssl_eval_every_{int(args.ssl_eval_every)}",
        f"ssl_patience_{int(args.ssl_patience)}",
        f"ssl_monitor_{str(args.ssl_monitor)}",
        f"dropout_{_fmt_float_for_path(args.dropout)}",
        f"use_batchnorm_{1 if bool(args.use_batchnorm) else 0}",
    ]


def _openmix_bank_write_path(args):
    if getattr(args, "openmix_bank_path", None):
        return Path(args.openmix_bank_path)
    p6, _ = _openmix_bank_paths(args)
    return p6


def _parse_args():
    parser = argparse.ArgumentParser(description="Train one custom data-diversity embedding model.")
    parser.add_argument("--dataset", default="cifar10+cifar100")
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", default="none")
    parser.add_argument("--init_seed", type=int, default=1)
    parser.add_argument("--known_classes", default="110")
    parser.add_argument("--datadir", default="./data")
    parser.add_argument("--result_dir", default="geometry_results/diversity")
    parser.add_argument("--pool", default="")
    parser.add_argument("--pool_version", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cd_lr", type=float, default=0.01)
    parser.add_argument("--epochs_classifier", type=int, default=100)
    parser.add_argument("--optimizer", default="sgd", choices=["sgd", "adam", "adamw"])
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--sampling_mode", default="uniform")
    parser.add_argument("--use_batchnorm", type=int, default=1)
    parser.add_argument("--grid_size", type=int, default=2)
    parser.add_argument("--permutation_path", default=str(PROJECT_ROOT / "data" / "openmix_neg_banks" / "permutations.pt"))
    parser.add_argument("--neg_integration", default="kplus1", choices=["kplus1", "k", "kk"])
    parser.add_argument("--no_kplus1", action="store_true")
    parser.add_argument("--neg_loss_lambda", type=float, default=1.0)
    parser.add_argument("--kplus1_auroc_eval", default="mls", choices=["mls", "unknown_head"])
    parser.add_argument("--openmix_max_grabcut", type=int, default=32)
    parser.add_argument("--openmix_bank_path", default=None)
    parser.add_argument("--openmix_bank_rebuild", action="store_true")
    parser.add_argument("--openmix_bank_num_versions", type=int, default=5)
    parser.add_argument("--openmix_bank_active_augs", default="0,1,2,3")
    parser.add_argument("--max_train_samples_per_known_class", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--max_test_samples_per_known_class", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_method", default="none", help=argparse.SUPPRESS)
    parser.add_argument("--ssl_epochs", type=int, default=10, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_lr", type=float, default=1e-3, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_weight_decay", type=float, default=1e-5, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_temperature", type=float, default=0.2, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_mask_ratio", type=float, default=0.4, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_mask_block_size", type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_freeze_backbone", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ssl_eval_every", type=int, default=5, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_patience", type=int, default=10, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_min_delta", type=float, default=1e-4, help=argparse.SUPPRESS)
    parser.add_argument("--ssl_monitor", default="neighborhood_purity_k10", help=argparse.SUPPRESS)
    parser.add_argument("--ssl_eval_max_samples", type=int, default=4096, help=argparse.SUPPRESS)
    parser.add_argument("--progress_file", default=None)
    parser.add_argument("--no_bls_evt", action="store_true")
    return parser.parse_args()


def _known_classes(args, num_classes_total):
    parts = [c.strip() for c in str(args.known_classes or "").split(",") if c.strip()]
    if len(parts) == 1 and parts[0].isdigit():
        n = int(parts[0])
        if n < 1 or n > num_classes_total:
            raise ValueError(f"known_classes scalar must be in [1, {num_classes_total}] for {args.dataset}")
        return list(range(n))
    values = [int(c) for c in parts]
    if not values:
        raise ValueError("--known_classes must be non-empty")
    for c in values:
        if c < 0 or c >= num_classes_total:
            raise ValueError(f"Class {c} is outside [0, {num_classes_total - 1}] for {args.dataset}")
    return values


def _prepare_openmix_bank(args, device, num_classes_total):
    from methods.openmix.openmix_train import parse_openmix_bank_active_augs, precompute_openmix_negative_bank

    read_path = _resolve_openmix_bank_read_path(args)
    write_path = _openmix_bank_write_path(args)
    if args.openmix_bank_rebuild or not read_path.is_file():
        is_imagenet = str(args.dataset).lower() == "imagenet"
        full_known = list(IMAGENET_KNOWN_CLASSES) if is_imagenet else list(range(num_classes_total_for_dataset(args.dataset)))
        bank_loader_args = SimpleNamespace(**vars(args))
        if is_imagenet:
            bank_loader_args.pool = "canonical"
            bank_loader_args.pool_version = "canonical"
        det_loader, _, _ = get_osr_centralized_loaders(
            args.dataset,
            args.datadir,
            known_classes=full_known,
            train_bs=args.batch_size,
            test_bs=256,
            drop_last=False,
            positive_aug="none",
            args=bank_loader_args,
        )
        print(f"Precomputing OpenMix negative bank -> {write_path}", flush=True)
        ds_key = str(args.dataset).lower()
        bank_ds = (
            "cifar10"
            if ds_key == "cifar10-100"
            else ("mnist" if ds_key == "mnist-emnist" else ("mnist-emnist" if ds_key == "mnist+emnist" else args.dataset))
        )
        precompute_openmix_negative_bank(
            det_loader.dataset,
            bank_ds,
            device,
            max_grabcut=int(args.openmix_max_grabcut),
            out_path=str(write_path),
            num_stochastic_versions=int(args.openmix_bank_num_versions),
            grid_size=int(args.grid_size),
            perm_path=str(Path(args.permutation_path).resolve()),
            bank_dtype="float16" if str(args.dataset).lower() == "imagenet" else "float32",
            dense_bank_row_indices=is_imagenet,
        )
        read_path = write_path
    else:
        print(f"OpenMix bank: using existing file {read_path}", flush=True)

    try:
        payload = torch.load(read_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(read_path, map_location="cpu")
    bank_t = payload["bank"]
    if bank_t.dim() != 6:
        raise SystemExit(f"OpenMix bank: expected 6D tensor [N,A,V,C,H,W]; got {tuple(bank_t.shape)}")
    got_v = int(payload["num_stochastic_versions"]) if "num_stochastic_versions" in payload else int(bank_t.size(2))
    if got_v != int(args.openmix_bank_num_versions):
        raise SystemExit(
            f"OpenMix bank incompatible: expected V={args.openmix_bank_num_versions}, got {got_v}. "
            "Use --openmix_bank_rebuild or match --openmix_bank_num_versions."
        )
    active = parse_openmix_bank_active_augs(args.openmix_bank_active_augs, int(bank_t.size(1)))
    args._openmix_bank_active_indices = active
    args._openmix_negative_bank_valid_mask = payload.get("valid_mask").cpu() if payload.get("valid_mask") is not None else None
    args._openmix_negative_bank_tensor = bank_t.cpu()
    args.openmix_bank_path = str(read_path.resolve())


def main():
    args = _parse_args()
    full_method = str(args.method).strip()
    ssl_embedding_run = _is_ssl_embedding_run(args)
    if ssl_embedding_run and str(args.ssl_method or "none").strip().lower() in {"", "none"}:
        args.ssl_method = "contrastive_positive"
    negative_method, positive_aug = parse_method(full_method)
    args.method = negative_method
    args.method_display = full_method

    bank_active = None if ssl_embedding_run else bank_active_augs_for_negative_method(args.method)
    if bank_active is not None:
        args.method = "openmix_bank"
        args.openmix_bank_active_augs = ",".join(str(i) for i in bank_active)
    elif not ssl_embedding_run and parse_negative_method(negative_method) is not None:
        raise SystemExit("Only bank-backed negatives are supported for diversity training.")

    random.seed(args.init_seed)
    np.random.seed(args.init_seed)
    torch.manual_seed(args.init_seed)

    run_start = time.perf_counter()
    num_classes_total = num_classes_total_for_dataset(args.dataset)
    num_eval_labels = num_eval_label_space_for_dataset(args.dataset)
    known_classes = _known_classes(args, num_classes_total)
    k = len(known_classes)

    is_openmix_bank = (not ssl_embedding_run) and (full_method in ("openmix_bank", "negative", "openmix_bank_ra") or bank_active is not None)
    has_negatives = (not ssl_embedding_run) and parse_negative_method(args.method) is not None
    if is_openmix_bank or has_negatives:
        integration_mode = args.neg_integration
        if args.no_kplus1 and integration_mode == "kplus1":
            integration_mode = "k"
        args.neg_integration = integration_mode
        args.kplus1 = integration_mode == "kplus1"
        out_dim = k + 1 if integration_mode == "kplus1" else 2 * k if integration_mode == "kk" else k
    else:
        integration_mode = "none"
        args.neg_integration = "none"
        args.kplus1 = False
        out_dim = k
    args.num_known_classes = k

    ds_key = str(args.dataset).lower()
    channels, size = (3, 28) if ds_key in ("mnist-emnist", "mnist+emnist") else (3, 64) if ds_key == "imagenet" else (3, 32)
    device = torch.device(args.device)
    print(
        f"Custom diversity training: dataset={args.dataset}, method={full_method}, "
        f"model={args.model}, seed={args.init_seed}, known={len(known_classes)}",
        flush=True,
    )

    if has_negatives and ("shuffle" in (parse_negative_method(args.method) or [])):
        if not Path(args.permutation_path).exists():
            generate_permutations(grid_size=args.grid_size, save_path=args.permutation_path)

    if is_openmix_bank:
        _prepare_openmix_bank(args, device, num_classes_total)

    loader_positive_aug = "pair:rand-augment-v2" if ssl_embedding_run else positive_aug
    train_loader, test_loader, _ = get_osr_centralized_loaders(
        args.dataset,
        args.datadir,
        known_classes=known_classes,
        train_bs=args.batch_size,
        test_bs=256,
        drop_last=False,
        positive_aug=loader_positive_aug,
        args=args,
        return_train_sample_index=bool(is_openmix_bank),
        train_shuffle=True,
    )

    model = build_model(args, channels, size, out_dim)
    ssl_history = []
    if ssl_embedding_run:
        ssl_history = train_contrastive_positive_embedding(
            model,
            train_loader,
            device=device,
            channels=channels,
            size=size,
            epochs=int(args.ssl_epochs),
            lr=float(args.ssl_lr),
            weight_decay=float(args.ssl_weight_decay),
            temperature=float(args.ssl_temperature),
            validation_loader=test_loader,
            eval_every=int(args.ssl_eval_every),
            patience=int(args.ssl_patience),
            min_delta=float(args.ssl_min_delta),
            monitor=str(args.ssl_monitor),
            eval_max_samples=int(args.ssl_eval_max_samples),
            eval_seed=int(args.init_seed),
            progress_file=args.progress_file,
        )
        best_epoch = None
        best_monitor_score = None
        restored_best_epoch = None
        stop_reason = None
        if ssl_history:
            last_hist = ssl_history[-1]
            best_epoch = last_hist.get("best_epoch")
            best_monitor_score = last_hist.get("best_monitor_score")
            restored_best_epoch = last_hist.get("restored_best_epoch")
            stop_reason = last_hist.get("stop_reason")
        wall_time_seconds = round(time.perf_counter() - run_start, 3)
        method_saved = "ssl"
        if str(args.dataset).lower() == "imagenet" and str(getattr(args, "pool", "") or "").strip():
            known_path_parts = [f"pool_{str(args.pool).strip()}{str(getattr(args, 'pool_version', '') or '').strip()}".replace(" ", "_")]
        else:
            known_path_parts = get_known_path_parts(args.dataset, known_classes)
        base_dir = (
            Path(args.result_dir)
            / method_saved
            / args.dataset
            / Path(*known_path_parts)
            / normalize_model_name(args.model)
            / "ssl"
            / f"epochs_{int(args.ssl_epochs)}"
            / "hparams"
            / Path(*_ssl_hyperparam_path_parts(args))
        ).resolve()
        result_json_dir = base_dir / "result_json"
        model_weights_dir = base_dir / "model_weights"
        graphs_dir = base_dir / "graphs"
        for path in (result_json_dir, model_weights_dir, graphs_dir):
            path.mkdir(parents=True, exist_ok=True)

        results_out = {
            "artifact_kind": "data_diversity_custom_ssl_embedding",
            "embedding_kind": "custom_ssl",
            "method": method_saved,
            "source_method": full_method,
            "augmentations_full": ["Contrastive positive augmentation"],
            "positive_aug": loader_positive_aug,
            "dataset": args.dataset,
            "model": normalize_model_name(args.model),
            "num_known_classes": k,
            "known_classes": known_classes,
            "pool": str(getattr(args, "pool", "") or ""),
            "pool_version": str(getattr(args, "pool_version", "") or ""),
            "epochs": int(args.ssl_epochs),
            "batch_size": int(args.batch_size),
            "cd_lr": None,
            "ssl_method": args.ssl_method,
            "ssl_epochs": int(args.ssl_epochs),
            "ssl_lr": float(args.ssl_lr),
            "ssl_weight_decay": float(args.ssl_weight_decay),
            "ssl_temperature": float(args.ssl_temperature),
            "ssl_eval_every": int(args.ssl_eval_every),
            "ssl_patience": int(args.ssl_patience),
            "ssl_min_delta": float(args.ssl_min_delta),
            "ssl_monitor": str(args.ssl_monitor),
            "ssl_eval_max_samples": int(args.ssl_eval_max_samples),
            "ssl_pretrain_final_loss": (ssl_history[-1]["loss"] if ssl_history else None),
            "ssl_best_epoch": best_epoch,
            "ssl_best_monitor_score": best_monitor_score,
            "ssl_restored_best_epoch": restored_best_epoch,
            "ssl_stop_reason": stop_reason,
            "ssl_validation_history": ssl_history,
            "weight_decay": float(args.weight_decay),
            "dropout": float(args.dropout),
            "label_smoothing": float(args.label_smoothing),
            "sampling_mode": str(args.sampling_mode),
            "use_batchnorm": int(args.use_batchnorm),
            "momentum": float(args.momentum),
            "seed": int(args.init_seed),
            "neg_integration": None,
            "kplus1_auroc_eval": None,
            "kplus1": None,
            "openmix_bank_path": None,
            "openmix_bank_active_augs": None,
            "train_loss": [float(item["loss"]) for item in ssl_history],
            "train_loss_negative": [],
            "val_history": [],
            "cs_accuracy": None,
            "os_accuracy": None,
            "unknown_accuracy": None,
            "known_accuracy": None,
            "auroc": None,
            "fpr95": None,
            "aupr_in": None,
            "aupr_out": None,
            "oscr": None,
            "score_type": "ssl_embedding",
            "wall_time_seconds": wall_time_seconds,
        }
        json_path = result_json_dir / f"results_seed_{int(args.init_seed)}.json"
        json_path.write_text(json.dumps(results_out, indent=2), encoding="utf-8")

        model_path = model_weights_dir / f"model_seed_{int(args.init_seed)}.pt"
        torch.save(model.state_dict(), model_path)

        loss_curve_path = graphs_dir / f"loss_curve_seed_{int(args.init_seed)}.png"
        loss_curve_saved = _write_loss_curve_png(
            loss_curve_path,
            [float(item["loss"]) for item in ssl_history],
        )
        final_accuracy_out = {
            "artifact_kind": "data_diversity_training_final_accuracy",
            "embedding_kind": "custom_ssl",
            "dataset": args.dataset,
            "method": method_saved,
            "source_method": full_method,
            "model": normalize_model_name(args.model),
            "seed": int(args.init_seed),
            "epochs": int(args.ssl_epochs),
            "final_train_loss": _safe_float(ssl_history[-1]["loss"] if ssl_history else None),
            "best_epoch": best_epoch,
            "best_monitor_score": best_monitor_score,
            "restored_best_epoch": restored_best_epoch,
            "stop_reason": stop_reason,
            "final_train_loss_negative": None,
            "final_validation": None,
            "final_evaluation": {},
            "paths": {
                "results_json": str(json_path),
                "loss_curve_png": str(loss_curve_path) if loss_curve_saved else None,
                "model_weights": str(model_path),
            },
            "wall_time_seconds": wall_time_seconds,
        }
        final_accuracy_path = result_json_dir / f"final_accuracy_seed_{int(args.init_seed)}.json"
        final_accuracy_path.write_text(json.dumps(final_accuracy_out, indent=2), encoding="utf-8")
        print(f"Custom SSL embedding training complete. Saved model: {model_path}", flush=True)
        return

    loss_history, loss_neg_history, val_history = train_osr_centralized(
        model,
        train_loader,
        args,
        device,
        test_loader=test_loader,
        known_classes=known_classes,
        method=args.method,
        num_total_classes=num_eval_labels,
        eval_every=5,
    )

    eval_train_loader = None if getattr(args, "no_bls_evt", False) else train_loader
    results = evaluate_centralized_osr(
        model,
        test_loader,
        known_classes,
        has_negatives or is_openmix_bank,
        device,
        num_total_classes=num_eval_labels,
        use_kplus1=args.kplus1,
        integration_mode=integration_mode,
        train_loader=eval_train_loader,
        kplus1_auroc_eval=args.kplus1_auroc_eval,
    )

    wall_time_seconds = round(time.perf_counter() - run_start, 3)
    method_saved = _saved_method_label(full_method)
    if str(args.dataset).lower() == "imagenet" and str(getattr(args, "pool", "") or "").strip():
        known_path_parts = [f"pool_{str(args.pool).strip()}{str(getattr(args, 'pool_version', '') or '').strip()}".replace(" ", "_")]
    else:
        known_path_parts = get_known_path_parts(args.dataset, known_classes)
    hp_parts = _hyperparam_path_parts(args, has_negatives or is_openmix_bank, integration_mode)
    base_dir = (
        Path(args.result_dir)
        / method_saved
        / args.dataset
        / Path(*known_path_parts)
        / normalize_model_name(args.model)
        / args.optimizer
        / f"epochs_{args.epochs_classifier}"
        / "hparams"
        / Path(*hp_parts)
    ).resolve()
    result_json_dir = base_dir / "result_json"
    model_weights_dir = base_dir / "model_weights"
    graphs_dir = base_dir / "graphs"
    for path in (result_json_dir, model_weights_dir, graphs_dir):
        path.mkdir(parents=True, exist_ok=True)

    results_out = {
        "artifact_kind": "data_diversity_custom_model",
        "method": method_saved,
        "source_method": full_method,
        "augmentations_full": get_augmentations_full(full_method),
        "dataset": args.dataset,
        "model": normalize_model_name(args.model),
        "num_known_classes": k,
        "known_classes": known_classes,
        "pool": str(getattr(args, "pool", "") or ""),
        "pool_version": str(getattr(args, "pool_version", "") or ""),
        "epochs": int(args.epochs_classifier),
        "batch_size": int(args.batch_size),
        "cd_lr": float(args.cd_lr),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "label_smoothing": float(args.label_smoothing),
        "sampling_mode": str(args.sampling_mode),
        "use_batchnorm": int(args.use_batchnorm),
        "momentum": float(args.momentum),
        "seed": int(args.init_seed),
        "neg_integration": integration_mode if (has_negatives or is_openmix_bank) else None,
        "kplus1_auroc_eval": args.kplus1_auroc_eval if (has_negatives or is_openmix_bank) else None,
        "kplus1": bool(args.kplus1) if (has_negatives or is_openmix_bank) else None,
        "openmix_bank_path": getattr(args, "openmix_bank_path", None) if is_openmix_bank else None,
        "openmix_bank_active_augs": getattr(args, "openmix_bank_active_augs", None) if is_openmix_bank else None,
        "ssl_method": args.ssl_method,
        "ssl_epochs": args.ssl_epochs if args.ssl_method != "none" else None,
        "ssl_pretrain_final_loss": (ssl_history[-1]["loss"] if ssl_history else None),
        "train_loss": [float(x) for x in loss_history],
        "train_loss_negative": [float(x) for x in loss_neg_history],
        "val_history": val_history,
        "cs_accuracy": results["cs_accuracy"],
        "os_accuracy": results["os_accuracy"],
        "unknown_accuracy": results["unknown_accuracy"],
        "known_accuracy": results["cs_accuracy"],
        "auroc": results["auroc"],
        "fpr95": results["fpr95"],
        "aupr_in": results["aupr_in"],
        "aupr_out": results["aupr_out"],
        "oscr": results["oscr"],
        "score_type": results["score_type"],
        "wall_time_seconds": wall_time_seconds,
    }
    json_path = result_json_dir / f"results_seed_{int(args.init_seed)}.json"
    json_path.write_text(json.dumps(results_out, indent=2), encoding="utf-8")

    model_path = model_weights_dir / f"model_seed_{int(args.init_seed)}.pt"
    torch.save(model.state_dict(), model_path)

    loss_curve_path = graphs_dir / f"loss_curve_seed_{int(args.init_seed)}.png"
    loss_curve_saved = _write_loss_curve_png(
        loss_curve_path,
        [float(x) for x in loss_history],
        [float(x) for x in loss_neg_history],
        val_history,
    )

    final_accuracy_out = {
        "artifact_kind": "data_diversity_training_final_accuracy",
        "dataset": args.dataset,
        "method": method_saved,
        "source_method": full_method,
        "model": normalize_model_name(args.model),
        "seed": int(args.init_seed),
        "epochs": int(args.epochs_classifier),
        "final_train_loss": _safe_float(loss_history[-1] if loss_history else None),
        "final_train_loss_negative": _safe_float(loss_neg_history[-1] if loss_neg_history else None),
        "final_validation": val_history[-1] if val_history else None,
        "final_evaluation": {
            "cs_accuracy": _safe_float(results.get("cs_accuracy")),
            "os_accuracy": _safe_float(results.get("os_accuracy")),
            "unknown_accuracy": _safe_float(results.get("unknown_accuracy")),
            "known_accuracy": _safe_float(results.get("cs_accuracy")),
            "auroc": _safe_float(results.get("auroc")),
            "fpr95": _safe_float(results.get("fpr95")),
            "aupr_in": _safe_float(results.get("aupr_in")),
            "aupr_out": _safe_float(results.get("aupr_out")),
            "oscr": _safe_float(results.get("oscr")),
            "score_type": results.get("score_type"),
        },
        "paths": {
            "results_json": str(json_path),
            "loss_curve_png": str(loss_curve_path) if loss_curve_saved else None,
            "model_weights": str(model_path),
        },
        "wall_time_seconds": wall_time_seconds,
    }
    final_accuracy_path = result_json_dir / f"final_accuracy_seed_{int(args.init_seed)}.json"
    final_accuracy_path.write_text(json.dumps(final_accuracy_out, indent=2), encoding="utf-8")
    print(f"Custom diversity training complete. Saved model: {model_path}", flush=True)


if __name__ == "__main__":
    main()

