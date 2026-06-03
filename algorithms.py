import math
import itertools
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
from torchvision import transforms
from torchvision.transforms import GaussianBlur
from torchvision.utils import save_image

from models import (
    SimpleCNN,
    SimpleCNN2,
    SimpleCNN3,
    SimpleCNN4,
    SimpleCNN5,
    VGG11BN,
    VGG13BN,
    VGG16BN,
    ResNet18Custom,
    ResNet34Custom,
    ResNet50Custom,
)


def _tqdm_file_for_training():
    """tqdm uses isatty() to pick terminal mode (\\r in-place) vs. log mode (newline per refresh).
    Queue runner / pipes make stdout non-TTY; wrap so batch bars still update like a real console."""
    if sys.stdout.isatty():
        return sys.stdout

    class _StdoutAsTTY:
        __slots__ = ("_f",)

        def __init__(self, f):
            self._f = f

        def write(self, s):
            return self._f.write(s)

        def flush(self):
            return self._f.flush()

        def isatty(self):
            return True

        def fileno(self):
            return self._f.fileno()

    return _StdoutAsTTY(sys.stdout)
from evaluation import evaluate_centralized_osr
from ssl_algorithms import SSLPretrainConfig, pretrain_ssl
try:
    from Baselines.custom_negatives import (
        generate_shuffled_tensors,
        smooth_patch_edges,
        cut,
        rot,
        blur,
        FastGradientSignUntargeted,
        FGSMUntilPositive,
    )
except ImportError:
    from custom_negatives import (
        generate_shuffled_tensors,
        smooth_patch_edges,
        cut,
        rot,
        blur,
        FastGradientSignUntargeted,
        FGSMUntilPositive,
    )


def build_local_model(global_model, model_name, device):
    dropout_obj = getattr(global_model, "dropout", 0.0)
    dropout = float(dropout_obj.p) if isinstance(dropout_obj, nn.Dropout) else float(dropout_obj)
    use_batchnorm = bool(getattr(global_model, "use_batchnorm", True))
    if model_name == "SimpleCNN":
        model = SimpleCNN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            n_kernels=global_model.n_kernels,
            out_dim=global_model.out_dim,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
        )
    elif model_name == "SimpleCNN2":
        model = SimpleCNN2(
            in_channels=global_model.channels,
            input_size=global_model.size,
            n_kernels=global_model.n_kernels,
            out_dim=global_model.out_dim,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
        )
    elif model_name in ("SimpleCNN3", "SimpleCNN4", "SimpleCNN5"):
        cls = {"SimpleCNN3": SimpleCNN3, "SimpleCNN4": SimpleCNN4, "SimpleCNN5": SimpleCNN5}[model_name]
        model = cls(
            in_channels=global_model.channels,
            input_size=global_model.size,
            n_kernels=global_model.n_kernels,
            out_dim=global_model.out_dim,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
        )
    elif model_name == "vgg11":
        model = VGG11BN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
            dropout=dropout,
        )
    elif model_name == "vgg13":
        model = VGG13BN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
            dropout=dropout,
        )
    elif model_name == "vgg16":
        model = VGG16BN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
            dropout=dropout,
        )
    elif model_name == "resnet18":
        model = ResNet18Custom(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
            dropout=dropout,
        )
    elif model_name == "resnet34":
        model = ResNet34Custom(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
            dropout=dropout,
        )
    elif model_name == "resnet50":
        model = ResNet50Custom(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
            dropout=dropout,
        )
    else:
        raise NotImplementedError(f"Model {model_name} not supported.")
    return model.to(device)


def build_optimizer(model, args):
    params = filter(lambda p: p.requires_grad, model.parameters())
    if args.optimizer == "sgd":
        return optim.SGD(
            params,
            lr=args.cd_lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "adamw":
        return optim.AdamW(params, lr=args.cd_lr, weight_decay=args.weight_decay)
    return optim.Adam(params, lr=args.cd_lr, weight_decay=args.weight_decay)


def _unwrap_output(out):
    if isinstance(out, tuple):
        return out[-1]
    return out


def _build_ce_criterion(args, device):
    smoothing = float(getattr(args, "label_smoothing", 0.0))
    return nn.CrossEntropyLoss(label_smoothing=smoothing).to(device)


def _build_augmentations(sz):
    aug_crop = transforms.RandomChoice([
        transforms.RandomResizedCrop(sz, scale=(0.1, 0.33)),
        transforms.Lambda(lambda img: blur(img)),
        transforms.RandomErasing(p=1, scale=(0.33, 0.5)),
        transforms.Lambda(lambda img: cut(img)),
        transforms.Lambda(lambda img: rot(img)),
        transforms.Lambda(lambda img: cut(img)),
        transforms.Lambda(lambda img: rot(img)),
    ])
    return transforms.RandomChoice([
        transforms.Lambda(lambda img: aug_crop(img)),
    ])


def _augment_batch(X, aug, device):
    x_cpu = X.detach().cpu()
    augmented = []
    for i in range(x_cpu.size(0)):
        augmented.append(aug(x_cpu[i]))
    return torch.stack(augmented).to(device)


def _build_neg_labels(batch_size, strategy, num_classes, device, label_offset=0):
    if strategy == "random":
        return torch.randint(0, num_classes, (batch_size,), device=device) + label_offset
    return torch.zeros(batch_size, dtype=torch.long, device=device)


def _freeze_backbone_after_ssl(model):
    """
    Freeze backbone (everything before classifier) and keep classifier trainable.
    Uses model.freeze_feature_extractor() when available.
    """
    if hasattr(model, "freeze_feature_extractor"):
        model.freeze_feature_extractor()
        return
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad = True
    print("Backbone frozen after SSL pretraining.")


def ssl_pretrain_backbone(model, train_loader, args, device):
    """
    Optional SSL pretraining stage executed before supervised OSR training.
    If args.ssl_method == 'none', this is a no-op.
    Returns: ssl_history list.
    """
    ssl_method = str(getattr(args, "ssl_method", "none")).strip().lower()
    if ssl_method in ("", "none"):
        return []

    cfg = SSLPretrainConfig(
        method=ssl_method,
        epochs=int(getattr(args, "ssl_epochs", 10)),
        lr=float(getattr(args, "ssl_lr", 1e-3)),
        weight_decay=float(getattr(args, "ssl_weight_decay", 1e-5)),
        temperature=float(getattr(args, "ssl_temperature", 0.2)),
        grid_size=int(getattr(args, "grid_size", 2)),
        permutation_path=str(getattr(args, "permutation_path", "permutations.pt")),
        mask_ratio=float(getattr(args, "ssl_mask_ratio", 0.4)),
        mask_block_size=int(getattr(args, "ssl_mask_block_size", 4)),
        image_size=int(getattr(model, "size", 32)),
        dataset=getattr(args, "dataset", None),
        args=args,
    )

    print(f"Starting SSL pretraining: method={cfg.method}, epochs={cfg.epochs}")
    model, _, ssl_history = pretrain_ssl(model, train_loader, device, cfg)
    if bool(getattr(args, "ssl_freeze_backbone", False)):
        _freeze_backbone_after_ssl(model)
    return ssl_history


def _repeat_to_match_rows(x, target_rows):
    """
    Repeat rows of x in contiguous blocks to reach target_rows.
    Expected usage: x has B rows and target_rows is n * B.
    """
    if x is None or x.size(0) == 0 or target_rows <= 0:
        return x
    base = x.size(0)
    if target_rows == base:
        return x
    factor = max(1, target_rows // base)
    y = torch.cat([x] * factor, dim=0)
    if y.size(0) < target_rows:
        need = target_rows - y.size(0)
        y = torch.cat([y, x[:need]], dim=0)
    elif y.size(0) > target_rows:
        y = y[:target_rows]
    return y


# --- Negative transformation functions (choose/combine via method string) ---

def generate_negatives_cutpaste(X, aug, device):
    """Negatives from random augmentation (cut, rot, blur, crop, etc.)."""
    return _augment_batch(X, aug, device)


def generate_negatives_fgsm(X, model, device, epsilon=0.5, alpha=0.002, max_iters=20):
    """Negatives from FGSM adversarial perturbation (label 0 = unknown)."""
    attack = FastGradientSignUntargeted(
        model, epsilon=epsilon, alpha=alpha, min_val=0, max_val=1,
        max_iters=max_iters, device=device,
    )
    y_fake = torch.zeros(X.size(0), dtype=torch.long, device=device)
    return attack.perturb(X, y_fake).detach()


def generate_negatives_fgsm_until_positive(X, y_source, model, device, epsilon=0.5, alpha=0.002, max_iters=100):
    """
    Negatives from targeted FGSM: perturb each negative sample until the model
    classifies it as the positive (source) class it was made from; then stop.
    Labels remain negative so the model learns these adversarial examples are still unknown.
    y_source: [B] known-class labels (already shifted to 1..k when used from training loop).
    """
    attack = FGSMUntilPositive(
        model, epsilon=epsilon, alpha=alpha, min_val=0, max_val=1,
        max_iters=max_iters, device=device,
    )
    return attack.perturb(X, y_source).detach()


def generate_negatives_shuffle(X, device, grid_size, permutation_path):
    """Negatives from shuffled patch grid (no edge smoothing)."""
    shuffled, _ = generate_shuffled_tensors(X, grid_size=grid_size, path=permutation_path)
    return shuffled.to(device)


def generate_negatives_smoothshuffle(X, device, grid_size, permutation_path):
    """Negatives from shuffled patch grid with smoothed patch edges (Gaussian blur)."""
    shuffled, _ = generate_shuffled_tensors(X, grid_size=grid_size, path=permutation_path)
    shuffled = smooth_patch_edges(shuffled, grid_size=grid_size, blur_kernel_size=5)
    return shuffled.to(device)


# Short (n_/negative_) and long tokens -> internal name (for parse_negative_method)
_NEG_TOKEN_TO_INTERNAL = {
    "cp": "cutpaste", "f": "fgsm", "fup": "fgsm_until_positive", "sh": "shuffle", "ssh": "smoothshuffle", "ra": "randaug_neg",
    "cutpaste": "cutpaste", "fgsm": "fgsm", "fgsm_until_positive": "fgsm_until_positive",
    "shuffle": "shuffle", "smoothshuffle": "smoothshuffle", "randaug_neg": "randaug_neg",
    # New negative-ablation vocabulary.
    "co": "cutout", "cutout": "cutout",
    "cm": "cutmix", "cutmix": "cutmix",
    "mu": "mixup", "mixup": "mixup",
    "mo": "mixup",
}
_VALID_NEG_INTERNAL = frozenset(_NEG_TOKEN_TO_INTERNAL.values())
_POOL4_BASE_TYPES = ("cutout", "cutmix", "mixup", "shuffle")


def parse_negative_method(method):
    """
    Parse method string into list of negative (unknown) augmentation types (internal names).
    Prefix: n_, negative_, or negatives_. Tokens: short (cp, f, fup, sh, ssh) or long (cutpaste, fgsm, ...).
    - 'none' -> None
    - 'n_cp_f' or 'negative_cutpaste_fgsm' -> ['cutpaste', 'fgsm']
    - 'n_cp_fup' -> ['cutpaste', 'fgsm_until_positive']
    - 'n_ra' -> ['randaug_neg'], 'n_ra_f' -> ['randaug_neg', 'fgsm']
    """
    if method == "none":
        return None
    if method in ("openmix", "openmix_og", "openmix_bank", "openmix_bank_ra"):
        return None
    if isinstance(method, str):
        s = method.strip().lower()
        # n_pool4_co_cm_mu_sh: explicit pool subset (co=cutout, cm=cutmix, mu/mo=mixup, sh=shuffle).
        if s.startswith("n_pool4_"):
            tail = s[len("n_pool4_") :]
            parts = [p for p in tail.split("_") if p]
            abbr_to_type = {"co": "cutout", "cm": "cutmix", "mu": "mixup", "mo": "mixup", "sh": "shuffle"}
            resolved = [abbr_to_type.get(p) for p in parts]
            # Accept 2..4 unique subset members; order in method name controls concat order.
            if (
                2 <= len(parts) <= 4
                and all(r is not None for r in resolved)
                and len(set(resolved)) == len(parts)
                and set(resolved).issubset(set(_POOL4_BASE_TYPES))
            ):
                return resolved
        # n_pool4_p01..n_pool4_p24: deterministic permutation over cutout/cutmix/mixup/shuffle.
        if s.startswith("n_pool4_p") and len(s) == len("n_pool4_p00"):
            try:
                idx = int(s[-2:])
            except ValueError:
                idx = -1
            if 1 <= idx <= 24:
                perms = list(itertools.permutations(_POOL4_BASE_TYPES))
                return list(perms[idx - 1])
    prefix = None
    if method.startswith("n_"):
        prefix = "n_"
    elif method.startswith("negative_"):
        prefix = "negative_"
    elif method.startswith("negatives_"):
        prefix = "negatives_"
    if prefix is None:
        return None
    rest = method.replace(prefix, "", 1)
    # Merge "fgsm_until_positive" from consecutive tokens (long form)
    parts = rest.split("_")
    merged = []
    i = 0
    while i < len(parts):
        if i + 2 < len(parts) and parts[i] == "fgsm" and parts[i + 1] == "until" and parts[i + 2] == "positive":
            merged.append("fgsm_until_positive")
            i += 3
        else:
            merged.append(parts[i])
            i += 1
    out = []
    for p in merged:
        internal = _NEG_TOKEN_TO_INTERNAL.get(p)
        if internal is not None:
            out.append(internal)
    return out if out else None


def build_negative_generator(method, model, device, args):
    """
    Build a callable(X, y=None) -> tensor of negative samples (or None if no negatives / method is 'none').
    Used only for n_* / b_* MLS methods — not for openmix (on-the-fly) or openmix_bank (disk bank).
    y is required when using fgsm_until_positive (shifted known labels 1..k).

    - FGSM alone: negatives = FGSM(X).
    - FGSM until positive: perturb until classified as source class; requires y.
    - Cutpaste and/or Shuffle: each produces one batch of negs from X.
    - n_ra (randaug_neg): per-sample random choice (binary mask) between shuffle and cutpaste; n_ra_f adds FGSM on top.
    - FGSM add-on: apply to base outputs. negative_cutpaste_fgsm_until_positive -> FGSMUntilPositive(cutpaste(X)).
    """
    neg_types = parse_negative_method(method)
    if neg_types is None:
        return None

    aug = _build_augmentations(model.size)
    grid_size = getattr(args, "grid_size", 2)
    permutation_path = getattr(args, "permutation_path", "permutations.pt")
    fgsm_kw = dict(
        epsilon=getattr(args, "neg_epsilon", 0.5),
        alpha=getattr(args, "neg_alpha", 0.002),
        max_iters=getattr(args, "neg_iters", 20),
    )
    fgsm_until_positive_kw = dict(
        epsilon=getattr(args, "neg_epsilon", 0.5),
        alpha=getattr(args, "neg_alpha", 0.002),
        max_iters=getattr(args, "neg_iters_until_positive", 100),
    )
    has_fgsm = "fgsm" in neg_types
    has_fgsm_until_positive = "fgsm_until_positive" in neg_types
    base_types = [t for t in ("cutpaste", "shuffle", "smoothshuffle", "randaug_neg", "cutout", "cutmix", "mixup") if t in neg_types]

    needs_openmix_family = any(t in base_types for t in ("cutout", "cutmix", "mixup"))

    def _openmix_family_negs(X, y):
        """
        Build cutout/cutmix/mixup negatives from OpenMix components.
        For cutout/cutmix, keep unknown rows only (targets == 0).
        """
        try:
            from Baselines.openmix_train import compute_openmix_components
        except ImportError:
            from openmix_train import compute_openmix_components

        if y is None:
            y_zero_based = torch.zeros(X.size(0), dtype=torch.long, device=X.device)
        else:
            # In MLS branch y is shifted to 1..k; OpenMix expects class ids starting at 0.
            y_zero_based = torch.clamp(y - 1, min=0)
        dataset_name = str(getattr(args, "dataset", "cifar10"))
        if dataset_name.lower() == "cifar10-100":
            dataset_name = "cifar10"
        max_grabcut = max(int(getattr(args, "openmix_max_grabcut", 32)), int(X.size(0)))
        comp = compute_openmix_components(X, y_zero_based, dataset_name, device, max_grabcut=max_grabcut)
        if comp is None:
            return {"mixup": None, "cutout": None, "cutmix": None}

        def _unknown_only(data_key, target_key):
            data = comp.get(data_key)
            targets = comp.get(target_key)
            if data is None or targets is None:
                return None
            keep = (targets == 0)
            if keep.sum().item() == 0:
                return None
            return data[keep]

        return {
            "mixup": comp.get("openmixup"),
            "cutout": _unknown_only("opencutout", "opencutout_t"),
            "cutmix": _unknown_only("opencutmix", "opencutmix_t"),
        }

    def _gen(X, y=None):
        if has_fgsm_until_positive and y is None:
            raise ValueError("negative method uses fgsm_until_positive; pass labels y to the generator (e.g. neg_gen(X, y)).")
        parts = []
        openmix_family = _openmix_family_negs(X, y) if needs_openmix_family else {}
        if not base_types:
            if has_fgsm:
                parts.append(generate_negatives_fgsm(X, model, device, **fgsm_kw))
            elif has_fgsm_until_positive and y is not None:
                parts.append(generate_negatives_fgsm_until_positive(X, y, model, device, **fgsm_until_positive_kw))
        else:
            # n_ra / n_ra_f: per-sample random choice (binary mask) between shuffle and cutpaste; then optional FGSM on top
            if "randaug_neg" in base_types:
                x_cp = generate_negatives_cutpaste(X, aug, device)
                x_sh = generate_negatives_shuffle(X, device, grid_size, permutation_path)
                B = X.size(0)
                mask = torch.randint(0, 2, (B,), device=X.device, dtype=torch.bool)
                base_negs = torch.where(mask.view(B, 1, 1, 1), x_cp, x_sh)
                if has_fgsm:
                    base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                elif has_fgsm_until_positive and y is not None:
                    base_negs = generate_negatives_fgsm_until_positive(base_negs, y, model, device, **fgsm_until_positive_kw)
                parts.append(base_negs)
            if "cutpaste" in base_types:
                base_negs = generate_negatives_cutpaste(X, aug, device)
                if has_fgsm:
                    base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                elif has_fgsm_until_positive and y is not None:
                    base_negs = generate_negatives_fgsm_until_positive(base_negs, y, model, device, **fgsm_until_positive_kw)
                parts.append(base_negs)
            if "shuffle" in base_types:
                base_negs = generate_negatives_shuffle(X, device, grid_size, permutation_path)
                if has_fgsm:
                    base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                elif has_fgsm_until_positive and y is not None:
                    base_negs = generate_negatives_fgsm_until_positive(base_negs, y, model, device, **fgsm_until_positive_kw)
                parts.append(base_negs)
            if "smoothshuffle" in base_types:
                base_negs = generate_negatives_smoothshuffle(X, device, grid_size, permutation_path)
                if has_fgsm:
                    base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                elif has_fgsm_until_positive and y is not None:
                    base_negs = generate_negatives_fgsm_until_positive(base_negs, y, model, device, **fgsm_until_positive_kw)
                parts.append(base_negs)
            if "mixup" in base_types:
                base_negs = openmix_family.get("mixup")
                if base_negs is not None:
                    if has_fgsm:
                        base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                    elif has_fgsm_until_positive and y is not None:
                        y_mix = _repeat_to_match_rows(y, base_negs.size(0))
                        base_negs = generate_negatives_fgsm_until_positive(base_negs, y_mix, model, device, **fgsm_until_positive_kw)
                    parts.append(base_negs)
            if "cutout" in base_types:
                base_negs = openmix_family.get("cutout")
                if base_negs is not None:
                    if has_fgsm:
                        base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                    elif has_fgsm_until_positive and y is not None:
                        y_cutout = _repeat_to_match_rows(y, base_negs.size(0))
                        base_negs = generate_negatives_fgsm_until_positive(base_negs, y_cutout, model, device, **fgsm_until_positive_kw)
                    parts.append(base_negs)
            if "cutmix" in base_types:
                base_negs = openmix_family.get("cutmix")
                if base_negs is not None:
                    if has_fgsm:
                        base_negs = generate_negatives_fgsm(base_negs, model, device, **fgsm_kw)
                    elif has_fgsm_until_positive and y is not None:
                        y_cutmix = _repeat_to_match_rows(y, base_negs.size(0))
                        base_negs = generate_negatives_fgsm_until_positive(base_negs, y_cutmix, model, device, **fgsm_until_positive_kw)
                    parts.append(base_negs)
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    return _gen


def _save_positive_sample_images(X, method_name, save_dir_base="Baselines/sample_images", dataset_name=None):
    """
    Save one PNG per positive sample (no negatives): a single image per file.
    X: [B, C, H, W] on any device.
    dataset_name: if set, saves under sample_images/<method_name>/<dataset_name>/ to differentiate datasets.
    """
    out_dir = Path(save_dir_base) / "sample_images" / method_name
    if dataset_name:
        out_dir = out_dir / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    n = X.size(0)
    for i in range(n):
        img = X[i : i + 1].detach().cpu()
        path = out_dir / f"sample_{i}.png"
        save_image(img, path, normalize=True, padding=2)
    return out_dir


def _save_sample_image_pairs(X, x_neg, method_name, save_dir_base="Baselines/sample_images", dataset_name=None, subdir=None):
    """
    Save one PNG per (positive, negative) pair: image side-by-side (positive | negative).
    X, x_neg: [B, C, H, W] on any device. Uses first min(B, x_neg.size(0)) pairs.
    dataset_name: if set, saves under sample_images/<method_name>/<dataset_name>/ to differentiate datasets.
    subdir: optional subfolder (e.g. 'epoch_5') for saving per-epoch samples (e.g. FGSM until positive).
    """
    out_dir = Path(save_dir_base) / "sample_images" / method_name
    if dataset_name:
        out_dir = out_dir / dataset_name
    if subdir:
        out_dir = out_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(X.size(0), x_neg.size(0))
    for i in range(n):
        pos = X[i : i + 1].detach().cpu()
        neg = x_neg[i : i + 1].detach().cpu()
        pair = torch.cat([pos, neg], dim=3)
        path = out_dir / f"sample_{i}.png"
        save_image(pair, path, normalize=True, padding=2)
    return out_dir


def _normalize_neg_integration(mode):
    """k, kplus1, or kk (MLS / openmix_bank). contrastive is removed."""
    m = (mode or "kplus1").strip().lower()
    if m == "contrastive":
        raise ValueError(
            "neg_integration=contrastive is no longer supported; use k, kplus1, or kk."
        )
    if m not in ("k", "kplus1", "kk"):
        raise ValueError(f"neg_integration must be k, kplus1, or kk; got {mode!r}")
    return m


def _pairwise_negative_loss(
    out_pos,
    out_neg,
    y,
    integration_mode,
    k_classes,
    criterion,
    neg_lambda,
    device,
):
    """Paired positive / negative batch (MLS negatives or split openmix_bank). integration_mode: k | kplus1 | kk."""
    n_neg = int(out_neg.size(0))
    y_rep = _repeat_to_match_rows(y, n_neg)
    if integration_mode == "kplus1":
        y_pos = y + 1
        y_neg = torch.zeros(n_neg, dtype=torch.long, device=device)
        loss_pos = criterion(out_pos, y_pos)
        loss_neg = criterion(out_neg, y_neg)
        return loss_pos + loss_neg, loss_neg.item()
    if integration_mode == "kk":
        if 2 * k_classes != out_pos.size(1):
            raise ValueError(
                f"kk integration expects out_dim=2k ({2 * k_classes}), got {out_pos.size(1)}"
            )
        y_neg = y_rep + k_classes
        loss_pos = criterion(out_pos, y)
        loss_neg = criterion(out_neg, y_neg)
        return loss_pos + loss_neg, loss_neg.item()
    # k (energy on negatives)
    loss_pos = criterion(out_pos, y)
    k_h = out_neg.size(1)
    log_z = torch.logsumexp(out_neg, dim=1)
    loss_neg = (log_z - math.log(k_h)).abs().mean()
    loss = loss_pos + neg_lambda * loss_neg
    return loss, loss_neg.item()


def _append_osr_validation(
    model,
    device,
    epoch,
    args,
    test_loader,
    known_classes,
    method,
    num_total_classes,
    eval_every,
    effective_eval_neg,
    integration_mode,
    train_loader,
    val_history,
):
    do_validation = test_loader is not None and known_classes is not None and method is not None
    if not do_validation:
        return
    ep = epoch + 1
    if ep % eval_every != 0 and ep != args.epochs_classifier:
        return
    res = evaluate_centralized_osr(
        model,
        test_loader,
        known_classes,
        effective_eval_neg,
        device,
        num_total_classes=num_total_classes,
        use_kplus1=(integration_mode == "kplus1"),
        integration_mode=integration_mode,
        train_loader=train_loader,
        kplus1_auroc_eval=getattr(args, "kplus1_auroc_eval", "mls"),
        compute_mds=False,
    )
    entry = {
        "epoch": ep,
        "cs_accuracy": res["cs_accuracy"],
        "os_accuracy": res["os_accuracy"],
        "unknown_accuracy": res["unknown_accuracy"],
        "auroc": res["auroc"],
        "aupr_in": res["aupr_in"],
        "aupr_out": res["aupr_out"],
        "oscr": res["oscr"],
        "score_type": res["score_type"],
    }
    if "posthoc_metrics" in res:
        entry["posthoc_metrics"] = res["posthoc_metrics"]
    if "os_accuracy_bls" in res:
        entry["os_accuracy_bls"] = res["os_accuracy_bls"]
    if "os_accuracy_evt" in res:
        entry["os_accuracy_evt"] = res["os_accuracy_evt"]
    if "unknown_accuracy_bls" in res:
        entry["unknown_accuracy_bls"] = res["unknown_accuracy_bls"]
    if "unknown_accuracy_evt" in res:
        entry["unknown_accuracy_evt"] = res["unknown_accuracy_evt"]
    if "os_accuracy_kplus1_head" in res:
        entry["os_accuracy_kplus1_head"] = res["os_accuracy_kplus1_head"]
    if "unknown_accuracy_kplus1_head" in res:
        entry["unknown_accuracy_kplus1_head"] = res["unknown_accuracy_kplus1_head"]
    val_history.append(entry)
    msg = (
        f"  Val @ {ep}: CS={res['cs_accuracy']:.2f}% OS={res['os_accuracy']:.2f}% unk_samp={res['unknown_accuracy']:.2f}% "
        f"| {res['score_type']}: auroc={res['auroc']:.4f} oscr={res['oscr']:.4f}"
    )
    if "os_accuracy_bls" in res and "os_accuracy_evt" in res:
        msg += f" | OS BLS={res['os_accuracy_bls']:.2f}% EVT={res['os_accuracy_evt']:.2f}%"
    print(msg)


def _epoch_progress_footer(epoch, epoch_losses, epoch_neg_losses, loss_history, loss_neg_history, args):
    avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
    loss_history.append(avg_loss)
    if epoch_neg_losses:
        loss_neg_history.append(sum(epoch_neg_losses) / len(epoch_neg_losses))
    if epoch_losses:
        print(f"Epoch [{epoch + 1}/{args.epochs_classifier}] Loss: {avg_loss:.4f}")
    progress_file = getattr(args, "progress_file", None)
    if progress_file:
        try:
            import json

            with open(progress_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "epoch": epoch + 1,
                        "total_epochs": args.epochs_classifier,
                        "loss": avg_loss,
                    },
                    f,
                )
        except Exception:
            pass


def train_osr_centralized_basic(
    model,
    train_loader,
    args,
    device,
    test_loader=None,
    known_classes=None,
    method=None,
    num_total_classes=None,
    eval_every=5,
):
    """
    Closed-set / basic OSR: none, positive_aug via dataloader only. No MLS negatives, no OpenMix.
    Targets: k classes 0..k-1 (args.neg_integration is typically 'none' from main).
    """
    model.to(device)
    model.train()
    optimizer = build_optimizer(model, args)
    criterion = _build_ce_criterion(args, device)
    integration_mode = getattr(args, "neg_integration", "none")
    use_kplus1_labels = integration_mode == "kplus1"
    loss_history = []
    loss_neg_history = []
    val_history = []
    sample_images_saved = False
    save_sample_images = getattr(args, "save_sample_images", False)
    save_dir_base = getattr(args, "sample_images_base", "Baselines/sample_images")
    dataset_name = getattr(args, "dataset", None)
    method_name_for_samples = getattr(args, "method_display", args.method)

    for epoch in range(args.epochs_classifier):
        epoch_losses = []
        epoch_neg_losses = []
        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs_classifier}",
            file=_tqdm_file_for_training(),
        ):
            if (
                len(batch) >= 3
                and torch.is_tensor(batch[0])
                and torch.is_tensor(batch[1])
                and batch[0].dim() == batch[1].dim()
                and batch[0].dim() >= 3
            ):
                X_orig, X_aug, y = batch[0], batch[1], batch[2]
                X = torch.cat([X_orig, X_aug], dim=0)
                y = torch.cat([y, y], dim=0)
            else:
                X, y = batch[0], batch[1]
            X, y = X.to(device), y.to(device)
            if X.size(0) < 2:
                continue
            if (
                not sample_images_saved
                and epoch == 0
                and save_sample_images
            ):
                out_dir = _save_positive_sample_images(
                    X,
                    method_name_for_samples,
                    save_dir_base=save_dir_base,
                    dataset_name=dataset_name,
                )
                print(f"  Saved positive sample images to {out_dir}")
                sample_images_saved = True

            optimizer.zero_grad()
            out_pos = _unwrap_output(model(X))
            y_pos = y + 1 if use_kplus1_labels else y
            loss = criterion(out_pos, y_pos)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        _epoch_progress_footer(epoch, epoch_losses, epoch_neg_losses, loss_history, loss_neg_history, args)
        _append_osr_validation(
            model,
            device,
            epoch,
            args,
            test_loader,
            known_classes,
            method,
            num_total_classes,
            eval_every,
            False,
            integration_mode,
            train_loader,
            val_history,
        )

    return loss_history, loss_neg_history, val_history


def train_osr_centralized_negative_ablation(
    model,
    train_loader,
    args,
    device,
    neg_gen,
    test_loader=None,
    known_classes=None,
    method=None,
    num_total_classes=None,
    eval_every=5,
):
    """
    MLS-style negatives (n_* / b_*): on-the-fly neg_gen(X,y). Integration: k, kplus1, or kk via args.neg_integration.
    """
    model.to(device)
    model.train()
    optimizer = build_optimizer(model, args)
    criterion = _build_ce_criterion(args, device)
    integration_mode = _normalize_neg_integration(getattr(args, "neg_integration", "kplus1"))
    use_kplus1 = integration_mode == "kplus1"
    k_classes = int(getattr(args, "num_known_classes", 0))
    neg_lambda = float(getattr(args, "neg_loss_lambda", 1.0))
    loss_history = []
    loss_neg_history = []
    val_history = []
    sample_images_saved = False
    last_epoch_sample_saved = -1
    neg_types = parse_negative_method(args.method) or []
    has_fgsm_until_positive = "fgsm_until_positive" in neg_types
    save_sample_images = getattr(args, "save_sample_images", False)
    save_dir_base = getattr(args, "sample_images_base", "Baselines/sample_images")
    dataset_name = getattr(args, "dataset", None)
    method_name_for_samples = getattr(args, "method_display", args.method)

    for epoch in range(args.epochs_classifier):
        epoch_losses = []
        epoch_neg_losses = []
        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs_classifier}",
            file=_tqdm_file_for_training(),
        ):
            X, y = batch[0], batch[1]
            X, y = X.to(device), y.to(device)
            if X.size(0) < 2:
                continue

            y_for_neg_gen = (y + 1) if use_kplus1 else y
            was_training = model.training
            model.eval()
            try:
                x_neg = neg_gen(X, y_for_neg_gen)
            finally:
                if was_training:
                    model.train()
            if x_neg is not None and x_neg.size(0) > 0 and save_sample_images:
                if has_fgsm_until_positive and (epoch % 5 == 0) and (last_epoch_sample_saved != epoch):
                    out_dir = _save_sample_image_pairs(
                        X,
                        x_neg,
                        method_name_for_samples,
                        save_dir_base=save_dir_base,
                        dataset_name=dataset_name,
                        subdir=f"epoch_{epoch}",
                    )
                    print(f"  Saved FGSM-until-positive sample pairs (epoch {epoch + 1}) to {out_dir}")
                    last_epoch_sample_saved = epoch
                elif not has_fgsm_until_positive and epoch == 0 and not sample_images_saved:
                    out_dir = _save_sample_image_pairs(
                        X, x_neg, method_name_for_samples, save_dir_base=save_dir_base, dataset_name=dataset_name
                    )
                    print(f"  Saved positive+negative sample pairs to {out_dir}")
                    sample_images_saved = True

            optimizer.zero_grad()
            out_pos = _unwrap_output(model(X))
            if x_neg is None or x_neg.size(0) == 0:
                y_pos = y + 1 if use_kplus1 else y
                loss = criterion(out_pos, y_pos)
            else:
                out_neg = _unwrap_output(model(x_neg))
                loss, ln = _pairwise_negative_loss(
                    out_pos,
                    out_neg,
                    y,
                    integration_mode,
                    k_classes,
                    criterion,
                    neg_lambda,
                    device,
                )
                epoch_neg_losses.append(ln)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        _epoch_progress_footer(epoch, epoch_losses, epoch_neg_losses, loss_history, loss_neg_history, args)
        _append_osr_validation(
            model,
            device,
            epoch,
            args,
            test_loader,
            known_classes,
            method,
            num_total_classes,
            eval_every,
            True,
            integration_mode,
            train_loader,
            val_history,
        )

    return loss_history, loss_neg_history, val_history


def train_osr_centralized_openmix_bank(
    model,
    train_loader,
    args,
    device,
    test_loader=None,
    known_classes=None,
    method=None,
    num_total_classes=None,
    eval_every=5,
):
    """
    Precomputed OpenMix negative bank: batch (x, y, idx). Integration k, kplus1, or kk via args.neg_integration.
    kplus1: one forward on concatenated [X | negs]. k / kk: same paired loss as MLS ablation.
    """
    try:
        from Baselines.openmix_train import build_custom_openmix_batch_from_bank
    except ImportError:
        from openmix_train import build_custom_openmix_batch_from_bank

    model.to(device)
    model.train()
    optimizer = build_optimizer(model, args)
    criterion = _build_ce_criterion(args, device)
    integration_mode = _normalize_neg_integration(getattr(args, "neg_integration", "kplus1"))
    k_classes = int(getattr(args, "num_known_classes", 0))
    neg_lambda = float(getattr(args, "neg_loss_lambda", 1.0))
    loss_history = []
    loss_neg_history = []
    val_history = []

    for epoch in range(args.epochs_classifier):
        epoch_losses = []
        epoch_neg_losses = []
        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs_classifier}",
            file=_tqdm_file_for_training(),
        ):
            if len(batch) == 4:
                X_orig, X_aug, y, sample_idx = batch
                X_for_bank = X_orig
                X_pos_extra = X_aug
            else:
                X_for_bank, y, sample_idx = batch
                X_pos_extra = None
            X = X_for_bank
            X, y = X.to(device), y.to(device)
            # sample_idx + bank row lookup stay on CPU; only gathered negatives are copied to CUDA.
            if X.size(0) < 1:
                continue
            bank = getattr(args, "_openmix_negative_bank_tensor", None)
            if bank is None:
                raise RuntimeError("openmix_bank: missing precomputed bank (args._openmix_negative_bank_tensor)")
            active = getattr(args, "_openmix_bank_active_indices", None)
            valid_mask = getattr(args, "_openmix_negative_bank_valid_mask", None)
            X_cat, y_cat = build_custom_openmix_batch_from_bank(
                X, y, sample_idx, bank, active_aug_indices=active, valid_mask=valid_mask
            )
            if X_cat.size(0) == 0 or y_cat.size(0) == 0:
                continue
            if X_pos_extra is not None and integration_mode == "kplus1":
                X_pos_extra = X_pos_extra.to(device)
                y_extra = y + 1
                b = X_cat.size(0) // 2
                X_cat = torch.cat([X_cat[:b], X_pos_extra, X_cat[b:]], dim=0)
                y_cat = torch.cat([y_cat[:b], y_extra, y_cat[b:]], dim=0)

            optimizer.zero_grad()
            if integration_mode == "kplus1":
                out = _unwrap_output(model(X_cat))
                loss = criterion(out, y_cat)
            else:
                b = X_cat.size(0) // 2
                out_pos = _unwrap_output(model(X_cat[:b]))
                out_neg = _unwrap_output(model(X_cat[b:]))
                loss, ln = _pairwise_negative_loss(
                    out_pos,
                    out_neg,
                    y,
                    integration_mode,
                    k_classes,
                    criterion,
                    neg_lambda,
                    device,
                )
                if X_pos_extra is not None:
                    out_extra = _unwrap_output(model(X_pos_extra.to(device)))
                    loss = loss + criterion(out_extra, y)
                epoch_neg_losses.append(ln)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        _epoch_progress_footer(epoch, epoch_losses, epoch_neg_losses, loss_history, loss_neg_history, args)
        _append_osr_validation(
            model,
            device,
            epoch,
            args,
            test_loader,
            known_classes,
            method,
            num_total_classes,
            eval_every,
            True,
            integration_mode,
            train_loader,
            val_history,
        )

    return loss_history, loss_neg_history, val_history


def train_osr_centralized_openmix(
    model,
    train_loader,
    args,
    device,
    test_loader=None,
    known_classes=None,
    method=None,
    num_total_classes=None,
    eval_every=5,
):
    """
    Legacy reference path: on-the-fly OpenMix (GrabCut + mix/cut), always k+1 head training.

    Caveat:
    This reproduces the original runtime generation behavior and is intentionally kept for reference only.
    It is much slower than bank-backed training and is not used in the main experiments.
    """
    try:
        from Baselines.openmix_train import (
            compute_openmix_components,
            build_openmix_batch_from_comp,
            save_openmix_sample_images_from_comp,
        )
    except ImportError:
        from openmix_train import (
            compute_openmix_components,
            build_openmix_batch_from_comp,
            save_openmix_sample_images_from_comp,
        )

    model.to(device)
    model.train()
    optimizer = build_optimizer(model, args)
    criterion = _build_ce_criterion(args, device)
    integration_mode = "kplus1"
    loss_history = []
    loss_neg_history = []
    val_history = []
    sample_images_saved = False
    save_sample_images = getattr(args, "save_sample_images", False)
    save_dir_base = getattr(args, "sample_images_base", "Baselines/sample_images")
    dataset_name = getattr(args, "dataset", None)
    method_name_for_samples = getattr(args, "method_display", args.method)

    for epoch in range(args.epochs_classifier):
        epoch_losses = []
        epoch_neg_losses = []
        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs_classifier}",
            file=_tqdm_file_for_training(),
        ):
            X, y = batch[0], batch[1]
            X, y = X.to(device), y.to(device)
            if X.size(0) < 2:
                continue

            max_gc = int(getattr(args, "openmix_max_grabcut", 32))
            _om_ds = str(getattr(args, "dataset", "cifar10"))
            if _om_ds.lower() == "cifar10-100":
                _om_ds = "cifar10"
            comp = compute_openmix_components(
                X, y, _om_ds, device, max_grabcut=max_gc
            )
            if comp is None:
                continue
            if save_sample_images and epoch == 0 and not sample_images_saved:
                out_dir = save_openmix_sample_images_from_comp(
                    comp,
                    method_name_for_samples,
                    save_dir_base=save_dir_base,
                    dataset_name_str=dataset_name,
                )
                if out_dir is not None:
                    print(f"  Saved OpenMix sample images to {out_dir}")
                sample_images_saved = True
            X_cat, y_cat = build_openmix_batch_from_comp(X, y, comp)
            if X_cat is None or y_cat is None or X_cat.size(0) < 2:
                continue

            optimizer.zero_grad()
            out = _unwrap_output(model(X_cat))
            loss = criterion(out, y_cat)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        _epoch_progress_footer(epoch, epoch_losses, epoch_neg_losses, loss_history, loss_neg_history, args)
        _append_osr_validation(
            model,
            device,
            epoch,
            args,
            test_loader,
            known_classes,
            method,
            num_total_classes,
            eval_every,
            True,
            integration_mode,
            train_loader,
            val_history,
        )

    return loss_history, loss_neg_history, val_history


def train_osr_centralized(
    model,
    train_loader,
    args,
    device,
    test_loader=None,
    known_classes=None,
    method=None,
    num_total_classes=None,
    eval_every=5,
):
    """
    Dispatcher: basic (none/pos), MLS negative ablation (n_* / b_*), openmix_bank, or openmix on-the-fly.
    """
    m = str(method if method is not None else getattr(args, "method", "") or "").strip()
    neg_gen = build_negative_generator(m, model, device, args)
    if m in ("openmix_bank", "negative", "openmix_bank_ra"):
        return train_osr_centralized_openmix_bank(
            model,
            train_loader,
            args,
            device,
            test_loader=test_loader,
            known_classes=known_classes,
            method=method,
            num_total_classes=num_total_classes,
            eval_every=eval_every,
        )
    if m in ("openmix", "openmix_og"):
        return train_osr_centralized_openmix(
            model,
            train_loader,
            args,
            device,
            test_loader=test_loader,
            known_classes=known_classes,
            method=method,
            num_total_classes=num_total_classes,
            eval_every=eval_every,
        )
    if neg_gen is not None:
        raise RuntimeError(
            "On-the-fly MLS negative generation is disabled. "
            "Use bank-backed methods (openmix_bank/openmix_bank_ra or supported n_* bank-mapped methods)."
        )
    return train_osr_centralized_basic(
        model,
        train_loader,
        args,
        device,
        test_loader=test_loader,
        known_classes=known_classes,
        method=method,
        num_total_classes=num_total_classes,
        eval_every=eval_every,
    )
