import math
import itertools
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
from torchvision import transforms
from torchvision.transforms import GaussianBlur
from torchvision.utils import save_image

from models import SimpleCNN, SimpleCNN2, SimpleCNN3, SimpleCNN4, SimpleCNN5, AlexNetStyleCNN, LeNet5, LargeCNN, VGG16BN, ResNet18Custom
from evaluation import evaluate_centralized_osr
from ssl_algorithms import SSLPretrainConfig, pretrain_ssl
try:
    from augmentations.negative_augmentations import (
        generate_shuffled_tensors,
        smooth_patch_edges,
        cut,
        rot,
        blur,
        FastGradientSignUntargeted,
        FGSMUntilPositive,
    )
except ImportError:
    from negative_augmentations import (
        generate_shuffled_tensors,
        smooth_patch_edges,
        cut,
        rot,
        blur,
        FastGradientSignUntargeted,
        FGSMUntilPositive,
    )


def build_local_model(global_model, model_name, device):
    if model_name == "SimpleCNN":
        model = SimpleCNN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            n_kernels=global_model.n_kernels,
            out_dim=global_model.out_dim,
        )
    elif model_name == "SimpleCNN2":
        model = SimpleCNN2(
            in_channels=global_model.channels,
            input_size=global_model.size,
            n_kernels=global_model.n_kernels,
            out_dim=global_model.out_dim,
        )
    elif model_name in ("SimpleCNN3", "SimpleCNN4", "SimpleCNN5"):
        cls = {"SimpleCNN3": SimpleCNN3, "SimpleCNN4": SimpleCNN4, "SimpleCNN5": SimpleCNN5}[model_name]
        model = cls(
            in_channels=global_model.channels,
            input_size=global_model.size,
            n_kernels=global_model.n_kernels,
            out_dim=global_model.out_dim,
        )
    elif model_name == "alex":
        model = AlexNetStyleCNN(
            num_classes=global_model.out_dim,
            in_channels=global_model.channels,
            input_size=global_model.size,
        )
    elif model_name == "lenet":
        model = LeNet5(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
        )
    elif model_name in ("largecnn", "LargeCNN"):
        model = LargeCNN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
        )
    elif model_name == "vgg16":
        model = VGG16BN(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
        )
    elif model_name == "resnet18":
        model = ResNet18Custom(
            in_channels=global_model.channels,
            input_size=global_model.size,
            out_dim=global_model.out_dim,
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


def generate_negatives_fgsm(X, model, device, epsilon=0.5, alpha=0.002, max_iters=5):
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
}
_VALID_NEG_INTERNAL = frozenset(_NEG_TOKEN_TO_INTERNAL.values())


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
    grid_size = getattr(args, "grid_size", 4)
    permutation_path = getattr(args, "permutation_path", "permutations.pt")
    fgsm_kw = dict(
        epsilon=getattr(args, "neg_epsilon", 0.5),
        alpha=getattr(args, "neg_alpha", 0.002),
        max_iters=getattr(args, "neg_iters", 5),
    )
    fgsm_until_positive_kw = dict(
        epsilon=getattr(args, "neg_epsilon", 0.5),
        alpha=getattr(args, "neg_alpha", 0.002),
        max_iters=getattr(args, "neg_iters_until_positive", 100),
    )
    has_fgsm = "fgsm" in neg_types
    has_fgsm_until_positive = "fgsm_until_positive" in neg_types
    base_types = [t for t in ("cutpaste", "shuffle", "smoothshuffle", "randaug_neg") if t in neg_types]

    def _gen(X, y=None):
        if has_fgsm_until_positive and y is None:
            raise ValueError("negative method uses fgsm_until_positive; pass labels y to the generator (e.g. neg_gen(X, y)).")
        parts = []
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
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    return _gen


def _save_positive_sample_images(X, method_name, save_dir_base="augmentations", dataset_name=None):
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


def _save_sample_image_pairs(X, x_neg, method_name, save_dir_base="augmentations", dataset_name=None, subdir=None):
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


def train_osr_centralized(model, train_loader, args, device, test_loader=None, known_classes=None,
                          method=None, num_total_classes=None, eval_every=5):
    """
    Single training function.
    - With negatives/both: integration mode is controlled by args.neg_integration:
      - kplus1: class 0 = unknown, 1..k = known.
      - k: k heads with energy-style negative loss.
      - kk: 2k heads (k positive + k negative, one negative head per class).
      - contrastive: k heads + contrastive repulsion between each sample and its generated negatives.
    - With none/positive_*: k classes (0..k-1 = known only); no negatives are added.
    If test_loader and known_classes are provided, runs validation every eval_every epochs and
    returns (loss_history, val_history) for plotting. Otherwise returns (loss_history, []).
    loss_history: list of mean loss per epoch (length = args.epochs_classifier).
    val_history: list of dicts with epoch, known_accuracy, unknown_accuracy, auroc, oscr, score_type.
    """
    model.to(device)
    model.train()
    optimizer = build_optimizer(model, args)
    criterion = nn.CrossEntropyLoss().to(device)
    neg_gen = build_negative_generator(args.method, model, device, args)
    has_negatives = neg_gen is not None
    integration_mode = getattr(args, "neg_integration", "kplus1" if getattr(args, "kplus1", True) else "k")
    use_kplus1 = integration_mode == "kplus1"
    use_kk = integration_mode == "kk"
    use_contrastive = integration_mode == "contrastive"
    k_classes = int(getattr(args, "num_known_classes", 0))

    loss_history = []
    loss_neg_history = []  # negative-only loss per epoch when has_negatives (for plotting)
    val_history = []
    do_validation = test_loader is not None and known_classes is not None and method is not None
    sample_images_saved = False
    last_epoch_sample_saved = -1  # for FGSM-until-positive: save only first batch of each epoch when epoch % 5 == 0
    neg_types = parse_negative_method(args.method) or []
    has_fgsm_until_positive = "fgsm_until_positive" in neg_types
    save_sample_images = getattr(args, "save_sample_images", False)
    save_dir_base = getattr(args, "sample_images_base", "augmentations")
    dataset_name = getattr(args, "dataset", None)
    # Use method_display (e.g. b_sh_fup) so b_* and n_* save to different folders; fallback to args.method (n_*).
    method_name_for_samples = getattr(args, "method_display", args.method)

    for epoch in range(args.epochs_classifier):
        epoch_losses = []
        epoch_neg_losses = []
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs_classifier}"):
            X, y = X.to(device), y.to(device)
            if X.size(0) < 2:
                continue
            x_neg = None
            # Optionally save only positive samples (none/positive_* methods) from first epoch, first batch.
            if (not has_negatives
                and not sample_images_saved
                and epoch == 0
                and save_sample_images):
                out_dir = _save_positive_sample_images(X, method_name_for_samples, save_dir_base=save_dir_base, dataset_name=dataset_name)
                print(f"  Saved positive sample images to {out_dir}")
                sample_images_saved = True

            if has_negatives:
                y_for_neg_gen = (y + 1) if use_kplus1 else y
                x_neg = neg_gen(X, y_for_neg_gen)
                if x_neg is not None and x_neg.size(0) > 0:
                    if save_sample_images:
                        if has_fgsm_until_positive and (epoch % 5 == 0) and (last_epoch_sample_saved != epoch):
                            out_dir = _save_sample_image_pairs(
                                X, x_neg, method_name_for_samples, save_dir_base=save_dir_base, dataset_name=dataset_name,
                                subdir=f"epoch_{epoch}",
                            )
                            print(f"  Saved FGSM-until-positive sample pairs (epoch {epoch + 1}) to {out_dir}")
                            last_epoch_sample_saved = epoch
                        elif not has_fgsm_until_positive and epoch == 0 and not sample_images_saved:
                            out_dir = _save_sample_image_pairs(X, x_neg, method_name_for_samples, save_dir_base=save_dir_base, dataset_name=dataset_name)
                            print(f"  Saved positive+negative sample pairs to {out_dir}")
                            sample_images_saved = True
            optimizer.zero_grad()
            out_pos = _unwrap_output(model(X))
            if not has_negatives or x_neg is None or x_neg.size(0) == 0:
                y_pos = y + 1 if use_kplus1 else y
                loss = criterion(out_pos, y_pos)
            else:
                out_neg = _unwrap_output(model(x_neg))
                n_neg = x_neg.size(0)
                y_rep = _repeat_to_match_rows(y, n_neg)
                if use_kplus1:
                    y_pos = y + 1
                    y_neg = torch.zeros(n_neg, dtype=torch.long, device=device)
                    loss_pos = criterion(out_pos, y_pos)
                    loss_neg = criterion(out_neg, y_neg)
                    loss = loss_pos + loss_neg
                    epoch_neg_losses.append(loss_neg.item())
                elif use_kk:
                    if 2 * k_classes != out_pos.size(1):
                        raise ValueError(f"kk integration expects out_dim=2k ({2 * k_classes}), got {out_pos.size(1)}")
                    y_neg = y_rep + k_classes
                    loss_pos = criterion(out_pos, y)
                    loss_neg = criterion(out_neg, y_neg)
                    loss = loss_pos + loss_neg
                    epoch_neg_losses.append(loss_neg.item())
                elif use_contrastive:
                    # k-head classification on positives + cosine repulsion from generated negatives.
                    loss_pos = criterion(out_pos, y)
                    pos_rep = F.normalize(_repeat_to_match_rows(out_pos, n_neg), dim=1)
                    neg_rep = F.normalize(out_neg, dim=1)
                    sim = F.cosine_similarity(pos_rep, neg_rep, dim=1)
                    margin = float(getattr(args, "contrastive_margin", 0.0))
                    loss_neg = F.relu(sim - margin).mean()
                    lam = float(getattr(args, "contrastive_lambda", 0.2))
                    loss = loss_pos + lam * loss_neg
                    epoch_neg_losses.append(loss_neg.item())
                else:
                    # k-head energy-style integration (existing behavior).
                    loss_pos = criterion(out_pos, y)
                    k = out_neg.size(1)
                    log_z = torch.logsumexp(out_neg, dim=1)
                    loss_neg = (log_z - math.log(k)).abs().mean()
                    neg_lambda = getattr(args, 'neg_loss_lambda', 1.0)
                    loss = loss_pos + neg_lambda * loss_neg
                    epoch_neg_losses.append(loss_neg.item())
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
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
                    json.dump({
                        "epoch": epoch + 1,
                        "total_epochs": args.epochs_classifier,
                        "loss": avg_loss,
                    }, f)
            except Exception:
                pass

        if do_validation:
            ep = epoch + 1
            if ep % eval_every == 0 or ep == args.epochs_classifier:
                res = evaluate_centralized_osr(
                    model, test_loader, known_classes, has_negatives, device,
                    num_total_classes=num_total_classes,
                    use_kplus1=use_kplus1,
                    integration_mode=integration_mode,
                    train_loader=train_loader,
                )
                entry = {
                    "epoch": ep,
                    "known_accuracy": res["known_accuracy"],
                    "unknown_accuracy": res["unknown_accuracy"],
                    "auroc": res["auroc"],
                    "aupr_in": res["aupr_in"],
                    "aupr_out": res["aupr_out"],
                    "oscr": res["oscr"],
                    "score_type": res["score_type"],
                }
                if "unknown_accuracy_bls" in res:
                    entry["unknown_accuracy_bls"] = res["unknown_accuracy_bls"]
                if "unknown_accuracy_evt" in res:
                    entry["unknown_accuracy_evt"] = res["unknown_accuracy_evt"]
                val_history.append(entry)
                msg = (
                    f"  Val @ {ep}: known={res['known_accuracy']:.2f}% unknown={res['unknown_accuracy']:.2f}% "
                    f"| {res['score_type']}: auroc={res['auroc']:.4f} oscr={res['oscr']:.4f}"
                )
                if "unknown_accuracy_bls" in res and "unknown_accuracy_evt" in res:
                    msg += f" | BLS={res['unknown_accuracy_bls']:.2f}% EVT={res['unknown_accuracy_evt']:.2f}%"
                print(msg)

    return loss_history, loss_neg_history, val_history

