"""
Closed-set class similarity: train (or load checkpoint), centroid cosine similarity
for penultimate features and raw logits, saved as PNG heatmaps and ranking JSON.

Dataset ``cifar10+cifar100``: 110-way training (CIFAR-10 + CIFAR-100 fine labels shifted to 10..109),
then per CIFAR-10 class, rank CIFAR-100 classes by centroid cosine (penultimate, logit, average).
Outputs default to ``similarity_result_cifar10+100/`` when that is the only dataset.

Per seed: penultimate_cosine_similarity.png, logit_cosine_similarity.png, graph.png (train loss + test acc vs epoch)
Aggregate (over seeds): penultimate_aggregate.png, logit_aggregate.png (mean | std subplots),
plus JSON rankings for known-class presets (variant1 easy / variant2 hard).

Tiny cache_meta.json files record hyperparameters for skip/resume (no matrix dumps).
Weights optional via --save_model_weights. --force_train ignores caches.
"""

import argparse
import itertools
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from dataloader import get_osr_centralized_loaders
from main import build_model


SUPPORTED_DATASETS = ("mnist", "fashion-mnist", "cifar10", "cifar10+cifar100")
SUPPORTED_MODELS = (
    "SimpleCNN",
    "SimpleCNN2",
    "SimpleCNN3",
    "SimpleCNN4",
    "SimpleCNN5",
    "vgg11",
    "vgg13",
    "vgg16",
    "resnet18",
    "resnet34",
    "resnet50",
)

SEED_PENULTIMATE_PNG = "penultimate_cosine_similarity.png"
SEED_LOGIT_PNG = "logit_cosine_similarity.png"
AGG_PENULTIMATE_PNG = "penultimate_aggregate.png"
AGG_LOGIT_PNG = "logit_aggregate.png"
CACHE_META = "cache_meta.json"
GRAPH_PNG = "graph.png"
AGG_PENULTIMATE_JSON = "penultimate_aggregate.json"
AGG_LOGIT_JSON = "logit_aggregate.json"
AGG_COMBINED_JSON = "combined_aggregate.json"
AGG_PRESET_JSON = "known_preset_rankings.json"

DEFAULT_RESULT_DIR = "results/class_similarity"
DEFAULT_RESULT_DIR_C10_C100 = "similarity_result_cifar10+100"

# Official CIFAR-10 class order (matches torchvision).
CIFAR10_CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

SEED_CROSS_PNG_PEN = "cross_c10_to_c100_penultimate.png"
SEED_CROSS_PNG_LOG = "cross_c10_to_c100_logit.png"
SEED_CROSS_PNG_AVG = "cross_c10_to_c100_average.png"
SEED_RANK_JSON_PEN = "cifar10_to_cifar100_rankings_penultimate.json"
SEED_RANK_JSON_LOG = "cifar10_to_cifar100_rankings_logit.json"
SEED_RANK_JSON_AVG = "cifar10_to_cifar100_rankings_average.json"
AGG_CROSS_PNG_PEN = "aggregate_cross_c10_to_c100_penultimate.png"
AGG_CROSS_PNG_LOG = "aggregate_cross_c10_to_c100_logit.png"
AGG_CROSS_PNG_AVG = "aggregate_cross_c10_to_c100_average.png"
AGG_RANK_JSON_PEN = "aggregate_cifar10_to_cifar100_rankings_penultimate.json"
AGG_RANK_JSON_LOG = "aggregate_cifar10_to_cifar100_rankings_logit.json"
AGG_RANK_JSON_AVG = "aggregate_cifar10_to_cifar100_rankings_average.json"


def parse_str_list(text):
    return [x.strip() for x in str(text).replace(",", " ").split() if x.strip()]


def dataset_num_classes(dataset):
    if dataset in ("mnist", "fashion-mnist", "cifar10", "svhn"):
        return 10
    if dataset == "cifar100":
        return 100
    if dataset == "cifar10+cifar100":
        return 110
    if dataset == "tiny-imagenet":
        return 200
    raise ValueError(f"Unsupported dataset: {dataset}")


def dataset_shape(dataset):
    if dataset == "mnist":
        return 3, 28
    if dataset == "fashion-mnist":
        return 3, 28
    if dataset in ("cifar10", "cifar10+cifar100"):
        return 3, 32
    raise ValueError(f"Unsupported dataset for similarity study: {dataset}")


def default_epochs(dataset):
    if dataset in ("mnist", "fashion-mnist"):
        return 20
    if dataset in ("cifar10", "cifar10+cifar100"):
        return 100
    return 20


def default_lr(dataset):
    if dataset in ("mnist", "fashion-mnist"):
        return 0.001
    if dataset in ("cifar10", "cifar10+cifar100"):
        return 0.001
    return 0.001


def make_model_args(model_name, optimizer_name, lr, momentum, weight_decay):
    return SimpleNamespace(
        model=model_name,
        optimizer=optimizer_name,
        cd_lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )


def build_optimizer(model, optimizer_name, lr, momentum, weight_decay):
    params = filter(lambda p: p.requires_grad, model.parameters())
    if optimizer_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_train_test_loaders(dataset, datadir, batch_size, eval_batch_size):
    known_classes = list(range(dataset_num_classes(dataset)))
    train_loader, test_loader, _ = get_osr_centralized_loaders(
        dataset=dataset,
        datadir=datadir,
        known_classes=known_classes,
        train_bs=batch_size,
        test_bs=eval_batch_size,
        drop_last=False,
        positive_aug="none",
        args=None,
    )
    return train_loader, test_loader, known_classes


def eval_test_accuracy(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.size(0))
    return float(correct / total) if total else 0.0


def train_closed_set(
    model,
    train_loader,
    test_loader,
    device,
    epochs,
    optimizer_name,
    lr,
    momentum,
    weight_decay,
):
    """Train for `epochs`; after each epoch record mean train loss and test accuracy."""
    model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = build_optimizer(model, optimizer_name, lr, momentum, weight_decay)
    history = []
    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        for x, y in tqdm(train_loader, desc=f"Train {epoch + 1}/{epochs}", leave=False):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        test_acc = eval_test_accuracy(model, test_loader, device)
        history.append({"epoch": epoch + 1, "loss": mean_loss, "test_accuracy": test_acc})
    return history


def collect_feats_logits(model, loader, device, num_classes):
    model.eval()
    feats, logits, labels = [], [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extract", leave=False):
            x = x.to(device)
            out = model(x)
            feat = model.produce_feature(x)
            y_np = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
            feats.append(feat.cpu().numpy())
            logits.append(out.cpu().numpy())
            labels.append(y_np)
    return (
        np.concatenate(feats, axis=0),
        np.concatenate(logits, axis=0),
        np.concatenate(labels, axis=0),
    )


def compute_centroids(embeddings, labels, num_classes, normalize=False):
    work = embeddings.copy()
    if normalize:
        norms = np.linalg.norm(work, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        work = work / norms
    centroids = []
    for c in range(num_classes):
        cls = work[labels == c]
        if cls.shape[0] == 0:
            centroids.append(np.zeros((work.shape[1],), dtype=np.float64))
            continue
        centroids.append(cls.mean(axis=0))
    return np.asarray(centroids)


def cosine_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    x = x / norms
    return x @ x.T


def cross_cosine_block(centroids_c10, centroids_c100):
    """Cosine similarity between CIFAR-10 class centroids (10, d) and CIFAR-100 (100, d) → (10, 100)."""
    a = np.asarray(centroids_c10, dtype=np.float64)
    b = np.asarray(centroids_c100, dtype=np.float64)
    na = np.linalg.norm(a, axis=1, keepdims=True)
    na[na == 0.0] = 1.0
    a = a / na
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    nb[nb == 0.0] = 1.0
    b = b / nb
    return a @ b.T


def resolve_cifar100_fine_names(datadir):
    try:
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root=str(datadir), train=True, download=True)
        return list(ds.classes)
    except Exception:
        return [f"class_{i}" for i in range(100)]


def rankings_payload_from_block(block, c100_names):
    block = np.asarray(block, dtype=np.float64)
    per = []
    for i in range(10):
        row = block[i]
        order = np.argsort(-row)
        ranking = []
        for rank_pos, j in enumerate(order.tolist()):
            jj = int(j)
            name = c100_names[jj] if jj < len(c100_names) else str(jj)
            ranking.append(
                {
                    "cifar100_index": jj,
                    "cifar100_name": name,
                    "similarity": float(row[jj]),
                    "rank": rank_pos + 1,
                }
            )
        per.append(
            {
                "cifar10_index": i,
                "cifar10_name": CIFAR10_CLASS_NAMES[i],
                "ranking": ranking,
            }
        )
    return per


def build_c10_c100_cross_bundle(feat_c, logit_c, datadir):
    fc = np.asarray(feat_c)
    lc = np.asarray(logit_c)
    pen = cross_cosine_block(fc[:10], fc[10:110])
    log_b = cross_cosine_block(lc[:10], lc[10:110])
    avg = (pen + log_b) / 2.0
    c100_names = resolve_cifar100_fine_names(datadir)
    return {
        "penultimate_matrix": pen,
        "logit_matrix": log_b,
        "average_matrix": avg,
        "penultimate_rankings": rankings_payload_from_block(pen, c100_names),
        "logit_rankings": rankings_payload_from_block(log_b, c100_names),
        "average_rankings": rankings_payload_from_block(avg, c100_names),
    }


def compute_centroids_pen_logit(model, test_loader, device, num_classes):
    feats, logits, labels = collect_feats_logits(model, test_loader, device, num_classes)
    feat_c = compute_centroids(feats, labels, num_classes, normalize=True)
    logit_c = compute_centroids(logits, labels, num_classes, normalize=False)
    return feat_c, logit_c


def save_json_small(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _float_match(a, b, rtol=1e-5, atol=1e-8):
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)


def seed_cache_matches(meta, args, dataset, model_name, seed):
    if not meta:
        return False
    if meta.get("dataset") != dataset or meta.get("model") != model_name:
        return False
    if int(meta.get("seed", -1)) != int(seed):
        return False
    if int(meta.get("epochs", -1)) != int(args.epochs):
        return False
    if meta.get("optimizer") != args.optimizer:
        return False
    if not _float_match(meta.get("lr"), args.lr):
        return False
    if not _float_match(meta.get("momentum"), args.momentum):
        return False
    if not _float_match(meta.get("weight_decay"), args.weight_decay):
        return False
    if int(meta.get("batch_size", -1)) != int(args.batch_size):
        return False
    if int(meta.get("eval_batch_size", -1)) != int(args.eval_batch_size):
        return False
    return True


def aggregate_cache_matches(meta, args, dataset, model_name, seeds):
    if not meta:
        return False
    if meta.get("dataset") != dataset or meta.get("model") != model_name:
        return False
    if sorted(int(s) for s in meta.get("seeds", [])) != sorted(int(s) for s in seeds):
        return False
    if int(meta.get("epochs", -1)) != int(args.epochs):
        return False
    if meta.get("optimizer") != args.optimizer:
        return False
    if not _float_match(meta.get("lr"), args.lr):
        return False
    if not _float_match(meta.get("momentum"), args.momentum):
        return False
    if not _float_match(meta.get("weight_decay"), args.weight_decay):
        return False
    if int(meta.get("batch_size", -1)) != int(args.batch_size):
        return False
    if int(meta.get("eval_batch_size", -1)) != int(args.eval_batch_size):
        return False
    return True


def seed_meta_payload(args, dataset, model_name, seed):
    return {
        "dataset": dataset,
        "model": model_name,
        "seed": int(seed),
        "epochs": int(args.epochs),
        "optimizer": args.optimizer,
        "lr": float(args.lr),
        "momentum": float(args.momentum),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size),
    }


def aggregate_meta_payload(args, dataset, model_name, seeds):
    d = seed_meta_payload(args, dataset, model_name, seeds[0])
    d["seeds"] = [int(s) for s in seeds]
    del d["seed"]
    return d


def model_fully_cached(result_dir, dataset, model_name, seeds, args):
    root = Path(result_dir) / dataset / model_name
    agg = root / "aggregate"
    mpath = agg / CACHE_META
    meta = read_json(mpath)
    if not aggregate_cache_matches(meta, args, dataset, model_name, seeds):
        return False
    if (
        not (agg / AGG_PENULTIMATE_PNG).is_file()
        or not (agg / AGG_LOGIT_PNG).is_file()
        or not (agg / AGG_PENULTIMATE_JSON).is_file()
        or not (agg / AGG_LOGIT_JSON).is_file()
        or not (agg / AGG_COMBINED_JSON).is_file()
        or not (agg / AGG_PRESET_JSON).is_file()
    ):
        return False
    for seed in seeds:
        sd = root / f"seed_{seed}"
        if (
            not (sd / SEED_PENULTIMATE_PNG).is_file()
            or not (sd / SEED_LOGIT_PNG).is_file()
            or not (sd / GRAPH_PNG).is_file()
        ):
            return False
        sm = read_json(sd / CACHE_META)
        if not seed_cache_matches(sm, args, dataset, model_name, seed):
            return False
    return True


def model_fully_cached_c10_c100(result_dir, model_name, seeds, args):
    root = Path(result_dir) / "cifar10+cifar100" / model_name
    agg = root / "aggregate"
    meta = read_json(agg / CACHE_META)
    if not aggregate_cache_matches(meta, args, "cifar10+cifar100", model_name, seeds):
        return False
    for name in (
        AGG_CROSS_PNG_PEN,
        AGG_CROSS_PNG_LOG,
        AGG_CROSS_PNG_AVG,
        AGG_RANK_JSON_PEN,
        AGG_RANK_JSON_LOG,
        AGG_RANK_JSON_AVG,
    ):
        if not (agg / name).is_file():
            return False
    for seed in seeds:
        sd = root / f"seed_{seed}"
        for name in (
            SEED_CROSS_PNG_PEN,
            SEED_CROSS_PNG_LOG,
            SEED_CROSS_PNG_AVG,
            SEED_RANK_JSON_PEN,
            SEED_RANK_JSON_LOG,
            SEED_RANK_JSON_AVG,
            GRAPH_PNG,
            CACHE_META,
        ):
            if not (sd / name).is_file():
                return False
        sm = read_json(sd / CACHE_META)
        if not seed_cache_matches(sm, args, "cifar10+cifar100", model_name, seed):
            return False
    return True


def save_training_graph(path, history, suptitle, *, fallback_text=None):
    """Two stacked line plots: train loss and test accuracy vs epoch; or text fallback (no curve data)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if history:
        epochs = [h["epoch"] for h in history]
        losses = [h["loss"] for h in history]
        accs = [h["test_accuracy"] for h in history]
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        ax0.plot(epochs, losses, color="#2563eb", marker="o", markersize=3, linewidth=1.2)
        ax0.set_ylabel("train loss (mean / batch)")
        ax0.grid(True, alpha=0.35)
        ax1.plot(epochs, accs, color="#16a34a", marker="o", markersize=3, linewidth=1.2)
        ax1.set_ylabel("test accuracy")
        ax1.set_xlabel("epoch")
        ax1.set_ylim(0.0, 1.0)
        ax1.grid(True, alpha=0.35)
        fig.suptitle(suptitle)
        fig.tight_layout()
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        msg = fallback_text or "No training curve data."
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, transform=ax.transAxes)
        fig.suptitle(suptitle)
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_similarity_heatmap(matrix, path, title, vmin=-1.0, vmax=1.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(max(5, n * 0.45), max(4, n * 0.4)))
    im = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap="coolwarm", aspect="equal")
    ax.set_title(title)
    ax.set_xlabel("class")
    ax.set_ylabel("class")
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_cross_heatmap(matrix, path, title, vmin=-1.0, vmax=1.0):
    """Rectangular heatmap for (10, 100) CIFAR-10 × CIFAR-100 cross-similarity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mat = np.asarray(matrix, dtype=np.float64)
    h, w = mat.shape
    fig, ax = plt.subplots(figsize=(min(24.0, max(10.0, w * 0.15)), max(3.5, h * 0.45)))
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap="coolwarm", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("CIFAR-100 fine class index")
    ax.set_ylabel("CIFAR-10 class index")
    if w <= 200:
        ax.set_xticks(np.linspace(0, w - 1, num=min(25, w)).astype(int))
    ax.set_yticks(np.arange(h))
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_mean_std_figure(mean_m, std_m, path, suptitle):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = mean_m.shape[0]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(max(10, n * 0.9), max(4, n * 0.45)))
    im0 = ax0.imshow(mean_m, vmin=-1.0, vmax=1.0, cmap="coolwarm", aspect="equal")
    ax0.set_title("Mean (cosine)")
    ax0.set_xlabel("class")
    ax0.set_ylabel("class")
    ax0.set_xticks(np.arange(n))
    ax0.set_yticks(np.arange(n))
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    smax = float(np.max(std_m)) if std_m.size else 1.0
    smax = max(smax, 1e-6)
    im1 = ax1.imshow(std_m, vmin=0.0, vmax=smax, cmap="magma", aspect="equal")
    ax1.set_title("Std across seeds")
    ax1.set_xlabel("class")
    ax1.set_ylabel("class")
    ax1.set_xticks(np.arange(n))
    ax1.set_yticks(np.arange(n))
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _offdiag_mean(matrix):
    if matrix.shape[0] <= 1:
        return 0.0
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    vals = matrix[mask]
    return float(np.mean(vals)) if vals.size else 0.0


def _split_metrics(sim_m, known_idx):
    n = int(sim_m.shape[0])
    known = sorted(int(x) for x in known_idx)
    known_set = set(known)
    unknown = [i for i in range(n) if i not in known_set]
    kk = sim_m[np.ix_(known, known)]
    known_internal_mean = _offdiag_mean(kk)

    if not unknown:
        return {
            "known_classes": known,
            "unknown_classes": [],
            "known_internal_mean": known_internal_mean,
            "unknown_to_known_mean": 0.0,
            "unknown_to_known_max_mean": 0.0,
            "hard_score": known_internal_mean * 0.1,
        }

    uk = sim_m[np.ix_(unknown, known)]
    unknown_to_known_mean = float(np.mean(uk)) if uk.size else 0.0
    unknown_to_known_max_mean = float(np.mean(np.max(uk, axis=1))) if uk.size else 0.0
    # Harder OSR when unknowns are close to knowns.
    hard_score = (
        (0.10 * known_internal_mean)
        + (0.35 * unknown_to_known_mean)
        + (0.55 * unknown_to_known_max_mean)
    )
    return {
        "known_classes": known,
        "unknown_classes": unknown,
        "known_internal_mean": known_internal_mean,
        "unknown_to_known_mean": unknown_to_known_mean,
        "unknown_to_known_max_mean": unknown_to_known_max_mean,
        "hard_score": hard_score,
    }


def _recommended_known_counts(num_classes):
    counts = list(range(1, 10)) + [50, 100]
    return [k for k in counts if 1 <= k < int(num_classes)]


def _build_presets_for_k(sim_m, k, exhaustive_limit=20000, top_keep=30):
    n = int(sim_m.shape[0])
    total_combos = math.comb(n, k)
    rows = []
    mode = "greedy_approx"
    if total_combos <= exhaustive_limit:
        mode = "exhaustive"
        for combo in itertools.combinations(range(n), k):
            rows.append(_split_metrics(sim_m, combo))
        rows.sort(key=lambda r: r["hard_score"], reverse=True)
        hardest = rows[0]
        easiest = rows[-1]
        top_hard = rows[: min(top_keep, len(rows))]
        top_easy = list(reversed(rows[-min(top_keep, len(rows)) :]))
        return {
            "k_known": int(k),
            "mode": mode,
            "total_combinations": int(total_combos),
            "variant1_easy": easiest,
            "variant2_hard": hardest,
            "top_hard_ranked": top_hard,
            "top_easy_ranked": top_easy,
        }

    # Approximation for large combinatorics: rank by class centrality (mean similarity to others).
    centrality = np.asarray(sim_m, dtype=np.float64).mean(axis=1)
    hard_known = np.argsort(-centrality)[:k].tolist()
    easy_known = np.argsort(centrality)[:k].tolist()
    return {
        "k_known": int(k),
        "mode": mode,
        "total_combinations": int(total_combos),
        "variant1_easy": _split_metrics(sim_m, easy_known),
        "variant2_hard": _split_metrics(sim_m, hard_known),
        "top_hard_ranked": [],
        "top_easy_ranked": [],
    }


def build_known_preset_rankings(sim_m):
    n = int(sim_m.shape[0])
    out = {
        "num_classes": n,
        "counts_requested": [1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 100],
        "counts_computed": _recommended_known_counts(n),
        "by_k": {},
    }
    for k in out["counts_computed"]:
        out["by_k"][f"{k}_known"] = _build_presets_for_k(sim_m, int(k))
    return out


def _load_checkpoint_state(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def compute_penultimate_and_logit_cosine(model, test_loader, device, known_classes):
    feats, logits, labels = collect_feats_logits(model, test_loader, device, len(known_classes))
    n = len(known_classes)
    feat_c = compute_centroids(feats, labels, n, normalize=True)
    logit_c = compute_centroids(logits, labels, n, normalize=False)
    return cosine_matrix(feat_c), cosine_matrix(logit_c)


def write_seed_outputs(args, out_dir, dataset, model_name, seed, penultimate_cos, logit_cos):
    out_dir = Path(out_dir)
    save_similarity_heatmap(
        penultimate_cos,
        out_dir / SEED_PENULTIMATE_PNG,
        f"{dataset} / {model_name} / seed {seed}\nPenultimate layer · centroid cosine similarity",
    )
    save_similarity_heatmap(
        logit_cos,
        out_dir / SEED_LOGIT_PNG,
        f"{dataset} / {model_name} / seed {seed}\nRaw logits · centroid cosine similarity",
    )
    save_json_small(out_dir / CACHE_META, seed_meta_payload(args, dataset, model_name, seed))


def write_c10_c100_seed_outputs(args, out_dir, dataset, model_name, seed, bundle):
    out_dir = Path(out_dir)
    save_cross_heatmap(
        bundle["penultimate_matrix"],
        out_dir / SEED_CROSS_PNG_PEN,
        f"{dataset} / {model_name} / seed {seed}\nCIFAR-10 × CIFAR-100 · penultimate centroid cosine",
    )
    save_cross_heatmap(
        bundle["logit_matrix"],
        out_dir / SEED_CROSS_PNG_LOG,
        f"{dataset} / {model_name} / seed {seed}\nCIFAR-10 × CIFAR-100 · logit centroid cosine",
    )
    save_cross_heatmap(
        bundle["average_matrix"],
        out_dir / SEED_CROSS_PNG_AVG,
        f"{dataset} / {model_name} / seed {seed}\nCIFAR-10 × CIFAR-100 · average (penultimate + logit) / 2",
    )
    save_json_small(
        out_dir / SEED_RANK_JSON_PEN,
        {
            "schema": "cifar10_to_cifar100_rankings_v1",
            "method": "penultimate_centroid_cosine",
            "dataset": dataset,
            "model": model_name,
            "seed": int(seed),
            "per_cifar10_class": bundle["penultimate_rankings"],
        },
    )
    save_json_small(
        out_dir / SEED_RANK_JSON_LOG,
        {
            "schema": "cifar10_to_cifar100_rankings_v1",
            "method": "logit_centroid_cosine",
            "dataset": dataset,
            "model": model_name,
            "seed": int(seed),
            "per_cifar10_class": bundle["logit_rankings"],
        },
    )
    save_json_small(
        out_dir / SEED_RANK_JSON_AVG,
        {
            "schema": "cifar10_to_cifar100_rankings_v1",
            "method": "average_penultimate_logit_cosine",
            "dataset": dataset,
            "model": model_name,
            "seed": int(seed),
            "per_cifar10_class": bundle["average_rankings"],
        },
    )
    save_json_small(out_dir / CACHE_META, seed_meta_payload(args, dataset, model_name, seed))


def run_single_seed(args, dataset, model_name, seed):
    set_seed(seed)
    device = torch.device(args.device)
    out_dir = Path(args.result_dir) / dataset / model_name / f"seed_{seed}"
    channels, size = dataset_shape(dataset)
    ckpt_path = out_dir / "model.pt"
    meta_path = out_dir / CACHE_META

    train_loader, test_loader, known_classes = make_train_test_loaders(
        dataset=dataset,
        datadir=args.datadir,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
    )
    model_args = make_model_args(model_name, args.optimizer, args.lr, args.momentum, args.weight_decay)
    model = build_model(model_args, channels, size, len(known_classes))

    loaded_ckpt = False
    if not args.force_train and ckpt_path.is_file() and meta_path.is_file():
        sm = read_json(meta_path)
        if seed_cache_matches(sm, args, dataset, model_name, seed):
            model.load_state_dict(_load_checkpoint_state(ckpt_path, device))
            loaded_ckpt = True
            print(f"Loaded checkpoint (no train): {ckpt_path}")

    train_history = []
    if not loaded_ckpt:
        train_history = train_closed_set(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            optimizer_name=args.optimizer,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    if dataset == "cifar10+cifar100":
        feat_c, logit_c = compute_centroids_pen_logit(
            model, test_loader, device, len(known_classes)
        )
        bundle = build_c10_c100_cross_bundle(feat_c, logit_c, args.datadir)
        write_c10_c100_seed_outputs(args, out_dir, dataset, model_name, seed, bundle)
    else:
        penultimate_cos, logit_cos = compute_penultimate_and_logit_cosine(
            model, test_loader, device, known_classes
        )
        write_seed_outputs(args, out_dir, dataset, model_name, seed, penultimate_cos, logit_cos)

    graph_title = f"{dataset} / {model_name} / seed {seed}"
    if train_history:
        save_training_graph(out_dir / GRAPH_PNG, train_history, graph_title)
    else:
        acc_eval = eval_test_accuracy(model, test_loader, device)
        if loaded_ckpt:
            fb = (
                "Training skipped (checkpoint load).\n"
                f"Test accuracy (eval): {acc_eval:.4f}\n"
                "Loss curve not available."
            )
        else:
            fb = (
                f"No training epochs (epochs={int(args.epochs)}).\n"
                f"Test accuracy (eval): {acc_eval:.4f}"
            )
        save_training_graph(out_dir / GRAPH_PNG, [], graph_title, fallback_text=fb)

    if args.save_model_weights:
        torch.save(model.state_dict(), out_dir / "model.pt")

    if dataset == "cifar10+cifar100":
        return {
            "seed": seed,
            "cross_penultimate": bundle["penultimate_matrix"],
            "cross_logit": bundle["logit_matrix"],
            "cross_average": bundle["average_matrix"],
        }
    return {
        "seed": seed,
        "penultimate_cosine": penultimate_cos,
        "logit_cosine": logit_cos,
    }


def save_c10_c100_aggregate_outputs(args, model_name, seeds, run_results):
    stack_p = [r["cross_penultimate"] for r in run_results]
    stack_l = [r["cross_logit"] for r in run_results]
    stack_a = [r["cross_average"] for r in run_results]
    mean_p = np.stack(stack_p, axis=0).mean(axis=0)
    mean_l = np.stack(stack_l, axis=0).mean(axis=0)
    mean_a = np.stack(stack_a, axis=0).mean(axis=0)
    c100_names = resolve_cifar100_fine_names(args.datadir)
    agg_dir = Path(args.result_dir) / "cifar10+cifar100" / model_name / "aggregate"
    save_cross_heatmap(
        mean_p,
        agg_dir / AGG_CROSS_PNG_PEN,
        f"cifar10+cifar100 / {model_name} · mean cross-similarity (seeds {seeds}) · penultimate",
    )
    save_cross_heatmap(
        mean_l,
        agg_dir / AGG_CROSS_PNG_LOG,
        f"cifar10+cifar100 / {model_name} · mean cross-similarity (seeds {seeds}) · logit",
    )
    save_cross_heatmap(
        mean_a,
        agg_dir / AGG_CROSS_PNG_AVG,
        f"cifar10+cifar100 / {model_name} · mean cross-similarity (seeds {seeds}) · average",
    )
    save_json_small(
        agg_dir / AGG_RANK_JSON_PEN,
        {
            "schema": "aggregate_cifar10_to_cifar100_v1",
            "method": "penultimate_centroid_cosine",
            "seeds": [int(s) for s in seeds],
            "mean_cross_matrix": np.asarray(mean_p, dtype=np.float64).round(8).tolist(),
            "per_cifar10_class": rankings_payload_from_block(mean_p, c100_names),
        },
    )
    save_json_small(
        agg_dir / AGG_RANK_JSON_LOG,
        {
            "schema": "aggregate_cifar10_to_cifar100_v1",
            "method": "logit_centroid_cosine",
            "seeds": [int(s) for s in seeds],
            "mean_cross_matrix": np.asarray(mean_l, dtype=np.float64).round(8).tolist(),
            "per_cifar10_class": rankings_payload_from_block(mean_l, c100_names),
        },
    )
    save_json_small(
        agg_dir / AGG_RANK_JSON_AVG,
        {
            "schema": "aggregate_cifar10_to_cifar100_v1",
            "method": "average_penultimate_logit_cosine",
            "seeds": [int(s) for s in seeds],
            "mean_cross_matrix": np.asarray(mean_a, dtype=np.float64).round(8).tolist(),
            "per_cifar10_class": rankings_payload_from_block(mean_a, c100_names),
        },
    )
    save_json_small(agg_dir / CACHE_META, aggregate_meta_payload(args, "cifar10+cifar100", model_name, seeds))


def save_aggregate_outputs(args, dataset, model_name, seeds, run_results):
    if dataset == "cifar10+cifar100":
        save_c10_c100_aggregate_outputs(args, model_name, seeds, run_results)
        return
    stack_p = [r["penultimate_cosine"] for r in run_results]
    stack_l = [r["logit_cosine"] for r in run_results]
    pu = np.stack(stack_p, axis=0)
    lo = np.stack(stack_l, axis=0)
    mean_p, std_p = pu.mean(axis=0), pu.std(axis=0)
    mean_l, std_l = lo.mean(axis=0), lo.std(axis=0)
    mean_combo = (mean_p + mean_l) / 2.0

    agg_dir = Path(args.result_dir) / dataset / model_name / "aggregate"
    save_mean_std_figure(
        mean_p,
        std_p,
        agg_dir / AGG_PENULTIMATE_PNG,
        f"{dataset} / {model_name} · penultimate centroid cosine (mean | std)",
    )
    save_mean_std_figure(
        mean_l,
        std_l,
        agg_dir / AGG_LOGIT_PNG,
        f"{dataset} / {model_name} · logit centroid cosine (mean | std)",
    )
    save_json_small(
        agg_dir / AGG_PENULTIMATE_JSON,
        {"matrix": np.asarray(mean_p, dtype=np.float64).round(8).tolist()},
    )
    save_json_small(
        agg_dir / AGG_LOGIT_JSON,
        {"matrix": np.asarray(mean_l, dtype=np.float64).round(8).tolist()},
    )
    save_json_small(
        agg_dir / AGG_COMBINED_JSON,
        {"matrix": np.asarray(mean_combo, dtype=np.float64).round(8).tolist()},
    )
    save_json_small(
        agg_dir / AGG_PRESET_JSON,
        {
            "penultimate": build_known_preset_rankings(mean_p),
            "logit": build_known_preset_rankings(mean_l),
            "combined": build_known_preset_rankings(mean_combo),
            "difficulty_definition": {
                "variant1": "easy (unknown classes dissimilar to known classes)",
                "variant2": "hard (unknown classes similar to known classes)",
            },
        },
    )
    save_json_small(agg_dir / CACHE_META, aggregate_meta_payload(args, dataset, model_name, seeds))


def get_args():
    parser = argparse.ArgumentParser(description="Closed-set centroid cosine similarity → PNG heatmaps.")
    parser.add_argument("--datasets", type=str, default="mnist fashion-mnist cifar10")
    parser.add_argument("--models", type=str, default="SimpleCNN2")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        metavar="N",
        help="One or more RNG seeds (e.g. --seeds 1 2 3).",
    )
    parser.add_argument("--datadir", type=str, default="./data")
    parser.add_argument("--result_dir", type=str, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=None, help="Override dataset default epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override dataset default learning rate.")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--save_model_weights", action="store_true")
    parser.add_argument(
        "--force_train",
        action="store_true",
        help="Ignore PNG/meta cache and checkpoint resume; train from scratch.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    datasets = [d for d in parse_str_list(args.datasets) if d in SUPPORTED_DATASETS]
    if len(datasets) == 1 and datasets[0] == "cifar10+cifar100" and args.result_dir == DEFAULT_RESULT_DIR:
        args.result_dir = DEFAULT_RESULT_DIR_C10_C100
    models = [m for m in parse_str_list(args.models) if m in SUPPORTED_MODELS]
    seeds = list(args.seeds)
    if not datasets:
        raise ValueError(f"No supported datasets selected. Supported: {SUPPORTED_DATASETS}")
    if not models:
        raise ValueError(f"No supported models selected. Supported: {SUPPORTED_MODELS}")
    if not seeds:
        raise ValueError("Provide at least one seed.")

    for dataset in datasets:
        dataset_lr = args.lr if args.lr is not None else default_lr(dataset)
        dataset_epochs = args.epochs if args.epochs is not None else default_epochs(dataset)
        for model_name in models:
            run_args = SimpleNamespace(**vars(args))
            run_args.lr = dataset_lr
            run_args.epochs = dataset_epochs

            if dataset == "cifar10+cifar100":
                if model_fully_cached_c10_c100(run_args.result_dir, model_name, seeds, run_args) and not run_args.force_train:
                    print(f"Skip model (cifar10+cifar100 cross outputs + meta match): {dataset}/{model_name}")
                    continue
            elif model_fully_cached(run_args.result_dir, dataset, model_name, seeds, run_args) and not run_args.force_train:
                print(f"Skip model (all PNGs + aggregate + meta match): {dataset}/{model_name}")
                continue

            run_results = []
            for seed in seeds:
                print(f"Similarity PNGs: dataset={dataset} model={model_name} seed={seed}")
                run_results.append(run_single_seed(run_args, dataset, model_name, seed))

            save_aggregate_outputs(run_args, dataset, model_name, seeds, run_results)

    print(
        f"Done. Under {args.result_dir}/<dataset>/<model>/: seed_*/ outputs and aggregate/ "
        f"(for cifar10+cifar100: cross heatmaps + cifar10_to_cifar100_rankings_*.json)."
    )


if __name__ == "__main__":
    main()
