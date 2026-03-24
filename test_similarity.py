"""
Closed-set class similarity analysis.

Trains a classifier on all classes of each dataset, extracts embeddings/logits on the
test split, and saves pairwise class-similarity matrices plus aggregate summaries.
"""

import argparse
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import get_osr_centralized_loaders
from main import build_model


SUPPORTED_DATASETS = ("mnist", "fashion-mnist", "cifar10")
SUPPORTED_MODELS = (
    "SimpleCNN",
    "SimpleCNN2",
    "SimpleCNN3",
    "SimpleCNN4",
    "SimpleCNN5",
    "alex",
    "lenet",
    "largecnn",
    "vgg16",
    "resnet18",
)


def parse_int_list(text):
    return [int(x.strip()) for x in str(text).replace(",", " ").split() if x.strip()]


def parse_str_list(text):
    return [x.strip() for x in str(text).replace(",", " ").split() if x.strip()]


def dataset_num_classes(dataset):
    if dataset in ("mnist", "fashion-mnist", "cifar10", "svhn"):
        return 10
    if dataset == "cifar100":
        return 100
    if dataset == "tiny-imagenet":
        return 200
    raise ValueError(f"Unsupported dataset: {dataset}")


def dataset_shape(dataset):
    if dataset == "mnist":
        return 3, 28
    if dataset == "fashion-mnist":
        return 3, 28
    if dataset == "cifar10":
        return 3, 32
    raise ValueError(f"Unsupported dataset for similarity study: {dataset}")


def default_epochs(dataset):
    if dataset in ("mnist", "fashion-mnist"):
        return 20
    if dataset == "cifar10":
        return 100
    return 20


def default_lr(dataset):
    if dataset in ("mnist", "fashion-mnist"):
        return 0.001
    if dataset == "cifar10":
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


def to_serializable_matrix(x):
    return [[float(v) for v in row] for row in np.asarray(x)]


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


def train_closed_set(model, train_loader, device, epochs, optimizer_name, lr, momentum, weight_decay):
    model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = build_optimizer(model, optimizer_name, lr, momentum, weight_decay)
    history = []
    for epoch in range(epochs):
        epoch_losses = []
        correct = 0
        total = 0
        for x, y in tqdm(train_loader, desc=f"Train {epoch + 1}/{epochs}", leave=False):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.size(0))
        history.append({
            "epoch": epoch + 1,
            "loss": float(np.mean(epoch_losses) if epoch_losses else 0.0),
            "train_accuracy": float(correct / total) if total else 0.0,
        })
    return history


def collect_outputs(model, loader, device, num_classes):
    model.eval()
    feats, logits, labels, preds = [], [], [], []
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extract", leave=False):
            x = x.to(device)
            out = model(x)
            feat = model.produce_feature(x)
            pred = out.argmax(dim=1).cpu().numpy()
            y_np = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
            feat_np = feat.cpu().numpy()
            logit_np = out.cpu().numpy()
            feats.append(feat_np)
            logits.append(logit_np)
            labels.append(y_np)
            preds.append(pred)
            for t, p in zip(y_np, pred):
                confusion[int(t), int(p)] += 1
    return (
        np.concatenate(feats, axis=0),
        np.concatenate(logits, axis=0),
        np.concatenate(labels, axis=0),
        np.concatenate(preds, axis=0),
        confusion,
    )


def compute_centroids(embeddings, labels, num_classes, normalize=False):
    work = embeddings.copy()
    if normalize:
        norms = np.linalg.norm(work, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        work = work / norms
    centroids = []
    spreads = []
    counts = []
    for c in range(num_classes):
        cls = work[labels == c]
        counts.append(int(cls.shape[0]))
        if cls.shape[0] == 0:
            centroids.append(np.zeros((work.shape[1],), dtype=np.float64))
            spreads.append(0.0)
            continue
        centroid = cls.mean(axis=0)
        centroids.append(centroid)
        spreads.append(float(np.linalg.norm(cls - centroid, axis=1).mean()))
    return np.asarray(centroids), np.asarray(spreads), counts


def cosine_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    x = x / norms
    return x @ x.T


def euclidean_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    sq = np.sum(x * x, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (x @ x.T), 0.0)
    return np.sqrt(dist2)


def confusion_similarity_matrix(confusion):
    confusion = np.asarray(confusion, dtype=np.float64)
    row_sums = confusion.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    cond = confusion / row_sums
    out = np.zeros_like(confusion, dtype=np.float64)
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            if i == j:
                out[i, j] = 1.0
            else:
                out[i, j] = 0.5 * (cond[i, j] + cond[j, i])
    return out


def nearest_centroid_matrix(embeddings, labels, centroids):
    x = np.asarray(embeddings, dtype=np.float64)
    c = np.asarray(centroids, dtype=np.float64)
    x_sq = np.sum(x * x, axis=1, keepdims=True)
    c_sq = np.sum(c * c, axis=1, keepdims=True).T
    dist2 = np.maximum(x_sq + c_sq - 2.0 * (x @ c.T), 0.0)
    nearest = np.argmin(dist2, axis=1)
    mat = np.zeros((c.shape[0], c.shape[0]), dtype=np.float64)
    for true_label, pred_centroid in zip(labels, nearest):
        mat[int(true_label), int(pred_centroid)] += 1.0
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return mat / row_sums


def pairwise_top_entries(matrix, largest=True, top_k=5):
    mat = np.asarray(matrix, dtype=np.float64)
    n = mat.shape[0]
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append((float(mat[i, j]), i, j))
    vals.sort(reverse=largest, key=lambda x: x[0])
    return [{"score": score, "class_a": i, "class_b": j} for score, i, j in vals[:top_k]]


def rankdata_average(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size != b.size or a.size == 0:
        return None
    ra = rankdata_average(a)
    rb = rankdata_average(b)
    sa = ra.std()
    sb = rb.std()
    if sa == 0.0 or sb == 0.0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def upper_triangle_values(matrix):
    mat = np.asarray(matrix, dtype=np.float64)
    idx = np.triu_indices(mat.shape[0], k=1)
    return mat[idx]


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_single_experiment(args, dataset, model_name, seed):
    set_seed(seed)
    device = torch.device(args.device)
    train_loader, test_loader, known_classes = make_train_test_loaders(
        dataset=dataset,
        datadir=args.datadir,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
    )
    channels, size = dataset_shape(dataset)
    model_args = make_model_args(model_name, args.optimizer, args.lr, args.momentum, args.weight_decay)
    model = build_model(model_args, channels, size, len(known_classes))
    history = train_closed_set(
        model=model,
        train_loader=train_loader,
        device=device,
        epochs=args.epochs,
        optimizer_name=args.optimizer,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    feats, logits, labels, preds, confusion = collect_outputs(
        model=model,
        loader=test_loader,
        device=device,
        num_classes=len(known_classes),
    )

    feat_centroids, feat_spreads, counts = compute_centroids(feats, labels, len(known_classes), normalize=True)
    logit_centroids, logit_spreads, _ = compute_centroids(logits, labels, len(known_classes), normalize=False)
    feat_cos = cosine_matrix(feat_centroids)
    feat_dist = euclidean_matrix(feat_centroids)
    logit_cos = cosine_matrix(logit_centroids)
    logit_dist = euclidean_matrix(logit_centroids)
    conf_sim = confusion_similarity_matrix(confusion)
    nearest_centroid = nearest_centroid_matrix(feats, labels, feat_centroids)
    test_accuracy = float((preds == labels).mean()) if labels.size else 0.0

    out_dir = (
        Path(args.result_dir)
        / dataset
        / model_name
        / f"seed_{seed}"
    )
    save_json(out_dir / "metadata.json", {
        "dataset": dataset,
        "model": model_name,
        "seed": seed,
        "epochs": args.epochs,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "train_history": history,
        "test_accuracy": test_accuracy,
    })
    save_json(out_dir / "class_stats.json", {
        "class_counts": counts,
        "feature_spread": [float(x) for x in feat_spreads],
        "logit_spread": [float(x) for x in logit_spreads],
    })
    save_json(out_dir / "feature_centroid_cosine_matrix.json", {"matrix": to_serializable_matrix(feat_cos)})
    save_json(out_dir / "feature_centroid_distance_matrix.json", {"matrix": to_serializable_matrix(feat_dist)})
    save_json(out_dir / "logit_centroid_cosine_matrix.json", {"matrix": to_serializable_matrix(logit_cos)})
    save_json(out_dir / "logit_centroid_distance_matrix.json", {"matrix": to_serializable_matrix(logit_dist)})
    save_json(out_dir / "confusion_matrix.json", {"matrix": confusion.astype(int).tolist()})
    save_json(out_dir / "confusion_similarity_matrix.json", {"matrix": to_serializable_matrix(conf_sim)})
    save_json(out_dir / "nearest_centroid_matrix.json", {"matrix": to_serializable_matrix(nearest_centroid)})
    save_json(out_dir / "summary.json", {
        "test_accuracy": test_accuracy,
        "top_feature_pairs": pairwise_top_entries(feat_cos, largest=True, top_k=args.top_k_pairs),
        "top_confusion_pairs": pairwise_top_entries(conf_sim, largest=True, top_k=args.top_k_pairs),
        "most_separated_feature_pairs": pairwise_top_entries(feat_dist, largest=True, top_k=args.top_k_pairs),
    })
    if args.save_model_weights:
        torch.save(model.state_dict(), out_dir / "model.pt")
    return {
        "dataset": dataset,
        "model": model_name,
        "seed": seed,
        "out_dir": str(out_dir),
        "test_accuracy": test_accuracy,
        "feature_centroid_cosine": feat_cos,
        "feature_centroid_distance": feat_dist,
        "logit_centroid_cosine": logit_cos,
        "logit_centroid_distance": logit_dist,
        "confusion_similarity": conf_sim,
        "nearest_centroid": nearest_centroid,
    }


def summarize_model_runs(dataset_dir, model_name, run_results, top_k):
    matrices = {
        "feature_centroid_cosine": np.stack([r["feature_centroid_cosine"] for r in run_results], axis=0),
        "feature_centroid_distance": np.stack([r["feature_centroid_distance"] for r in run_results], axis=0),
        "logit_centroid_cosine": np.stack([r["logit_centroid_cosine"] for r in run_results], axis=0),
        "logit_centroid_distance": np.stack([r["logit_centroid_distance"] for r in run_results], axis=0),
        "confusion_similarity": np.stack([r["confusion_similarity"] for r in run_results], axis=0),
        "nearest_centroid": np.stack([r["nearest_centroid"] for r in run_results], axis=0),
    }
    agg_dir = dataset_dir / model_name / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    for name, values in matrices.items():
        save_json(agg_dir / f"{name}_mean.json", {"matrix": to_serializable_matrix(values.mean(axis=0))})
        save_json(agg_dir / f"{name}_std.json", {"matrix": to_serializable_matrix(values.std(axis=0))})

    seed_consistency = []
    for i in range(len(run_results)):
        for j in range(i + 1, len(run_results)):
            corr = spearman_corr(
                upper_triangle_values(run_results[i]["feature_centroid_cosine"]),
                upper_triangle_values(run_results[j]["feature_centroid_cosine"]),
            )
            seed_consistency.append({
                "seed_a": int(run_results[i]["seed"]),
                "seed_b": int(run_results[j]["seed"]),
                "feature_centroid_cosine_spearman": corr,
            })

    mean_feature = matrices["feature_centroid_cosine"].mean(axis=0)
    mean_conf = matrices["confusion_similarity"].mean(axis=0)
    save_json(agg_dir / "summary.json", {
        "model": model_name,
        "num_seeds": len(run_results),
        "test_accuracy_mean": float(np.mean([r["test_accuracy"] for r in run_results])),
        "test_accuracy_std": float(np.std([r["test_accuracy"] for r in run_results])),
        "seed_consistency": seed_consistency,
        "top_feature_pairs": pairwise_top_entries(mean_feature, largest=True, top_k=top_k),
        "top_confusion_pairs": pairwise_top_entries(mean_conf, largest=True, top_k=top_k),
    })
    return {
        "model": model_name,
        "feature_centroid_cosine_mean": mean_feature,
        "confusion_similarity_mean": mean_conf,
    }


def summarize_dataset_runs(result_dir, dataset, model_summaries):
    dataset_dir = Path(result_dir) / dataset
    cross_dir = dataset_dir / "cross_model"
    cross_dir.mkdir(parents=True, exist_ok=True)
    model_names = sorted(model_summaries.keys())
    feature_corrs = []
    confusion_corrs = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a = model_summaries[model_names[i]]
            b = model_summaries[model_names[j]]
            feature_corrs.append({
                "model_a": model_names[i],
                "model_b": model_names[j],
                "spearman": spearman_corr(
                    upper_triangle_values(a["feature_centroid_cosine_mean"]),
                    upper_triangle_values(b["feature_centroid_cosine_mean"]),
                ),
            })
            confusion_corrs.append({
                "model_a": model_names[i],
                "model_b": model_names[j],
                "spearman": spearman_corr(
                    upper_triangle_values(a["confusion_similarity_mean"]),
                    upper_triangle_values(b["confusion_similarity_mean"]),
                ),
            })

    consensus_feature = np.mean(
        [model_summaries[m]["feature_centroid_cosine_mean"] for m in model_names],
        axis=0,
    )
    consensus_conf = np.mean(
        [model_summaries[m]["confusion_similarity_mean"] for m in model_names],
        axis=0,
    )
    save_json(cross_dir / "feature_centroid_cosine_consensus.json", {"matrix": to_serializable_matrix(consensus_feature)})
    save_json(cross_dir / "confusion_similarity_consensus.json", {"matrix": to_serializable_matrix(consensus_conf)})
    save_json(cross_dir / "summary.json", {
        "dataset": dataset,
        "models": model_names,
        "feature_centroid_cosine_model_correlations": feature_corrs,
        "confusion_similarity_model_correlations": confusion_corrs,
        "consensus_top_feature_pairs": pairwise_top_entries(consensus_feature, largest=True, top_k=5),
        "consensus_top_confusion_pairs": pairwise_top_entries(consensus_conf, largest=True, top_k=5),
    })


def get_args():
    parser = argparse.ArgumentParser(description="Closed-set class similarity analysis.")
    parser.add_argument("--datasets", type=str, default="mnist fashion-mnist cifar10")
    parser.add_argument("--models", type=str, default="SimpleCNN2")
    parser.add_argument("--seeds", type=str, default="1 2 3")
    parser.add_argument("--datadir", type=str, default="./data")
    parser.add_argument("--result_dir", type=str, default="results/class_similarity")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=None, help="Override dataset default epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override dataset default learning rate.")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--top_k_pairs", type=int, default=5)
    parser.add_argument("--save_model_weights", action="store_true")
    return parser.parse_args()


def main():
    args = get_args()
    datasets = [d for d in parse_str_list(args.datasets) if d in SUPPORTED_DATASETS]
    models = [m for m in parse_str_list(args.models) if m in SUPPORTED_MODELS]
    seeds = parse_int_list(args.seeds)
    if not datasets:
        raise ValueError(f"No supported datasets selected. Supported: {SUPPORTED_DATASETS}")
    if not models:
        raise ValueError(f"No supported models selected. Supported: {SUPPORTED_MODELS}")
    if not seeds:
        raise ValueError("Provide at least one seed.")

    all_results = []
    for dataset in datasets:
        dataset_lr = args.lr if args.lr is not None else default_lr(dataset)
        dataset_epochs = args.epochs if args.epochs is not None else default_epochs(dataset)
        dataset_model_summaries = {}
        for model_name in models:
            run_results = []
            for seed in seeds:
                print(f"Running similarity study: dataset={dataset} model={model_name} seed={seed}")
                run_args = SimpleNamespace(**vars(args))
                run_args.lr = dataset_lr
                run_args.epochs = dataset_epochs
                result = run_single_experiment(run_args, dataset, model_name, seed)
                run_results.append(result)
                all_results.append(result)
            dataset_dir = Path(args.result_dir) / dataset
            dataset_model_summaries[model_name] = summarize_model_runs(
                dataset_dir=dataset_dir,
                model_name=model_name,
                run_results=run_results,
                top_k=args.top_k_pairs,
            )
        summarize_dataset_runs(args.result_dir, dataset, dataset_model_summaries)

    manifest = {
        "datasets": datasets,
        "models": models,
        "seeds": seeds,
        "result_dir": args.result_dir,
    }
    save_json(Path(args.result_dir) / "manifest.json", manifest)
    print(f"Saved similarity analysis to {args.result_dir}")


if __name__ == "__main__":
    main()
