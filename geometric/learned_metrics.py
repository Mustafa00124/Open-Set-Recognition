"""Learned-representation, classifier, and circuit geometry metrics."""

import json
from typing import Any, Optional

import numpy as np
import torch

from geometric.metric_utils import twonn_intrinsic_dimension


def _unwrap_logits(out):
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def collect_embeddings(model, loader, device, known_classes,
                       include_synthetic=0, neg_gen=None, train_loader=None, args=None):
    """
    Collect penultimate features and logits, and labels for plotting/metrics.

    Returns:
      feats: (N, D) penultimate
      logits: (N, C) logits
      types: list of 'known' | 'synthetic_neg' | 'real_neg'
      display_labels: list of int
    """
    known_set = set(int(c) for c in known_classes)

    feats_list, logits_list, types_list, labels_list = [], [], [], []

    model.eval()
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            feat = model.produce_feature(X)
            out = _unwrap_logits(model(X))
            y_np = y.numpy() if hasattr(y, 'numpy') else np.array(y)
            for i in range(X.size(0)):
                true_label = int(y_np[i])
                feats_list.append(feat[i].cpu().numpy())
                logits_list.append(out[i].cpu().numpy())
                if true_label in known_set:
                    types_list.append('known')
                else:
                    types_list.append('real_neg')
                labels_list.append(true_label)

    if include_synthetic > 0 and neg_gen is not None and train_loader is not None and args is not None:
        count = 0
        for batch in train_loader:
            if count >= include_synthetic:
                break
            X, y = batch[0], batch[1]
            X, y = X.to(device), y.to(device)
            if X.size(0) < 2:
                continue
            x_neg = neg_gen(X, y)
            if x_neg is None or x_neg.size(0) == 0:
                continue
            with torch.no_grad():
                feat_neg = model.produce_feature(x_neg)
                out_neg = _unwrap_logits(model(x_neg))
            y_cpu = y.cpu().numpy()
            source_classes = np.array([known_classes[yi] for yi in y_cpu])
            n_neg = min(x_neg.size(0), len(source_classes))
            for i in range(n_neg):
                feats_list.append(feat_neg[i].detach().cpu().numpy())
                logits_list.append(out_neg[i].detach().cpu().numpy())
                types_list.append('synthetic_neg')
                labels_list.append(int(source_classes[i]))
            count += 1

    feats = np.array(feats_list)
    logits = np.array(logits_list)
    return feats, logits, types_list, labels_list


def _dataset_denorm_stats(dataset: str, label: int | None = None):
    ds = str(dataset or "").strip().lower()
    if ds in {"cifar10", "cifar10+cifar100"}:
        return (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    if ds == "cifar100":
        return (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    if ds == "cifar10-100":
        if label is not None and int(label) < 10:
            return (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        return (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    if ds in {"mnist", "mnist-emnist", "fashion-mnist"}:
        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    if ds == "tiny-imagenet":
        return (0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)
    return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def load_dino_embedding_backend(device: str | None = None) -> dict[str, Any]:
    import timm

    model_name = "vit_base_patch14_dinov2.lvd142m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    use_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(use_device)
    model.eval()
    return {
        "kind": "dino",
        "model_name": model_name,
        "model": model,
        "transform": transform,
        "device": use_device,
    }


def collect_dino_embeddings(loader, device, dataset, known_classes, include_synthetic=0, neg_gen=None, train_loader=None, args=None):
    from torchvision.transforms.functional import to_pil_image

    backend = load_dino_embedding_backend(device)
    known_set = set(int(c) for c in known_classes)
    feats_list, types_list, labels_list = [], [], []

    model = backend["model"]
    transform = backend["transform"]
    use_device = backend["device"]

    model.eval()
    with torch.inference_mode():
        for X, y in loader:
            y_np = y.numpy() if hasattr(y, "numpy") else np.array(y)
            batch = []
            for i in range(X.size(0)):
                lbl = int(y_np[i])
                mean, std = _dataset_denorm_stats(dataset, lbl)
                mean_t = torch.as_tensor(mean, dtype=X.dtype, device=X.device).view(-1, 1, 1)
                std_t = torch.as_tensor(std, dtype=X.dtype, device=X.device).view(-1, 1, 1)
                sample = X[i].detach().cpu().float()
                sample = sample * std_t.detach().cpu() + mean_t.detach().cpu()
                sample = torch.clamp(sample, 0.0, 1.0)
                pil_img = to_pil_image(sample)
                batch.append(transform(pil_img))
                labels_list.append(lbl)
                types_list.append("known" if lbl in known_set else "real_neg")
            if not batch:
                continue
            X_dino = torch.stack(batch, dim=0).to(use_device)
            emb = model(X_dino)
            feats_list.append(emb.detach().cpu().numpy())

    feats = np.concatenate(feats_list, axis=0) if feats_list else np.zeros((0, 1), dtype=np.float32)
    return feats, types_list, labels_list


def global_participation_ratio(Z):
    Z = Z - Z.mean(dim=0, keepdim=True)
    cov = Z.T @ Z / Z.shape[0]
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.clamp(eigvals, min=1e-12)
    pr = (eigvals.sum() ** 2) / (eigvals.pow(2).sum())
    return pr.item()


def global_isotropy(Z):
    Z = Z - Z.mean(dim=0, keepdim=True)
    cov = Z.T @ Z / Z.shape[0]
    eigvals = torch.linalg.eigvalsh(cov)
    return (eigvals.min() / eigvals.max()).item()


def local_participation_ratio(Z, k=20):
    from sklearn.neighbors import NearestNeighbors
    Z_np = Z.detach().cpu().numpy()
    n_neighbors = min(k, Z_np.shape[0] - 1)
    if n_neighbors < 1:
        return float("nan")
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(Z_np)
    indices = nbrs.kneighbors(return_distance=False)
    prs = []
    for idx in indices:
        local = Z[idx]
        local = local - local.mean(dim=0, keepdim=True)
        cov = local.T @ local / local.shape[0]
        eigvals = torch.linalg.eigvalsh(cov)
        eigvals = torch.clamp(eigvals, min=1e-12)
        pr = (eigvals.sum() ** 2) / (eigvals.pow(2).sum())
        prs.append(pr.item())
    return sum(prs) / len(prs)


def local_isotropy(Z, k=20):
    from sklearn.neighbors import NearestNeighbors

    Z_np = Z.detach().cpu().numpy()
    n_neighbors = min(k, Z_np.shape[0] - 1)
    if n_neighbors < 1:
        return float("nan")
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(Z_np)
    indices = nbrs.kneighbors(return_distance=False)
    ratios = []
    for idx in indices:
        local = Z[idx]
        local = local - local.mean(dim=0, keepdim=True)
        cov = local.T @ local / local.shape[0]
        eigvals = torch.linalg.eigvalsh(cov)
        eigvals = torch.clamp(eigvals, min=1e-12)
        ratios.append((eigvals.min() / eigvals.max()).item())
    return sum(ratios) / len(ratios)


def _representation_output(encoder, inp):
    if hasattr(encoder, "produce_feature"):
        z = encoder.produce_feature(inp)
    else:
        z = encoder(inp)
    z = _unwrap_logits(z)
    return z.reshape(-1)


def jacobian_effective_rank(encoder, x, n_dirs=16, max_samples=8, eps=1e-12, seed=0):
    """
    Estimate representation Jacobian effective rank from random input directions.

    The metric is computed on at most ``max_samples`` inputs because each sample
    needs ``n_dirs`` JVPs through the encoder.
    """
    if encoder is None or x is None:
        return None
    if not torch.is_tensor(x) or x.ndim < 2 or x.shape[0] == 0:
        return None

    try:
        was_training = bool(getattr(encoder, "training", False))
        encoder.eval()
        x_work = x.detach()
        sample_count = min(int(max_samples), int(x_work.shape[0]))
        if sample_count <= 0:
            return None

        jer_values = []
        devices = []
        if x_work.device.type == "cuda":
            devices = [x_work.device.index if x_work.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices, enabled=seed is not None):
            if seed is not None:
                torch.manual_seed(int(seed))
            for i in range(sample_count):
                xi = x_work[i : i + 1].detach().requires_grad_(True)
                input_dim = int(xi.numel())
                n_eff = min(int(n_dirs), input_dim)
                if n_eff <= 0:
                    continue

                random_dirs = torch.randn(input_dim, n_eff, device=xi.device, dtype=xi.dtype)
                q, _ = torch.linalg.qr(random_dirs, mode="reduced")
                directions = q.T.reshape(n_eff, *xi.shape)

                def f(inp):
                    return _representation_output(encoder, inp)

                jvps = []
                for v in directions:
                    _, jvp = torch.autograd.functional.jvp(f, xi, v, create_graph=False, strict=False)
                    jvps.append(jvp.reshape(-1))
                if not jvps:
                    continue

                j_proj = torch.stack(jvps, dim=0)
                svals = torch.linalg.svdvals(j_proj)
                denom = svals.pow(2).sum()
                if torch.isfinite(denom) and denom.item() > 0:
                    jer_values.append(((svals.sum() ** 2) / (denom + eps)).detach())

        if was_training:
            encoder.train()
        if not jer_values:
            return None
        return _safe_json_float(torch.stack(jer_values).mean().item())
    except Exception:
        try:
            if "was_training" in locals() and was_training:
                encoder.train()
        except Exception:
            pass
        return None


def euclidean_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    sq = np.sum(x * x, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (x @ x.T), 0.0)
    return np.sqrt(dist2)


def cosine_matrix(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    x_norm = x / norms
    cos = x_norm @ x_norm.T
    return np.clip(cos, -1.0, 1.0)


def _upper_triangle_stats(square_matrix):
    if square_matrix.ndim != 2 or square_matrix.shape[0] < 2:
        return None, None
    upper = square_matrix[np.triu_indices(square_matrix.shape[0], k=1)]
    if upper.size == 0:
        return None, None
    return _safe_json_float(np.mean(upper)), _safe_json_float(np.min(upper))


def _safe_json_float(value):
    try:
        value = float(value)
    except Exception:
        return None
    return value if np.isfinite(value) else None


def _nearest_neighbor_indices(arr: np.ndarray, *, n_neighbors: int = 10, chunk_size: int = 512) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    n = int(arr.shape[0])
    if n <= 1:
        return np.zeros((n, 0), dtype=np.int64)
    k = max(1, min(int(n_neighbors), n - 1))
    chunk_size = max(1, int(chunk_size))
    sq = np.sum(arr * arr, axis=1)
    out = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        d2 = np.maximum(sq[start:stop, None] + sq[None, :] - 2.0 * (arr[start:stop] @ arr.T), 0.0)
        d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
        nearest = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        nearest_d2 = np.take_along_axis(d2, nearest, axis=1)
        order = np.argsort(nearest_d2, axis=1)
        out[start:stop] = np.take_along_axis(nearest, order, axis=1)
    return out


def _neighborhood_purity_metrics(arr: np.ndarray, labels: np.ndarray, *, k: int = 10) -> dict:
    arr = np.asarray(arr, dtype=np.float64)
    labels = np.asarray(labels)
    metric_key = f"neighborhood_purity_k{int(k)}"
    by_class_key = f"{metric_key}_by_class"
    if arr.ndim != 2 or arr.shape[0] < 2 or labels.size != arr.shape[0]:
        return {metric_key: None, by_class_key: {}}
    nn_idx = _nearest_neighbor_indices(arr, n_neighbors=int(k))
    if nn_idx.size == 0:
        return {metric_key: None, by_class_key: {}}
    purity = (labels[nn_idx] == labels[:, None]).mean(axis=1)
    by_class = {}
    for lbl in sorted({int(v) for v in labels.tolist()}):
        cls_vals = purity[labels == lbl]
        if cls_vals.size:
            by_class[str(lbl)] = _safe_json_float(np.mean(cls_vals))
    return {
        metric_key: _safe_json_float(np.mean(purity)),
        by_class_key: by_class,
    }


# Intra/inter-class learned representation metrics


def _class_geometry_metrics(arr, labels, normalize=False):
    arr = np.asarray(arr, dtype=np.float64)
    labels = np.asarray(labels)
    if arr.ndim != 2 or arr.shape[0] == 0 or labels.size == 0:
        return {
            "intrinsic_dimension_twonn": None,
            "inter_centroid_distance": None,  # backward-compatible alias for euclidean mean
            "min_centroid_distance": None,  # backward-compatible alias for euclidean min
            "inter_centroid_euclidean_mean": None,
            "inter_centroid_euclidean_min": None,
            "inter_centroid_angular_deg_mean": None,
            "inter_centroid_angular_deg_min": None,
            "within_class_spread": None,
            "within_class_spread_macro": None,
            "within_class_spread_by_class": {},
            "neighborhood_purity_k10": None,
            "neighborhood_purity_k10_by_class": {},
            "separation_ratio": None,
        }
    work = arr.copy()
    if normalize:
        norms = np.linalg.norm(work, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        work = work / norms
    intrinsic_dimension_twonn = _safe_json_float(twonn_intrinsic_dimension(work))
    unique_labels = sorted({int(v) for v in labels.tolist()})
    if len(unique_labels) < 2:
        return {
            "intrinsic_dimension_twonn": intrinsic_dimension_twonn,
            "inter_centroid_distance": None,
            "min_centroid_distance": None,
            "inter_centroid_euclidean_mean": None,
            "inter_centroid_euclidean_min": None,
            "inter_centroid_angular_deg_mean": None,
            "inter_centroid_angular_deg_min": None,
            "within_class_spread": None,
            "within_class_spread_macro": None,
            "within_class_spread_by_class": {},
            "neighborhood_purity_k10": None,
            "neighborhood_purity_k10_by_class": {},
            "separation_ratio": None,
        }
    purity_payload = _neighborhood_purity_metrics(work, labels, k=10)
    centroids = []
    spreads = []
    spreads_by_class = {}
    for lbl in unique_labels:
        cls = work[labels == lbl]
        if cls.shape[0] == 0:
            continue
        centroid = cls.mean(axis=0)
        centroids.append(centroid)
        cls_spread = float(np.linalg.norm(cls - centroid, axis=1).mean())
        spreads.append(cls_spread)
        spreads_by_class[str(lbl)] = _safe_json_float(cls_spread)
    if len(centroids) < 2:
        mean_spread = _safe_json_float(np.mean(spreads)) if spreads else None
        return {
            "intrinsic_dimension_twonn": intrinsic_dimension_twonn,
            "inter_centroid_distance": None,
            "min_centroid_distance": None,
            "inter_centroid_euclidean_mean": None,
            "inter_centroid_euclidean_min": None,
            "inter_centroid_angular_deg_mean": None,
            "inter_centroid_angular_deg_min": None,
            "within_class_spread": mean_spread,
            "within_class_spread_macro": mean_spread,
            "within_class_spread_by_class": spreads_by_class,
            **purity_payload,
            "separation_ratio": None,
        }
    centroids = np.asarray(centroids, dtype=np.float64)
    centroid_dist_eu = euclidean_matrix(centroids)
    mean_inter, min_inter = _upper_triangle_stats(centroid_dist_eu)
    centroid_cos = cosine_matrix(centroids)
    centroid_ang = np.degrees(np.arccos(centroid_cos))
    mean_ang, min_ang = _upper_triangle_stats(centroid_ang)
    mean_spread = _safe_json_float(np.mean(spreads)) if spreads else None
    separation_ratio = None
    if mean_inter is not None and mean_spread is not None and mean_spread > 0:
        separation_ratio = _safe_json_float(mean_inter / mean_spread)
    return {
        "intrinsic_dimension_twonn": intrinsic_dimension_twonn,
        "inter_centroid_distance": mean_inter,
        "min_centroid_distance": min_inter,
        "inter_centroid_euclidean_mean": mean_inter,
        "inter_centroid_euclidean_min": min_inter,
        "inter_centroid_angular_deg_mean": mean_ang,
        "inter_centroid_angular_deg_min": min_ang,
        "within_class_spread": mean_spread,
        "within_class_spread_macro": mean_spread,
        "within_class_spread_by_class": spreads_by_class,
        **purity_payload,
        "separation_ratio": separation_ratio,
    }


def _coverage_metrics(arr, labels):
    arr = np.asarray(arr, dtype=np.float64)
    labels = np.asarray(labels)
    if arr.ndim != 2 or arr.shape[0] == 0 or labels.size == 0:
        return {
            "coverage": None,
            "coverage_macro": None,
            "coverage_by_class": {},
        }
    unique_labels = sorted({int(v) for v in labels.tolist()})
    cov_by_class = {}
    coverages = []
    for lbl in unique_labels:
        cls = arr[labels == lbl]
        if cls.shape[0] == 0:
            continue
        centroid = cls.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(cls - centroid, axis=1)
        cov = _safe_json_float(np.mean(dists))
        cov_by_class[str(lbl)] = cov
        if cov is not None:
            coverages.append(cov)
    mean_cov = _safe_json_float(np.mean(coverages)) if coverages else None
    return {
        "coverage": mean_cov,
        "coverage_macro": mean_cov,
        "coverage_by_class": cov_by_class,
    }


def _dino_geometry_metrics(arr, labels):
    arr = np.asarray(arr, dtype=np.float64)
    labels = np.asarray(labels)
    if arr.ndim != 2 or arr.shape[0] == 0 or labels.size == 0:
        return {
            "global_participation_ratio": None,
            "global_isotropy": None,
            "local_isotropy": None,
            "local_participation_ratio": None,
            "coverage": None,
            "coverage_macro": None,
            "coverage_by_class": {},
            "neighborhood_purity_k10": None,
            "neighborhood_purity_k10_by_class": {},
            "intrinsic_dimension": None,
            "local_intrinsic_dimension": None,
            "intrinsic_dimension_twonn": None,
        }
    ten = torch.as_tensor(arr, dtype=torch.float32)
    cov = _coverage_metrics(arr, labels)
    purity_payload = _neighborhood_purity_metrics(arr, labels, k=10)
    return {
        "global_participation_ratio": _safe_json_float(global_participation_ratio(ten)),
        "global_isotropy": _safe_json_float(global_isotropy(ten)),
        "local_isotropy": _safe_json_float(local_isotropy(ten, k=20)),
        "local_participation_ratio": _safe_json_float(local_participation_ratio(ten, k=20)),
        "coverage": cov["coverage"],
        "coverage_macro": cov["coverage_macro"],
        "coverage_by_class": cov["coverage_by_class"],
        **purity_payload,
        "intrinsic_dimension": _safe_json_float(global_participation_ratio(ten)),
        "local_intrinsic_dimension": _safe_json_float(local_participation_ratio(ten, k=20)),
        "intrinsic_dimension_twonn": _safe_json_float(twonn_intrinsic_dimension(arr)),
    }


# Circuit and classifier metrics


def _extract_classifier_linear(model):
    if model is None:
        return None
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, torch.nn.Linear):
        return classifier
    if isinstance(classifier, torch.nn.Sequential):
        for layer in reversed(classifier):
            if isinstance(layer, torch.nn.Linear):
                return layer
    return None


# --- Circuit analysis (stubs; implement later) --------------------------------


def gated_pattern_count(model=None, **kwargs) -> Optional[float]:
    """
    Count of distinct gated activation patterns (or analogous circuit statistic).

    TODO: implement later — wire to actual circuit / gate analysis once the
    extraction pipeline exists. Intended for geometric JSON and dashboard tables.
    """
    return None


def weight_entropy_metric(model=None, **kwargs) -> Optional[float]:
    """
    Entropy over weight or gate statistics summarizing circuit complexity.

    TODO: implement later — define distribution (e.g. per-layer gates, weight bins)
    and compute Shannon entropy (or agreed variant).
    """
    return None


def circuit_analysis_metrics(model=None, **kwargs) -> dict[str, Optional[float]]:
    """Bundle circuit metrics for serialization; stubs return None until implemented."""
    return {
        "gated_pattern_count": gated_pattern_count(model, **kwargs),
        "weight_entropy": weight_entropy_metric(model, **kwargs),
    }


def _classifier_weight_metrics(model):
    default_payload = {
        "prototype_euclidean_mean": None,
        "prototype_euclidean_min": None,
        "prototype_angular_deg_mean": None,
        "prototype_angular_deg_min": None,
        "weight_norms_by_logit": {},
        "weight_norm_mean": None,
        "weight_norm_std": None,
        "weight_norm_cv": None,
        "condition_number": None,
    }
    layer = _extract_classifier_linear(model)
    if layer is None or not hasattr(layer, "weight"):
        return default_payload

    weight = layer.weight.detach().cpu().to(torch.float64)
    if weight.ndim != 2 or weight.shape[0] < 1:
        return default_payload
    w_np = weight.numpy()

    norms = np.linalg.norm(w_np, axis=1)
    norms_safe = [_safe_json_float(v) for v in norms.tolist()]
    norm_map = {str(i): norms_safe[i] for i in range(len(norms_safe))}
    norm_mean = _safe_json_float(np.mean(norms))
    norm_std = _safe_json_float(np.std(norms))
    norm_cv = None
    if norm_mean is not None and norm_mean > 0 and norm_std is not None:
        norm_cv = _safe_json_float(norm_std / norm_mean)

    proto_eu_mean = None
    proto_eu_min = None
    proto_ang_mean = None
    proto_ang_min = None
    if w_np.shape[0] >= 2:
        dist_eu = euclidean_matrix(w_np)
        proto_eu_mean, proto_eu_min = _upper_triangle_stats(dist_eu)
        cos = cosine_matrix(w_np)
        ang_deg = np.degrees(np.arccos(cos))
        proto_ang_mean, proto_ang_min = _upper_triangle_stats(ang_deg)

    try:
        svals = torch.linalg.svdvals(weight)
        smax = float(torch.max(svals).item())
        smin = float(torch.min(svals).item())
        if smin <= 1e-12:
            cond = None
        else:
            cond = _safe_json_float(smax / smin)
    except Exception:
        cond = None

    return {
        "prototype_euclidean_mean": proto_eu_mean,
        "prototype_euclidean_min": proto_eu_min,
        "prototype_angular_deg_mean": proto_ang_mean,
        "prototype_angular_deg_min": proto_ang_min,
        "weight_norms_by_logit": norm_map,
        "weight_norm_mean": norm_mean,
        "weight_norm_std": norm_std,
        "weight_norm_cv": norm_cv,
        "condition_number": cond,
    }


# Public learned metric bundle


def compute_metrics_dict(
    feats,
    logits,
    types,
    display_labels,
    model=None,
    *,
    dino_feats=None,
    dino_types=None,
    dino_labels=None,
    jacobian_inputs=None,
    jacobian_n_dirs=16,
    jacobian_max_samples=8,
    jacobian_seed=0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pen = torch.as_tensor(feats, dtype=torch.float32, device=device)
    log = torch.as_tensor(logits, dtype=torch.float32, device=device)
    types_arr = np.asarray(types)
    labels_arr = np.asarray(display_labels, dtype=np.int64)
    known_mask = types_arr == "known"
    pen_geom = _class_geometry_metrics(feats[known_mask], labels_arr[known_mask], normalize=True)
    log_geom = _class_geometry_metrics(logits[known_mask], labels_arr[known_mask], normalize=False)
    classifier_geom = _classifier_weight_metrics(model)
    dino_geom = None
    dino_pen_geom = None
    if dino_feats is not None and dino_labels is not None:
        dino_labels_arr = np.asarray(dino_labels, dtype=np.int64)
        dino_types_arr = np.asarray(dino_types) if dino_types is not None else None
        dino_known_mask = np.ones(len(dino_labels_arr), dtype=bool)
        if dino_types_arr is not None and len(dino_types_arr) == len(dino_labels_arr):
            dino_known_mask = dino_types_arr == "known"
        dino_geom = _dino_geometry_metrics(dino_feats[dino_known_mask], dino_labels_arr[dino_known_mask])
        pen_purity = pen_geom.get("neighborhood_purity_k10")
        dino_purity = dino_geom.get("neighborhood_purity_k10") if isinstance(dino_geom, dict) else None
        pen_geom["neighborhood_purity_gain_over_dino_k10"] = _safe_json_float(
            (pen_purity - dino_purity)
            if pen_purity is not None and dino_purity is not None
            else None
        )
        dino_pen_geom = {
            "neighborhood_purity_gain_k10": pen_geom.get("neighborhood_purity_gain_over_dino_k10"),
            "coverage_over_penultimate_spread": _safe_json_float(
                (dino_geom.get("coverage") / pen_geom.get("within_class_spread"))
                if dino_geom and dino_geom.get("coverage") is not None and pen_geom.get("within_class_spread") not in (None, 0)
                else None
            ),
            "global_isotropy_ratio": _safe_json_float(
                (dino_geom.get("global_isotropy") / pen_geom.get("global_isotropy"))
                if dino_geom and dino_geom.get("global_isotropy") is not None and pen_geom.get("global_isotropy") not in (None, 0)
                else None
            ),
            "local_isotropy_ratio": _safe_json_float(
                (dino_geom.get("local_isotropy") / pen_geom.get("global_isotropy"))
                if dino_geom and dino_geom.get("local_isotropy") is not None and pen_geom.get("global_isotropy") not in (None, 0)
                else None
            ),
            "intrinsic_dimension_ratio": _safe_json_float(
                (dino_geom.get("intrinsic_dimension") / pen_geom.get("global_participation_ratio"))
                if dino_geom and dino_geom.get("intrinsic_dimension") is not None and pen_geom.get("global_participation_ratio") not in (None, 0)
                else None
            ),
            "local_intrinsic_dimension_ratio": _safe_json_float(
                (dino_geom.get("local_intrinsic_dimension") / pen_geom.get("local_participation_ratio"))
                if dino_geom and dino_geom.get("local_intrinsic_dimension") is not None and pen_geom.get("local_participation_ratio") not in (None, 0)
                else None
            ),
        }
    return {
        "penultimate": {
            "global_participation_ratio": _safe_json_float(global_participation_ratio(pen)),
            "global_isotropy": _safe_json_float(global_isotropy(pen)),
            "local_participation_ratio": _safe_json_float(local_participation_ratio(pen, k=20)),
            "jacobian_effective_rank": jacobian_effective_rank(
                model,
                jacobian_inputs,
                n_dirs=jacobian_n_dirs,
                max_samples=jacobian_max_samples,
                seed=jacobian_seed,
            ),
            **pen_geom,
        },
        "logits": {
            "global_participation_ratio": _safe_json_float(global_participation_ratio(log)),
            "global_isotropy": _safe_json_float(global_isotropy(log)),
            "local_participation_ratio": _safe_json_float(local_participation_ratio(log, k=20)),
            **log_geom,
        },
        **({"dino": dino_geom} if dino_geom is not None else {}),
        **({"dino_penultimate": dino_pen_geom} if dino_pen_geom is not None else {}),
        "classifier": classifier_geom,
        "circuit": circuit_analysis_metrics(model),
    }


# --- Display tables (Model Bank): full geometry breakdown -----------------------------

LATENT_SPACE_METRIC_ROWS: tuple[tuple[str, str], ...] = (
    ("global_participation_ratio", "Global participation ratio"),
    ("global_isotropy", "Global isotropy"),
    ("local_participation_ratio", "Local participation ratio"),
    ("intrinsic_dimension_twonn", "Intrinsic dimension (TwoNN)"),
    ("jacobian_effective_rank", "Jacobian effective rank"),
    ("inter_centroid_euclidean_mean", "Inter-centroid Euclidean mean"),
    ("inter_centroid_euclidean_min", "Inter-centroid Euclidean min"),
    ("inter_centroid_angular_deg_mean", "Inter-centroid angular mean"),
    ("inter_centroid_angular_deg_min", "Inter-centroid angular min"),
    ("inter_centroid_distance", "Inter-centroid distance"),
    ("min_centroid_distance", "Min centroid distance"),
    ("within_class_spread", "Global intra-class spread"),
    ("within_class_spread_macro", "Global intra-class spread macro"),
    ("within_class_spread_by_class", "Global intra-class spread by class"),
    ("neighborhood_purity_k10", "Neighborhood purity (k=10)"),
    ("neighborhood_purity_gain_over_dino_k10", "Purity gain vs input DINO (k=10)"),
    ("separation_ratio", "Separation ratio"),
)

CLASSIFIER_SCALAR_ROWS: tuple[tuple[str, str], ...] = (
    ("prototype_euclidean_mean", "Prototype Euclidean mean"),
    ("prototype_euclidean_min", "Prototype Euclidean min"),
    ("prototype_angular_deg_mean", "Prototype angular mean"),
    ("prototype_angular_deg_min", "Prototype angular min"),
    ("weight_norm_mean", "Weight norm mean"),
    ("weight_norm_std", "Weight norm std"),
    ("weight_norm_cv", "Weight norm CV"),
    ("condition_number", "Condition number"),
)

DINO_METRIC_ROWS: tuple[tuple[str, str], ...] = (
    ("global_isotropy", "Global isotropy"),
    ("local_isotropy", "Local isotropy"),
    ("local_participation_ratio", "Local participation ratio"),
    ("coverage", "Coverage"),
    ("neighborhood_purity_k10", "Neighborhood purity (k=10)"),
    ("intrinsic_dimension", "Intrinsic dimension"),
    ("local_intrinsic_dimension", "Local intrinsic dimension"),
    ("intrinsic_dimension_twonn", "Intrinsic dimension (TwoNN)"),
)

DINO_PENULTIMATE_RATIO_ROWS: tuple[tuple[str, str], ...] = (
    ("neighborhood_purity_gain_k10", "Penultimate purity gain vs DINO (k=10)"),
    ("coverage_over_penultimate_spread", "Coverage / penultimate spread"),
    ("global_isotropy_ratio", "Global isotropy ratio"),
    ("local_isotropy_ratio", "Local isotropy ratio"),
    ("intrinsic_dimension_ratio", "Intrinsic dimension ratio"),
    ("local_intrinsic_dimension_ratio", "Local intrinsic dimension ratio"),
)


def format_geometry_scalar(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, dict):
        try:
            return json.dumps(value, sort_keys=True)
        except TypeError:
            return str(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not np.isfinite(v):
            return "—"
        return f"{v:.6g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def latent_space_table_rows(payload: Optional[dict]) -> list[tuple[str, str]]:
    """(metric label, formatted value) for penultimate or logits sub-dict."""
    if not isinstance(payload, dict):
        return []
    out: list[tuple[str, str]] = []
    for key, label in LATENT_SPACE_METRIC_ROWS:
        if key not in payload:
            continue
        out.append((label, format_geometry_scalar(payload[key])))
    return out


def classifier_table_rows(payload: Optional[dict]) -> list[tuple[str, str]]:
    """Scalar classifier metrics plus one row per logit index in weight_norms_by_logit."""
    if not isinstance(payload, dict):
        return []
    out: list[tuple[str, str]] = []
    for key, label in CLASSIFIER_SCALAR_ROWS:
        if key not in payload:
            continue
        out.append((label, format_geometry_scalar(payload[key])))
    wmap = payload.get("weight_norms_by_logit")
    if isinstance(wmap, dict) and wmap:
        for idx in sorted(wmap.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            out.append((f"Weight L2 norm (logit {idx})", format_geometry_scalar(wmap[idx])))
    return out


def geometry_metrics_wide_frame(metrics_by_seed: dict[int, Optional[dict]], space_key: str):
    """
    Build a wide table: Metric column + one column per seed for penultimate or logits space.
    metrics_by_seed values are full geometric metric payloads (or None if missing).
    """
    try:
        import pandas as pd
    except ImportError:
        return None

    seeds = sorted(metrics_by_seed.keys())
    space_rows = {
        "penultimate": LATENT_SPACE_METRIC_ROWS,
        "logits": LATENT_SPACE_METRIC_ROWS,
        "dino": DINO_METRIC_ROWS,
        "dino_penultimate": DINO_PENULTIMATE_RATIO_ROWS,
    }.get(space_key, LATENT_SPACE_METRIC_ROWS)

    rows_out: list[dict[str, Any]] = []
    for key, label in space_rows:
        row: dict[str, Any] = {"Metric": label}
        any_seed = False
        for s in seeds:
            m = metrics_by_seed.get(s)
            sub = (m or {}).get(space_key) if isinstance(m, dict) else None
            if isinstance(sub, dict) and key in sub:
                any_seed = True
                row[str(s)] = format_geometry_scalar(sub.get(key))
            else:
                row[str(s)] = "—"
        if any_seed:
            rows_out.append(row)
    if not rows_out:
        return None
    return pd.DataFrame(rows_out)


def classifier_geometry_wide_frame(metrics_by_seed: dict[int, Optional[dict]]):
    """Wide table for classifier geometry: scalars + per-logit norms."""
    try:
        import pandas as pd
    except ImportError:
        return None

    seeds = sorted(metrics_by_seed.keys())
    rows_out: list[dict[str, Any]] = []

    for key, label in CLASSIFIER_SCALAR_ROWS:
        row = {"Metric": label}
        any_seed = False
        for s in seeds:
            m = metrics_by_seed.get(s)
            sub = (m or {}).get("classifier") if isinstance(m, dict) else None
            if isinstance(sub, dict) and key in sub:
                any_seed = True
                row[str(s)] = format_geometry_scalar(sub.get(key))
            else:
                row[str(s)] = "—"
        if any_seed:
            rows_out.append(row)

    idx_keys: set[str] = set()
    for s in seeds:
        m = metrics_by_seed.get(s)
        sub = (m or {}).get("classifier") if isinstance(m, dict) else None
        wm = sub.get("weight_norms_by_logit") if isinstance(sub, dict) else None
        if isinstance(wm, dict):
            idx_keys.update(wm.keys())
    for idx in sorted(idx_keys, key=lambda x: int(x) if str(x).isdigit() else str(x)):
        row = {"Metric": f"Weight L2 norm (logit {idx})"}
        for s in seeds:
            m = metrics_by_seed.get(s)
            sub = (m or {}).get("classifier") if isinstance(m, dict) else None
            wm = sub.get("weight_norms_by_logit") if isinstance(sub, dict) else None
            if isinstance(wm, dict) and idx in wm:
                row[str(s)] = format_geometry_scalar(wm[idx])
            else:
                row[str(s)] = "—"
        rows_out.append(row)

    if not rows_out:
        return None
    return pd.DataFrame(rows_out)


def flatten_saved_geometry_metrics_for_row(metrics_payload: Optional[dict]) -> dict[str, Any]:
    """
    One flat dict per run/seed row for analytics tables: penultimate__*, logits__*,
    classifier__*, circuit__*. Values are raw JSON-serializable scalars or nested dicts
    (e.g. within_class_spread_by_class); use format_geometry_scalar at display time if needed.
    """
    out: dict[str, Any] = {}
    if not isinstance(metrics_payload, dict):
        return out
    for space_key, prefix in (("penultimate", "penultimate"), ("logits", "logits")):
        sub = metrics_payload.get(space_key)
        if not isinstance(sub, dict):
            continue
        for key, _label in LATENT_SPACE_METRIC_ROWS:
            if key in sub:
                out[f"{prefix}__{key}"] = sub.get(key)
    cls_sub = metrics_payload.get("classifier")
    if isinstance(cls_sub, dict):
        for key, _label in CLASSIFIER_SCALAR_ROWS:
            if key in cls_sub:
                out[f"classifier__{key}"] = cls_sub.get(key)
        wmap = cls_sub.get("weight_norms_by_logit")
        if isinstance(wmap, dict) and wmap:
            out["classifier__weight_norms_by_logit"] = wmap
    stub_circ = circuit_analysis_metrics(None)
    circ_raw = metrics_payload.get("circuit")
    if isinstance(circ_raw, dict):
        out["circuit__gated_pattern_count"] = circ_raw.get("gated_pattern_count", stub_circ.get("gated_pattern_count"))
        out["circuit__weight_entropy"] = circ_raw.get("weight_entropy", stub_circ.get("weight_entropy"))
    else:
        out["circuit__gated_pattern_count"] = stub_circ.get("gated_pattern_count")
        out["circuit__weight_entropy"] = stub_circ.get("weight_entropy")
    dino_sub = metrics_payload.get("dino")
    if isinstance(dino_sub, dict):
        for key, _label in DINO_METRIC_ROWS:
            if key in dino_sub:
                out[f"dino__{key}"] = dino_sub.get(key)
        if "coverage_by_class" in dino_sub:
            out["dino__coverage_by_class"] = dino_sub.get("coverage_by_class")
    dino_pen = metrics_payload.get("dino_penultimate")
    if isinstance(dino_pen, dict):
        for key, _label in DINO_PENULTIMATE_RATIO_ROWS:
            if key in dino_pen:
                out[f"dino_penultimate__{key}"] = dino_pen.get(key)
    return out


def metrics_payload_complete(metrics_dict):
    required_space_common = {
        "global_participation_ratio",
        "global_isotropy",
        "local_participation_ratio",
        "inter_centroid_distance",
        "min_centroid_distance",
        "inter_centroid_euclidean_mean",
        "inter_centroid_euclidean_min",
        "inter_centroid_angular_deg_mean",
        "inter_centroid_angular_deg_min",
        "within_class_spread",
        "within_class_spread_macro",
        "within_class_spread_by_class",
        "intrinsic_dimension_twonn",
        "neighborhood_purity_k10",
        "separation_ratio",
    }
    required_penultimate = set(required_space_common)
    required_penultimate.add("neighborhood_purity_gain_over_dino_k10")
    required_classifier = {
        "prototype_euclidean_mean",
        "prototype_euclidean_min",
        "prototype_angular_deg_mean",
        "prototype_angular_deg_min",
        "weight_norms_by_logit",
        "weight_norm_mean",
        "weight_norm_std",
        "weight_norm_cv",
        "condition_number",
    }
    if not isinstance(metrics_dict, dict):
        return False
    for space_name, required_space in (("penultimate", required_penultimate), ("logits", required_space_common)):
        space_payload = metrics_dict.get(space_name)
        if not isinstance(space_payload, dict):
            return False
        if not required_space.issubset(space_payload.keys()):
            return False
    cls_payload = metrics_dict.get("classifier")
    if not isinstance(cls_payload, dict):
        return False
    if not required_classifier.issubset(cls_payload.keys()):
        return False
    return True


