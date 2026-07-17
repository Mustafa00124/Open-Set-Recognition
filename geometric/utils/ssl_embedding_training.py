from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int | None = None, out_dim: int = 128):
        super().__init__()
        hidden = int(hidden_dim or in_dim)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, int(out_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def infer_feature_dim(model: nn.Module, *, channels: int, size: int, device: torch.device) -> int:
    was_training = bool(getattr(model, "training", False))
    model.eval()
    with torch.inference_mode():
        x = torch.zeros(2, int(channels), int(size), int(size), device=device)
        feat = model.produce_feature(x)
    if was_training:
        model.train()
    return int(feat.reshape(feat.size(0), -1).shape[1])


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z1.size(0) != z2.size(0):
        raise ValueError("Contrastive positive views must have the same batch size.")
    n = int(z1.size(0))
    if n < 2:
        return z1.new_tensor(0.0, requires_grad=True)

    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = (z @ z.T) / max(float(temperature), 1e-6)
    logits.fill_diagonal_(float("-inf"))
    targets = torch.arange(2 * n, device=z.device)
    targets = (targets + n) % (2 * n)
    return F.cross_entropy(logits, targets)


def _unpack_two_view_batch(batch: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("SSL training requires a paired positive-augmentation loader.")
    x1, x2 = batch[0], batch[1]
    if not torch.is_tensor(x1) or not torch.is_tensor(x2):
        raise ValueError("SSL training expected tensor positive views in the first two batch fields.")
    return x1.to(device, non_blocking=True), x2.to(device, non_blocking=True)


def train_contrastive_positive_embedding(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
    channels: int,
    size: int,
    epochs: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    temperature: float = 0.2,
    projection_dim: int = 128,
    validation_loader=None,
    eval_every: int = 5,
    patience: int = 10,
    min_delta: float = 1e-4,
    monitor: str = "neighborhood_purity_k10",
    eval_max_samples: int = 4096,
    eval_seed: int = 0,
    progress_file: str | None = None,
) -> list[dict[str, float]]:
    model.to(device)
    feature_dim = infer_feature_dim(model, channels=channels, size=size, device=device)
    projector = ProjectionHead(feature_dim, out_dim=int(projection_dim)).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(projector.parameters()),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    history: list[dict[str, float]] = []
    epochs = max(1, int(epochs))
    total_batches = max(1, len(loader))
    eval_every = max(0, int(eval_every))
    patience = max(0, int(patience))
    monitor = str(monitor or "neighborhood_purity_k10")
    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    stale_evals = 0
    stop_reason = None

    for epoch in range(epochs):
        model.train()
        projector.train()
        loss_sum = 0.0
        seen = 0
        for batch_idx, batch in enumerate(loader, start=1):
            x1, x2 = _unpack_two_view_batch(batch, device)
            if x1.size(0) < 2:
                continue
            h1 = model.produce_feature(x1).reshape(x1.size(0), -1)
            h2 = model.produce_feature(x2).reshape(x2.size(0), -1)
            loss = nt_xent_loss(projector(h1), projector(h2), temperature=temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = int(x1.size(0))
            loss_sum += float(loss.detach().item()) * bs
            seen += bs
            _write_ssl_progress(
                progress_file,
                epoch=epoch + 1,
                epochs=epochs,
                batch=batch_idx,
                batches=total_batches,
                loss=float(loss.detach().item()),
            )
        mean_loss = loss_sum / max(1, seen)
        row: dict[str, float | str | bool | None] = {"epoch": float(epoch + 1), "loss": float(mean_loss)}
        should_eval = validation_loader is not None and eval_every > 0 and (
            (epoch + 1) % eval_every == 0 or (epoch + 1) == epochs
        )
        if should_eval:
            quality = evaluate_representation_quality(
                model,
                validation_loader,
                device=device,
                max_samples=int(eval_max_samples),
                seed=int(eval_seed),
            )
            row.update({f"val_{key}": value for key, value in quality.items()})
            score = _monitor_score(quality, monitor)
            row["val_monitor"] = monitor
            row["val_monitor_score"] = score
            _write_ssl_progress(
                progress_file,
                epoch=epoch + 1,
                epochs=epochs,
                batch=total_batches,
                batches=total_batches,
                loss=float(mean_loss),
                monitor_score=score,
            )
            if score is not None and float(score) > best_score + float(min_delta):
                best_score = float(score)
                best_epoch = epoch + 1
                stale_evals = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale_evals += 1
            row["best_epoch"] = float(best_epoch)
            row["best_monitor_score"] = float(best_score) if np.isfinite(best_score) else None
            if patience > 0 and stale_evals >= patience:
                stop_reason = f"early_stop_no_{monitor}_improvement"
                row["stopped_early"] = True
                row["stop_reason"] = stop_reason
                history.append(row)  # type: ignore[arg-type]
                break
        history.append(row)  # type: ignore[arg-type]
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if history:
            history[-1]["restored_best_epoch"] = float(best_epoch)  # type: ignore[index]
            history[-1]["restored_best_monitor_score"] = float(best_score)  # type: ignore[index]
            if stop_reason is not None:
                history[-1]["stop_reason"] = stop_reason  # type: ignore[index]
    model.eval()
    return history


def evaluate_representation_quality(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
    max_samples: int = 4096,
    seed: int = 0,
) -> dict[str, float | None]:
    embeddings, labels = _collect_validation_embeddings(
        model,
        loader,
        device=device,
        max_samples=int(max_samples),
        seed=int(seed),
    )
    return representation_quality_metrics(embeddings, labels)


def _collect_validation_embeddings(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
    max_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    was_training = bool(getattr(model, "training", False))
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                continue
            x, y = batch[0], batch[1]
            if not torch.is_tensor(x):
                continue
            emb = model.produce_feature(x.to(device, non_blocking=True)).reshape(x.size(0), -1)
            feats.append(emb.detach().cpu().numpy().astype(np.float32, copy=False))
            if torch.is_tensor(y):
                labels.append(y.detach().cpu().numpy().astype(np.int64, copy=False))
            else:
                labels.append(np.asarray(y, dtype=np.int64))
    if was_training:
        model.train()
    if not feats:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    emb_arr = np.concatenate(feats, axis=0)
    label_arr = np.concatenate(labels, axis=0)
    if max_samples > 0 and int(emb_arr.shape[0]) > int(max_samples):
        idx = _stratified_sample_indices(label_arr, int(max_samples), int(seed))
        emb_arr = emb_arr[idx]
        label_arr = label_arr[idx]
    return emb_arr, label_arr


def _stratified_sample_indices(labels: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    max_samples = max(1, int(max_samples))
    unique = sorted({int(v) for v in labels.tolist()})
    rng = np.random.default_rng(int(seed))
    selected: list[np.ndarray] = []
    per_class = max(1, max_samples // max(1, len(unique)))
    leftovers: list[np.ndarray] = []
    for lbl in unique:
        idx = np.flatnonzero(labels == lbl)
        if idx.size <= per_class:
            selected.append(idx)
        else:
            chosen = rng.choice(idx, size=per_class, replace=False)
            selected.append(np.sort(chosen))
            leftovers.append(np.setdiff1d(idx, chosen, assume_unique=False))
    out = np.concatenate(selected) if selected else np.asarray([], dtype=np.int64)
    remaining = max_samples - int(out.size)
    if remaining > 0:
        pool = np.concatenate([x for x in leftovers if x.size]) if leftovers else np.asarray([], dtype=np.int64)
        if pool.size:
            out = np.concatenate([out, rng.choice(pool, size=min(remaining, pool.size), replace=False)])
    return np.sort(out.astype(np.int64, copy=False))


def representation_quality_metrics(embeddings: np.ndarray, labels: np.ndarray) -> dict[str, float | None]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if embeddings.ndim != 2 or embeddings.shape[0] < 3 or labels.size != embeddings.shape[0]:
        return {
            "neighborhood_purity_k10": None,
            "class_margin_k10": None,
            "feature_std_mean": None,
            "feature_participation_ratio": None,
        }
    k = min(10, int(embeddings.shape[0]) - 1)
    distances, indices = _nearest_neighbors_numpy(embeddings, n_neighbors=k)
    neighbor_labels = labels[indices]
    purity = (neighbor_labels == labels[:, None]).mean(axis=1)
    same = np.where(neighbor_labels == labels[:, None], distances, np.nan)
    other = np.where(neighbor_labels != labels[:, None], distances, np.nan)
    same_mean = _nan_row_mean_with_fallback(same, fallback=distances.mean(axis=1))
    other_mean = _nan_row_mean_with_fallback(other, fallback=distances.max(axis=1))
    margin = other_mean - same_mean
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    std_mean = float(np.std(centered, axis=0).mean())
    cov = (centered.T @ centered) / max(1, int(centered.shape[0]))
    try:
        eigvals = np.linalg.eigvalsh(cov.astype(np.float64, copy=False))
        eigvals = np.clip(eigvals, 1e-12, None)
        participation = float((eigvals.sum() ** 2) / np.sum(eigvals * eigvals))
    except Exception:
        participation = None
    return {
        "neighborhood_purity_k10": float(np.mean(purity)),
        "class_margin_k10": float(np.mean(margin)),
        "feature_std_mean": std_mean,
        "feature_participation_ratio": participation,
    }


def _nearest_neighbors_numpy(embeddings: np.ndarray, *, n_neighbors: int, chunk_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = int(embeddings.shape[0])
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float32), np.zeros((n, 0), dtype=np.int64)
    k = max(1, min(int(n_neighbors), n - 1))
    emb_sq = np.sum(embeddings * embeddings, axis=1)
    distances_out = np.empty((n, k), dtype=np.float32)
    indices_out = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, max(1, int(chunk_size))):
        stop = min(start + int(chunk_size), n)
        chunk = embeddings[start:stop]
        d2 = np.maximum(emb_sq[start:stop, None] + emb_sq[None, :] - 2.0 * (chunk @ embeddings.T), 0.0)
        d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
        kth = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        kth_dist = np.take_along_axis(d2, kth, axis=1)
        order = np.argsort(kth_dist, axis=1)
        nn_idx = np.take_along_axis(kth, order, axis=1)
        nn_d2 = np.take_along_axis(kth_dist, order, axis=1)
        distances_out[start:stop] = np.sqrt(nn_d2).astype(np.float32, copy=False)
        indices_out[start:stop] = nn_idx.astype(np.int64, copy=False)
    return distances_out, indices_out


def _nan_row_mean_with_fallback(values: np.ndarray, *, fallback: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    counts = valid.sum(axis=1)
    sums = np.where(valid, values, 0.0).sum(axis=1)
    out = sums / np.maximum(counts, 1)
    out[counts == 0] = fallback[counts == 0]
    return out


def _monitor_score(metrics: dict[str, float | None], monitor: str) -> float | None:
    value = metrics.get(str(monitor))
    if value is None:
        return None
    try:
        value_f = float(value)
    except Exception:
        return None
    return value_f if np.isfinite(value_f) else None


def _write_ssl_progress(
    progress_file: str | None,
    *,
    epoch: int,
    epochs: int,
    batch: int,
    batches: int,
    loss: float,
    monitor_score: float | None = None,
) -> None:
    if not progress_file:
        return
    try:
        import json
        from pathlib import Path

        path = Path(progress_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
                    "task": "diversity_custom_ssl_train",
                    "stage": "ssl_training",
                    "stage_label": "SSL contrastive training",
                    "epoch": int(epoch),
                    "epochs": int(epochs),
                    "batch": int(batch),
                    "batches": int(batches),
                    "loss": float(loss),
                    "current": int(epoch),
                    "total": int(epochs),
                }
        if monitor_score is not None:
            payload["monitor_score"] = float(monitor_score)
        path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
