from __future__ import annotations

import numpy as np


def twonn_intrinsic_dimension(embeddings: np.ndarray) -> float | None:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or int(embeddings.shape[0]) < 3:
        return None
    distances = _nearest_neighbor_distances(embeddings, n_neighbors=2)
    if distances.shape[1] < 2:
        return None
    r1 = distances[:, 0].astype(np.float64, copy=False)
    r2 = distances[:, 1].astype(np.float64, copy=False)
    valid = np.isfinite(r1) & np.isfinite(r2) & (r1 > 1e-12) & (r2 > r1)
    if int(valid.sum()) < 2:
        return None
    x = np.log(r2[valid] / r1[valid])
    x = x[np.isfinite(x) & (x > 0.0)]
    n = int(x.size)
    if n < 2:
        return None
    x = np.sort(x)
    ranks = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / float(n)
    y = -np.log(np.maximum(1.0 - ranks, 1e-12))
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return None
    return float(np.dot(x, y) / denom)


def _nearest_neighbor_distances(embeddings: np.ndarray, *, n_neighbors: int, chunk_size: int = 512) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = int(embeddings.shape[0])
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float32)
    k = max(1, min(int(n_neighbors), n - 1))
    try:
        from sklearn.neighbors import NearestNeighbors

        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
        nn.fit(embeddings)
        distances, _indices = nn.kneighbors(embeddings, return_distance=True)
        return distances[:, 1 : k + 1].astype(np.float32, copy=False)
    except Exception:
        pass

    chunk_size = max(1, int(chunk_size))
    emb_sq = np.sum(embeddings * embeddings, axis=1)
    out = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        chunk = embeddings[start:stop]
        d2 = np.maximum(emb_sq[start:stop, None] + emb_sq[None, :] - 2.0 * (chunk @ embeddings.T), 0.0)
        d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
        nearest = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        nearest_d2 = np.take_along_axis(d2, nearest, axis=1)
        out[start:stop] = np.sqrt(np.sort(nearest_d2, axis=1)).astype(np.float32, copy=False)
    return out
