"""DINO embedding geometry metrics."""

from __future__ import annotations

from geometric import learned_metrics as _geometry


load_dino_embedding_backend = _geometry.load_dino_embedding_backend
collect_dino_embeddings = _geometry.collect_dino_embeddings


def dino_geometry_metrics(arr, labels):
    return _geometry._dino_geometry_metrics(arr, labels)
