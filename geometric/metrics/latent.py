"""Latent-space geometry metrics."""

from __future__ import annotations

from geometric import learned_metrics as _geometry


global_participation_ratio = _geometry.global_participation_ratio
global_isotropy = _geometry.global_isotropy
local_participation_ratio = _geometry.local_participation_ratio
local_isotropy = _geometry.local_isotropy
jacobian_effective_rank = _geometry.jacobian_effective_rank
euclidean_matrix = _geometry.euclidean_matrix
cosine_matrix = _geometry.cosine_matrix


def class_geometry_metrics(arr, labels, normalize: bool = False):
    return _geometry._class_geometry_metrics(arr, labels, normalize=normalize)


def collect_embeddings(*args, **kwargs):
    return _geometry.collect_embeddings(*args, **kwargs)
