"""Combined geometry metric computation entrypoints."""

from __future__ import annotations

from geometric import learned_metrics as _geometry


def compute_metrics_dict(*args, **kwargs):
    return _geometry.compute_metrics_dict(*args, **kwargs)


def metrics_payload_complete(metrics_dict):
    return _geometry.metrics_payload_complete(metrics_dict)
