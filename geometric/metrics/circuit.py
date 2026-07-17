"""Circuit and gating metrics."""

from __future__ import annotations

from geometric import learned_metrics as _geometry


def circuit_analysis_metrics(model=None, **kwargs):
    return _geometry.circuit_analysis_metrics(model, **kwargs)


def gated_pattern_count(model=None, **kwargs):
    return _geometry.gated_pattern_count(model, **kwargs)


def weight_entropy_metric(model=None, **kwargs):
    return _geometry.weight_entropy_metric(model, **kwargs)


def collect_gate_patterns(*args, **kwargs):
    from geometric.metrics import circuit_analysis as _circuit_analysis

    return _circuit_analysis._collect_gates(*args, **kwargs)


def dense_cluster_summary(*args, **kwargs):
    from geometric.metrics import circuit_analysis as _circuit_analysis

    return _circuit_analysis._dense_cluster_summary(*args, **kwargs)
