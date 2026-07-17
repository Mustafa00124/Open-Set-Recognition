"""Classifier weight-space geometry metrics."""

from __future__ import annotations

from geometric import learned_metrics as _geometry


def classifier_weight_metrics(model):
    return _geometry._classifier_weight_metrics(model)
