"""Runner-facing helpers for saved-model geometry computation."""

from __future__ import annotations

from geometric import rerun as _rerun


SECTION_METRICS = _rerun.SECTION_METRICS


def compute_geometric_for_seed(*args, **kwargs):
    return _rerun._compute_geometric_for_seed(*args, **kwargs)
