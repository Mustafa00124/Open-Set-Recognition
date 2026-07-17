"""Shared metric labels and section names for geometry-related artifacts."""

from __future__ import annotations

from typing import Any

from geometric import learned_metrics as _geometry


LATENT_SPACE_METRIC_ROWS = _geometry.LATENT_SPACE_METRIC_ROWS
CLASSIFIER_SCALAR_ROWS = _geometry.CLASSIFIER_SCALAR_ROWS
DINO_METRIC_ROWS = _geometry.DINO_METRIC_ROWS
DINO_PENULTIMATE_RATIO_ROWS = _geometry.DINO_PENULTIMATE_RATIO_ROWS

CIRCUIT_METRIC_ROWS: tuple[tuple[str, str], ...] = (
    ("gated_pattern_count", "Gated pattern count"),
    ("weight_entropy", "Weight entropy"),
)

GEOMETRY_SECTIONS: tuple[str, ...] = (
    "penultimate",
    "logits",
    "dino",
    "dino_penultimate",
    "classifier",
    "circuit",
)


def metric_rows_for_section(section: str) -> tuple[tuple[str, str], ...]:
    section = str(section or "").strip().lower()
    if section in {"penultimate", "logits"}:
        return LATENT_SPACE_METRIC_ROWS
    if section == "dino":
        return DINO_METRIC_ROWS
    if section == "dino_penultimate":
        return DINO_PENULTIMATE_RATIO_ROWS
    if section == "classifier":
        return CLASSIFIER_SCALAR_ROWS
    if section == "circuit":
        return CIRCUIT_METRIC_ROWS
    return ()


def format_metric_scalar(value: Any) -> str:
    return _geometry.format_geometry_scalar(value)
