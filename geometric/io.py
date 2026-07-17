"""Read, flatten, and format saved geometry metric payloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from geometric import learned_metrics as _geometry


def load_metrics_payload(path: Path) -> dict[str, Any] | None:
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def flatten_metrics_for_row(metrics_payload: dict[str, Any] | None) -> dict[str, Any]:
    return _geometry.flatten_saved_geometry_metrics_for_row(metrics_payload)


def format_metric_scalar(value: Any) -> str:
    return _geometry.format_geometry_scalar(value)


def geometry_metrics_wide_frame(metrics_by_seed: dict[int, dict[str, Any] | None], space_key: str):
    return _geometry.geometry_metrics_wide_frame(metrics_by_seed, space_key)


def classifier_geometry_wide_frame(metrics_by_seed: dict[int, dict[str, Any] | None]):
    return _geometry.classifier_geometry_wide_frame(metrics_by_seed)
