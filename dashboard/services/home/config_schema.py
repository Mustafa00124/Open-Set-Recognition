"""Experiment option schema for the Home dashboard.

The Home UI currently renders many controls directly, but the option values and
defaults belong in a shared service so agents and scripts can discover valid
experiment inputs without scraping Streamlit widgets. This module exposes a
plain dictionary snapshot of the main option sets used to build sweeps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dashboard.analytics_common import LARGE_DATASETS_FIXED, MODEL_DISPLAY_ORDER
from dashboard.pages.Home.constants import (
    MAIN_DEFAULT_EPOCHS,
    MAIN_DEFAULT_LR,
    MAIN_DEFAULT_MOMENTUM,
    MAIN_DEFAULT_OPTIMIZER,
)
from methods.negative_ablation import MNIST_NEGATIVE_ABLATION_METHODS
from methods.positive_ablation import MNIST_POSITIVE_ABLATION_METHODS
from study.workspaces import WORKSPACE_CONFIGS


@dataclass(frozen=True)
class ExperimentOptionSchema:
    """Serializable option set for dashboard/agent experiment creation."""

    workspaces: dict[str, dict[str, Any]]
    datasets: list[str]
    models: list[str]
    optimizers: list[str]
    default_epochs: list[int]
    default_lrs: list[float]
    default_momentum: list[float]
    default_optimizer: list[str]
    default_result_dir: str
    default_datadir: str


def get_experiment_option_schema(project_root: Path | str | None = None) -> ExperimentOptionSchema:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
    return ExperimentOptionSchema(
        workspaces=WORKSPACE_CONFIGS,
        datasets=list(LARGE_DATASETS_FIXED),
        models=list(MODEL_DISPLAY_ORDER),
        optimizers=["sgd", "adamw"],
        default_epochs=list(MAIN_DEFAULT_EPOCHS),
        default_lrs=list(MAIN_DEFAULT_LR),
        default_momentum=list(MAIN_DEFAULT_MOMENTUM),
        default_optimizer=list(MAIN_DEFAULT_OPTIMIZER),
        default_result_dir="results/main_experiments/large",
        default_datadir=str(root / "data"),
    )


def option_schema_dict(project_root: Path | str | None = None) -> dict[str, Any]:
    """Return valid experiment options as plain JSON-serializable data."""
    return asdict(get_experiment_option_schema(project_root))


def resolve_workspace_methods(workspace_key, selected_methods):
    """Translate workspace UI method aliases into executable training methods."""
    methods = list(selected_methods or [])
    if workspace_key not in WORKSPACE_CONFIGS:
        raise ValueError(f"Unknown workspace: {workspace_key}")
    workspace_cfg = WORKSPACE_CONFIGS[workspace_key]
    alias_to_ablation = workspace_cfg.get("method_alias_to_ablation", {})
    ablation_to_train = workspace_cfg.get("ablation_to_train_method", {})
    available = set(workspace_cfg.get("available_methods") or [])
    if workspace_key == "negative_ablation":
        available.update(MNIST_NEGATIVE_ABLATION_METHODS)
    elif workspace_key == "positive_ablation":
        available.update(MNIST_POSITIVE_ABLATION_METHODS)
    resolved = []
    for method in methods:
        if method in alias_to_ablation:
            ablation_name = alias_to_ablation[method]
        elif method in available or method == "none":
            ablation_name = method
        else:
            raise ValueError(f"Unsupported method '{method}' for workspace '{workspace_key}'")
        resolved.append(ablation_to_train[ablation_name] if ablation_name in ablation_to_train else ablation_name)
    return resolved

