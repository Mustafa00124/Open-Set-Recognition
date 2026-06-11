"""Filesystem helpers for non-scalar result artifacts.

This module resolves files that sit beside a result JSON but are not scalar
metrics: loss/score plots, confusion matrices, known-vs-unknown AUROC matrix
images, latent metrics, and circuit analysis JSON files. Keeping these helpers
separate from metric extraction makes it clear when code is reading values
versus locating renderable artifacts.
"""

from __future__ import annotations

from pathlib import Path



def result_base_dir_from_json(json_path: Path):
    return Path(json_path).parent.parent


def graph_png_path(base_dir: Path, seed):
    path = Path(base_dir) / "graphs" / f"loss_and_scores_seed_{seed}.png"
    return str(path) if path.is_file() else None


def confusion_png_path(base_dir: Path, seed):
    path = Path(base_dir) / "confusion_matrix" / f"confusion_matrix_seed_{seed}.png"
    return str(path) if path.is_file() else None


def confusion_json_path(base_dir: Path, seed):
    path = Path(base_dir) / "confusion_matrix" / f"confusion_matrix_seed_{seed}.json"
    return str(path) if path.is_file() else None


def known_unknown_auroc_matrix_png_path(base_dir: Path, seed):
    path = Path(base_dir) / "known_unknown_auroc_matrix" / f"known_unknown_auroc_matrix_seed_{seed}.png"
    return str(path) if path.is_file() else None


def latent_candidate_bases(project_root: Path, path_method, dataset, known_folder, model, optimizer, epochs, seed):
    run_id = f"{model}_{optimizer}_epochs_{epochs}_seed_{seed}"
    root = Path(project_root)
    return [
        root / "latent_visualization" / path_method / dataset / known_folder / run_id,
        root / "latent_visualization" / (path_method + "_kplus1") / dataset / known_folder / run_id,
    ]


def resolve_latent_metrics_path(project_root: Path, path_method, dataset, known_folder, model, optimizer, epochs, seed):
    return None


def resolve_circuit_analysis_path(project_root: Path, path_method, dataset, known_folder, model, optimizer, epochs, seed):
    return None


_result_base_dir_from_json = result_base_dir_from_json
_graph_png_path = graph_png_path
_confusion_png_path = confusion_png_path
_confusion_json_path = confusion_json_path
_known_unknown_auroc_matrix_png_path = known_unknown_auroc_matrix_png_path
_latent_candidate_bases = latent_candidate_bases
_resolve_latent_metrics_path = resolve_latent_metrics_path
_resolve_circuit_analysis_path = resolve_circuit_analysis_path
