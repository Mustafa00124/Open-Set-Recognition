"""Path parsing helpers for experiment result folders.

This module owns the filesystem-layout knowledge for saved OSR runs. It
turns relative result paths into structured fields such as method, dataset,
known/pool folder, model, optimizer, epochs, and hparams. It has no Streamlit
dependency, so agents, scripts, and dashboard pages can all reuse the same
path interpretation.
"""

from __future__ import annotations

from pathlib import Path
import re


def normalize_method_folder_for_layout(method, result_dir):
    """
    Normalize legacy method folder names for flat result layouts.

    Main / HP / positive-ablation layouts no longer keep integration suffixes on
    the top-level method folder. Negative and SSL ablations keep full method
    folder names so k-vs-k+1 variants do not collide.
    """
    rd = str(result_dir or "").replace("\\", "/")
    rd_l = rd.lower()
    flat = (
        "main_experiments" in rd_l
        or "hp_ablation" in rd_l
        or "positive_ablation" in rd_l
        or rd_l.rstrip("/").endswith("hp_ablation")
        or rd_l.rstrip("/").endswith("positive_ablation")
    )
    if not flat or not isinstance(method, str):
        return method
    for suffix in ("_contrastive", "_kplus1", "_kk"):
        if method.endswith(suffix):
            return method[: -len(suffix)]
    return method


def strip_scale_bucket_prefix(rel_parts):
    """Drop leading small/ or large/ when present."""
    rel = tuple(rel_parts)
    if len(rel) >= 2 and rel[0] in ("small", "large"):
        return rel[1:]
    return rel


def parse_result_rel_parts(rel_parts):
    """Parse saved-result relative path parts for flat and grouped known layouts."""
    rel = strip_scale_bucket_prefix(rel_parts)
    if len(rel) < 8:
        return None
    epochs_idx = None
    for i, part in enumerate(rel):
        if str(part).startswith("epochs_"):
            epochs_idx = i
            break
    if epochs_idx is None or epochs_idx < 5:
        return None
    method = rel[0]
    dataset = rel[1]
    model = rel[epochs_idx - 2]
    optimizer = rel[epochs_idx - 1]
    known_parts = rel[2 : epochs_idx - 2]
    if not known_parts:
        return None
    known_folder = "/".join(known_parts)
    epochs_folder = rel[epochs_idx]
    return method, dataset, known_folder, model, optimizer, epochs_folder


def known_folder_leaf(known_folder: str) -> str:
    """Return trailing Known_* segment when present."""
    if not known_folder:
        return known_folder
    parts = str(known_folder).replace("\\", "/").split("/")
    for part in reversed(parts):
        if part.startswith("Known_"):
            return part
    return parts[-1] if parts else known_folder


def parse_numeric_suffix(token: str, prefix: str):
    """Parse '<prefix><number>' tokens like 'weight_decay_0.0001'."""
    if not isinstance(token, str) or not token.startswith(prefix):
        return None
    raw = token[len(prefix) :].strip()
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def extract_hparams_from_rel_parts(rel_parts):
    """Best-effort extraction of HP metadata from path tokens."""
    out = {
        "batch_size": None,
        "cd_lr": None,
        "weight_decay": None,
        "momentum": None,
    }
    for part in rel_parts:
        if not isinstance(part, str):
            continue
        if out["batch_size"] is None and part.startswith("batch_size_"):
            m = re.match(r"^batch_size_(\d+)$", part)
            if m:
                out["batch_size"] = int(m.group(1))
            continue
        if out["cd_lr"] is None and part.startswith("lr_"):
            out["cd_lr"] = parse_numeric_suffix(part, "lr_")
            continue
        if out["weight_decay"] is None and part.startswith("weight_decay_"):
            out["weight_decay"] = parse_numeric_suffix(part, "weight_decay_")
            continue
        if out["momentum"] is None and part.startswith("momentum_"):
            out["momentum"] = parse_numeric_suffix(part, "momentum_")
            continue
    return out


def resolve_result_path(path_text):
    """Resolve a project-relative path used by dashboard pages into an absolute path."""
    p = Path(str(path_text or "").strip())
    if not p:
        return Path.cwd()
    if p.is_absolute():
        return p.resolve()
    project_root = Path(__file__).resolve().parents[3]
    return (project_root / p).resolve()


# Backward-compatible names used by older dashboard code while the migration
# finishes.
_normalize_method_folder_for_layout = normalize_method_folder_for_layout
_strip_scale_bucket_prefix = strip_scale_bucket_prefix
_parse_result_rel_parts = parse_result_rel_parts
_known_folder_leaf = known_folder_leaf
_parse_numeric_suffix = parse_numeric_suffix
_extract_hparams_from_rel_parts = extract_hparams_from_rel_parts
_resolve_result_path = resolve_result_path
