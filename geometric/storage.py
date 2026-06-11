"""Canonical storage helpers for geometry-related artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GEOMETRY_RESULTS_DIRNAME = "geometry_results"
MANIFEST_RELATIVE_PATH = Path("indexes") / "artifacts.jsonl"


def geometry_results_root(project_root: Path) -> Path:
    return Path(project_root).resolve() / GEOMETRY_RESULTS_DIRNAME


def manifest_path(project_root: Path) -> Path:
    return geometry_results_root(project_root) / MANIFEST_RELATIVE_PATH


def relative_to_project(project_root: Path, path: Path) -> Path:
    root = Path(project_root).resolve()
    path = Path(path).resolve()
    try:
        return path.relative_to(root)
    except ValueError:
        return Path(hashlib.sha1(str(path).encode("utf-8")).hexdigest()) / path.name


def safe_relative_parts(rel_path: Path) -> list[str]:
    parts = []
    for part in Path(rel_path).parts:
        if part in {"", ".", ".."}:
            continue
        parts.append(str(part))
    return parts


def artifact_destination(project_root: Path, artifact_type: str, source_path: Path) -> Path:
    rel = relative_to_project(project_root, source_path)
    return geometry_results_root(project_root) / str(artifact_type) / Path(*safe_relative_parts(rel))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def copy_artifact(project_root: Path, artifact_type: str, source_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    source = Path(source_path).resolve()
    destination = artifact_destination(project_root, artifact_type, source)
    checksum = file_sha256(source)
    existed = destination.is_file()
    status = "would_copy" if dry_run else "copied"
    if existed:
        try:
            if file_sha256(destination) == checksum:
                status = "exists" if not dry_run else "would_keep_existing"
            else:
                status = "conflict" if not dry_run else "would_conflict"
        except Exception:
            status = "conflict" if not dry_run else "would_conflict"
    if not dry_run and status == "copied":
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    payload = load_json_dict(source) if source.suffix.lower() == ".json" else None
    return {
        "artifact_type": artifact_type,
        "source_path": str(source),
        "new_path": str(destination),
        "source_relpath": str(relative_to_project(project_root, source)).replace("\\", "/"),
        "new_relpath": str(relative_to_project(project_root, destination)).replace("\\", "/"),
        "checksum_sha256": checksum,
        "bytes": int(source.stat().st_size),
        "status": status,
        "metadata": extract_artifact_metadata(artifact_type, source, payload),
    }


def extract_artifact_metadata(artifact_type: str, source_path: Path, payload: dict[str, Any] | None) -> dict[str, Any]:
    payload = payload or {}
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    out = {
        "schema_version": "geometry_storage_v1",
        "artifact_type": artifact_type,
        "source_name": Path(source_path).name,
    }
    for key in (
        "run_dir",
        "source_run_dir",
        "source_result_json",
        "seed",
        "dataset",
        "method",
        "model",
        "optimizer",
        "epochs",
        "known_folder",
        "known_classes",
    ):
        if key in metadata:
            out[key] = metadata.get(key)
        elif key in payload:
            out[key] = payload.get(key)
    if "seed" not in out:
        stem = Path(source_path).stem
        for token in stem.replace("-", "_").split("_"):
            if token.isdigit():
                out["seed"] = int(token)
                break
    return out


def append_manifest_rows(project_root: Path, rows: list[dict[str, Any]]) -> Path:
    path = manifest_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            item = dict(row)
            item["manifest_written_at"] = now
            f.write(json.dumps(item, sort_keys=True) + "\n")
    return path

