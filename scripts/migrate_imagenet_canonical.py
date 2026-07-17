"""Build canonical ImageNet sample indices and merge variant-only files.

The canonical physical store is ``data/imagenet/v1000``. Variant folders such
as ``v500`` are converted into stable index manifests under
``data/imagenet/indices``. Each manifest stores canonical sample IDs of the
form ``train/<class_folder>/<filename>`` or ``test/<class_folder>/<filename>``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "imagenet"
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
CANONICAL_POOL = "canonical"
CANONICAL_STORAGE_POOL = "v1000"


def _class_id_from_folder(folder_name: str) -> int:
    return int(str(folder_name).split("_", 1)[0])


def _iter_split_files(root: Path, pool: str, split: str):
    split_dir = root / pool / split
    if not split_dir.is_dir():
        return
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        class_id = _class_id_from_folder(class_dir.name)
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS:
                sample_id = f"{split}/{class_dir.name}/{path.name}"
                yield sample_id, path, class_id, class_dir.name


def _link_or_copy(src: Path, dst: Path, *, dry_run: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    if dry_run:
        return "dry_run"
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def _entry(sample_id: str, class_id: int, folder: str, source_pool: str) -> dict:
    return {
        "sample_id": sample_id,
        "class_id": int(class_id),
        "folder": folder,
        "source_pool": source_pool,
    }


def _write_json(path: Path, payload: dict, *, dry_run: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def build_indices(root: Path, pools: list[str], *, dry_run: bool = False) -> dict:
    root = Path(root)
    storage_pool = CANONICAL_STORAGE_POOL
    storage_root = root / storage_pool
    if not storage_root.is_dir():
        raise FileNotFoundError(f"Canonical storage pool not found: {storage_root}")

    stats = {
        "root": str(root),
        "canonical_storage_pool": storage_pool,
        "pools": {},
        "linked": 0,
        "copied": 0,
        "exists": 0,
        "dry_run": 0,
    }

    canonical_splits: dict[str, list[dict]] = {"train": [], "test": []}
    for split in ("train", "test"):
        for sample_id, path, class_id, folder in _iter_split_files(root, storage_pool, split) or []:
            canonical_splits[split].append(_entry(sample_id, class_id, folder, storage_pool))

    for pool in pools:
        pool_splits: dict[str, list[dict]] = {"train": [], "test": []}
        for split in ("train", "test"):
            for sample_id, src_path, class_id, folder in _iter_split_files(root, pool, split) or []:
                dst_path = storage_root / sample_id
                result = _link_or_copy(src_path, dst_path, dry_run=dry_run)
                stats[result] = int(stats.get(result, 0)) + 1
                pool_splits[split].append(_entry(sample_id, class_id, folder, pool))
        payload = {
            "version": 1,
            "dataset": "imagenet",
            "pool": pool,
            "canonical_storage_pool": storage_pool,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "splits": pool_splits,
        }
        _write_json(root / "indices" / f"{pool}.json", payload, dry_run=dry_run)
        stats["pools"][pool] = {split: len(rows) for split, rows in pool_splits.items()}

    # Re-scan after linking v500-only files so the canonical bank order includes
    # every train sample addressable by any variant index.
    canonical_splits = {"train": [], "test": []}
    for split in ("train", "test"):
        for sample_id, path, class_id, folder in _iter_split_files(root, storage_pool, split) or []:
            canonical_splits[split].append(_entry(sample_id, class_id, folder, storage_pool))
    canonical_payload = {
        "version": 1,
        "dataset": "imagenet",
        "pool": CANONICAL_POOL,
        "canonical_storage_pool": storage_pool,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "splits": canonical_splits,
    }
    _write_json(root / "indices" / f"{CANONICAL_POOL}.json", canonical_payload, dry_run=dry_run)
    stats["pools"][CANONICAL_POOL] = {split: len(rows) for split, rows in canonical_splits.items()}
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="ImageNet subset root")
    parser.add_argument("--pools", nargs="*", default=["v1000", "v500"], help="Variant pools to index")
    parser.add_argument("--dry-run", action="store_true", help="Report work without writing manifests or files")
    args = parser.parse_args()
    stats = build_indices(Path(args.root), [str(p) for p in args.pools], dry_run=bool(args.dry_run))
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
