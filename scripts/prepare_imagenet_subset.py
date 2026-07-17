"""Prepare the curated 110-class ImageNet-64 subset.

Reads the Kaggle ImageNet object-localization ZIP directly and writes resized
64x64 JPEGs under data/imagenet/<pool> without extracting the full archive.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloading.imagenet_manifest import (  # noqa: E402
    IMAGENET_POOL_TRAIN_COUNTS,
    IMAGENET_TEST_IMAGES_PER_CLASS,
    imagenet_classes_for_pool,
    imagenet_manifest_dict,
    normalize_imagenet_pool,
    specs_by_wnid,
)


DEFAULT_ZIP = Path(r"F:\imagenet-object-localization-challenge.zip")
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "imagenet"
IMAGE_SIZE = 64


def _imagenet_train_name(wnid: str) -> str:
    return f"ILSVRC/Data/CLS-LOC/train/{wnid}/"


def _load_zip_index(zf: zipfile.ZipFile, wanted_wnids: set[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    train_by_wnid = {wnid: [] for wnid in wanted_wnids}
    val_by_wnid = {wnid: [] for wnid in wanted_wnids}
    for name in zf.namelist():
        low = name.lower()
        if low.endswith(".jpeg") and name.startswith("ILSVRC/Data/CLS-LOC/train/"):
            parts = name.split("/")
            if len(parts) > 4 and parts[4] in train_by_wnid:
                train_by_wnid[parts[4]].append(name)
    with zf.open("LOC_val_solution.csv") as fp:
        text = io.TextIOWrapper(fp, encoding="utf-8", newline="")
        for row in csv.DictReader(text):
            image_id = row["ImageId"].strip()
            wnid = row["PredictionString"].split()[0]
            if wnid in val_by_wnid:
                val_by_wnid[wnid].append(f"ILSVRC/Data/CLS-LOC/val/{image_id}.JPEG")
    return train_by_wnid, val_by_wnid


def _sample_class(
    train_names: list[str],
    val_names: list[str],
    train_count: int,
    test_count: int,
    rng: random.Random,
) -> tuple[list[str], list[str], list[str]]:
    train_names = sorted(train_names)
    val_names = sorted(val_names)
    if len(val_names) < min(50, test_count):
        raise ValueError(f"Expected at least {min(50, test_count)} validation images, found {len(val_names)}.")
    val_take = min(len(val_names), test_count)
    heldout_needed = test_count - val_take
    total_train_needed = train_count + heldout_needed
    if len(train_names) < total_train_needed:
        raise ValueError(
            f"Need {total_train_needed} training images for train_count={train_count}, "
            f"test_count={test_count}, val_take={val_take}; found {len(train_names)}."
        )
    shuffled_train = list(train_names)
    rng.shuffle(shuffled_train)
    selected_train = sorted(shuffled_train[:train_count])
    heldout_test = sorted(shuffled_train[train_count:train_count + heldout_needed])
    selected_val = sorted(val_names[:val_take])
    return selected_train, selected_val, heldout_test


def _write_image(zf: zipfile.ZipFile, src_name: str, dest: Path, quality: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(src_name) as fp:
        with Image.open(fp) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            img.save(dest, format="JPEG", quality=quality, optimize=True)


def _clear_class_folder(path: Path) -> None:
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_file():
            child.unlink()


def build_pool(
    zf: zipfile.ZipFile,
    output_root: Path,
    pool: str,
    seed: int,
    quality: int,
    verify_only: bool,
    force: bool,
    include_unknown_train: bool = False,
) -> dict:
    pool = normalize_imagenet_pool(pool)
    specs = imagenet_classes_for_pool(pool)
    wanted = {spec.wnid for spec in specs}
    train_by_wnid, val_by_wnid = _load_zip_index(zf, wanted)
    by_wnid = specs_by_wnid(specs)
    train_count = IMAGENET_POOL_TRAIN_COUNTS[pool]
    test_count = IMAGENET_TEST_IMAGES_PER_CLASS
    pool_root = output_root / pool
    manifest = imagenet_manifest_dict(pool)
    rows = []
    for spec in specs:
        class_rng = random.Random(f"{seed}:{pool}:{spec.class_id}:{spec.wnid}")
        per_class_train_count = train_count if (spec.split == "known" or include_unknown_train) else 0
        train_selected, test_val, test_heldout = _sample_class(
            train_by_wnid.get(spec.wnid, []),
            val_by_wnid.get(spec.wnid, []),
            per_class_train_count,
            test_count,
            class_rng,
        )
        rows.append({
            "class_id": spec.class_id,
            "wnid": spec.wnid,
            "name": spec.name,
            "split": spec.split,
            "folder": spec.folder,
            "source_train_available": len(train_by_wnid.get(spec.wnid, [])),
            "source_val_available": len(val_by_wnid.get(spec.wnid, [])),
            "train_count": len(train_selected),
            "test_count": len(test_val) + len(test_heldout),
            "test_val_count": len(test_val),
            "test_train_heldout_count": len(test_heldout),
        })
        if verify_only:
            continue
        train_dir = pool_root / "train" / spec.folder
        test_dir = pool_root / "test" / spec.folder
        if force:
            _clear_class_folder(train_dir)
            _clear_class_folder(test_dir)
        for idx, src in enumerate(train_selected):
            _write_image(zf, src, train_dir / f"{idx:05d}_{Path(src).name}", quality)
        for idx, src in enumerate(test_val + test_heldout):
            prefix = "val" if src.startswith("ILSVRC/Data/CLS-LOC/val/") else "trainheldout"
            _write_image(zf, src, test_dir / f"{idx:05d}_{prefix}_{Path(src).name}", quality)
    manifest["counts"] = {
        "train_images": sum(r["train_count"] for r in rows),
        "test_images": sum(r["test_count"] for r in rows),
        "classes": len(rows),
    }
    manifest["include_unknown_train"] = bool(include_unknown_train)
    manifest["class_counts"] = rows
    if not verify_only:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "imagenet_classes.json").write_text(
            json.dumps({"pools": {p: imagenet_manifest_dict(p) for p in IMAGENET_POOL_TRAIN_COUNTS}}, indent=2),
            encoding="utf-8",
        )
        pool_root.mkdir(parents=True, exist_ok=True)
        (pool_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (pool_root / "class_counts.csv").write_text(_counts_csv(rows), encoding="utf-8")
    return manifest


def _counts_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def verify_existing(output_root: Path, pool: str) -> dict:
    pool = normalize_imagenet_pool(pool)
    specs = imagenet_classes_for_pool(pool)
    root = output_root / pool
    rows = []
    for spec in specs:
        train_dir = root / "train" / spec.folder
        test_dir = root / "test" / spec.folder
        rows.append({
            "class_id": spec.class_id,
            "name": spec.name,
            "train_count": len(list(train_dir.glob("*.jpg"))) + len(list(train_dir.glob("*.JPEG"))) if train_dir.exists() else 0,
            "test_count": len(list(test_dir.glob("*.jpg"))) + len(list(test_dir.glob("*.JPEG"))) if test_dir.exists() else 0,
        })
    return {
        "pool": pool,
        "train_images": sum(r["train_count"] for r in rows),
        "test_images": sum(r["test_count"] for r in rows),
        "class_counts": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", default=str(DEFAULT_ZIP), help="Path to imagenet-object-localization-challenge.zip")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output root, default data/imagenet")
    parser.add_argument("--pool", choices=sorted(IMAGENET_POOL_TRAIN_COUNTS), action="append", help="Pool(s) to build. Repeatable.")
    parser.add_argument("--seed", type=int, default=12345, help="Deterministic sampling seed")
    parser.add_argument("--quality", type=int, default=90, help="JPEG quality")
    parser.add_argument("--verify-only", action="store_true", help="Check source feasibility without writing images")
    parser.add_argument("--verify-existing", action="store_true", help="Count existing output images and exit")
    parser.add_argument("--force", action="store_true", help="Clear per-class output folders before writing")
    parser.add_argument(
        "--include-unknown-train",
        action="store_true",
        help="Also write train images for unknown classes. Use this for full-class custom embedding training.",
    )
    args = parser.parse_args()

    output_root = Path(args.output)
    pools = args.pool or sorted(IMAGENET_POOL_TRAIN_COUNTS)
    if args.verify_existing:
        for pool in pools:
            print(json.dumps(verify_existing(output_root, pool), indent=2))
        return 0
    zip_path = Path(args.zip)
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.getinfo("LOC_synset_mapping.txt")
        zf.getinfo("LOC_val_solution.csv")
        for pool in pools:
            manifest = build_pool(
                zf,
                output_root,
                pool,
                args.seed,
                args.quality,
                args.verify_only,
                args.force,
                include_unknown_train=args.include_unknown_train,
            )
            print(json.dumps({
                "pool": manifest["pool"],
                "counts": manifest["counts"],
                "min_train": min(
                    r["train_count"]
                    for r in manifest["class_counts"]
                    if args.include_unknown_train or r["split"] == "known"
                ),
                "min_test": min(r["test_count"] for r in manifest["class_counts"]),
            }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
