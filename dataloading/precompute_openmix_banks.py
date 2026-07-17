#!/usr/bin/env python
"""
Precompute **one** OpenMix negative bank per dataset: full training set, global row index.

Output (same as ``main.py`` for ``openmix_bank``)::
  ``<datadir>/openmix_neg_banks/<dataset>/<dataset>_fulltrain_gc<gc>_nv<nv>_a6.pt``

Training / dashboard index into this bank with **global** training indices (see ``dataloader._DatasetWithGlobalTrainIndex``).

Examples::

  python -m dataloading.precompute_openmix_banks
  python -m dataloading.precompute_openmix_banks --datasets mnist-emnist cifar10-100 --device cuda
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from argparse import Namespace

from dataloading.dataloader import get_osr_centralized_loaders, num_classes_total_for_dataset
from dataloading.imagenet_manifest import IMAGENET_KNOWN_CLASSES

from methods.openmix.openmix_train import precompute_openmix_negative_bank

DEFAULT_DATASETS = ["mnist", "mnist-emnist", "cifar10-100"]


def _openmix_bank_stem_dataset(dataset: str) -> str:
    """Hybrid datasets use the same full-train bank files as their known-side dataset."""
    d = str(dataset).lower().strip()
    if d == "cifar10-100":
        return "cifar10"
    if d == "mnist-emnist":
        return "mnist"
    return str(dataset)


def _openmix_bank_root(datadir: Path, dataset: str) -> Path:
    return Path(datadir) / "openmix_neg_banks" / _openmix_bank_stem_dataset(dataset)


def openmix_bank_write_path(dataset: str, gc: int, nv: int, datadir: Path) -> Path:
    root = _openmix_bank_root(datadir, dataset)
    stem = f"{_openmix_bank_stem_dataset(dataset)}_fulltrain_gc{int(gc)}_nv{int(nv)}"
    return root / f"{stem}_a6.pt"


def openmix_resolve_read_path(dataset: str, gc: int, nv: int, datadir: Path) -> Path:
    stem = f"{_openmix_bank_stem_dataset(dataset)}_fulltrain_gc{int(gc)}_nv{int(nv)}"
    root = _openmix_bank_root(datadir, dataset)
    legacy_root = Path(datadir) / "openmix_neg_banks"
    p6, p3 = root / f"{stem}_a6.pt", root / f"{stem}.pt"
    legacy_p6, legacy_p3 = legacy_root / f"{stem}_a6.pt", legacy_root / f"{stem}.pt"
    for candidate in (p6, p3, legacy_p6, legacy_p3):
        if candidate.is_file():
            return candidate
    return p6


def precompute_one(
    dataset: str,
    datadir: str,
    device: torch.device,
    gc: int,
    nv: int,
    grid_size: int,
    perm_path: Path,
    train_bs: int,
    out_path: Path,
    bank_dtype: str,
) -> dict:
    is_imagenet = str(dataset).strip().lower() == "imagenet"
    k_all = list(IMAGENET_KNOWN_CLASSES) if is_imagenet else list(range(num_classes_total_for_dataset(dataset)))
    loader_args = None
    if is_imagenet:
        loader_args = Namespace(pool="canonical", pool_version="canonical", device=str(device), num_workers=0)
    det_loader, _, _ = get_osr_centralized_loaders(
        dataset,
        datadir,
        known_classes=k_all,
        train_bs=train_bs,
        test_bs=256,
        drop_last=False,
        positive_aug="none",
        args=loader_args,
    )
    return precompute_openmix_negative_bank(
        det_loader.dataset,
        _openmix_bank_stem_dataset(dataset),
        device,
        max_grabcut=int(gc),
        out_path=str(out_path),
        num_stochastic_versions=int(nv),
        grid_size=int(grid_size),
        perm_path=str(perm_path.resolve()),
        bank_dtype=str(bank_dtype),
        dense_bank_row_indices=is_imagenet,
    )


def _bank_summary_path(out_path: Path) -> Path:
    stem = out_path.name
    if stem.endswith(".pt"):
        stem = stem[:-3]
    return out_path.with_name(f"{stem}_summary.md")


def write_bank_summary_markdown(dataset: str, out_path: Path, payload: dict) -> None:
    valid_mask = payload.get("valid_mask")
    lines = [
        f"# OpenMix Bank Summary: {dataset}",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Bank file: `{out_path.name}`",
        f"- Samples: {int(payload.get('num_samples', 0))}",
        f"- Aug types: {int(payload.get('num_aug_types', 0))}",
        f"- Versions per type: {int(payload.get('num_stochastic_versions', 0))}",
        f"- Bank dtype: `{payload.get('bank_dtype', 'unknown')}`",
        f"- Grid size: {int(payload.get('grid_size', 0))}",
        f"- Max GrabCut: {int(payload.get('max_grabcut', 0))}",
        "",
    ]
    if valid_mask is None or not torch.is_tensor(valid_mask):
        lines.extend(
            [
                "No `valid_mask` present in payload.",
                "",
                "This is a legacy bank or a bank generated without per-slot validity tracking.",
            ]
        )
    else:
        valid_mask = valid_mask.to(dtype=torch.bool).cpu()
        n_samples, n_aug, n_versions = valid_mask.shape
        aug_names = list(payload.get("aug_names") or [])
        while len(aug_names) < n_aug:
            aug_names.append(f"aug_{len(aug_names)}")
        lines.extend(
            [
                "## Validity",
                "",
                "| Aug | Valid | Invalid | Invalid % | Samples with no valid version |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for aug_idx in range(n_aug):
            aug_valid = valid_mask[:, aug_idx, :]
            total = int(aug_valid.numel())
            valid = int(aug_valid.sum().item())
            invalid = total - valid
            invalid_pct = (100.0 * invalid / total) if total else 0.0
            samples_none = int((aug_valid.sum(dim=1) == 0).sum().item())
            lines.append(
                f"| {aug_names[aug_idx]} (slot {aug_idx}) | {valid} | {invalid} | {invalid_pct:.2f}% | {samples_none} |"
            )
        lines.extend(
            [
                "",
                "## Notes",
                "",
                "- MNIST-family banks use OpenMixup, Shuffle, Noise, Black, and White slots.",
                "- Image-family banks use OpenMixup/OpenCutout/OpenCutmix plus shuffle-style slots; invalid GrabCut-derived slots use fallback content.",
                "- `valid_mask = False` means the intended native augmentation failed and fallback content was stored.",
            ]
        )
    summary_path = _bank_summary_path(out_path)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute full-train OpenMix banks (one file per dataset).")
    p.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS, help="Datasets to build (default: all supported).")
    p.add_argument("--datadir", type=str, default=str(PROJECT_ROOT / "data"))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--openmix-max-grabcut", type=int, default=32, dest="gc")
    p.add_argument("--openmix-bank-num-versions", type=int, default=5, dest="nv")
    p.add_argument("--grid-size", type=int, default=2)
    p.add_argument("--permutation-path", type=str, default=str(PROJECT_ROOT / "data" / "openmix_neg_banks" / "permutations.pt"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--bank-dtype", type=str, default="float32", choices=["float32", "float16"], help="Storage dtype for saved bank tensors.")
    p.add_argument("--force", action="store_true", help="Rebuild even if the output file exists.")
    args = p.parse_args()

    datadir = Path(args.datadir)
    device = torch.device(args.device)
    perm_path = Path(args.permutation_path)
    datadir.mkdir(parents=True, exist_ok=True)
    (datadir / "openmix_neg_banks").mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0
    failed: list[tuple[str, str]] = []

    for dataset in args.datasets:
        ds = dataset.strip().lower()
        try:
            num_classes_total_for_dataset(ds)
        except ValueError:
            print(f"[skip] Unknown dataset {dataset!r}")
            continue
        read_path = openmix_resolve_read_path(ds, args.gc, args.nv, datadir)
        write_path = openmix_bank_write_path(ds, args.gc, args.nv, datadir)
        if not args.force and read_path.is_file():
            skipped += 1
            continue
        total += 1
        label = f"{ds} -> {write_path.name}"
        print(f"[build] {label}")
        try:
            payload = precompute_one(
                ds,
                str(datadir),
                device,
                args.gc,
                args.nv,
                args.grid_size,
                perm_path,
                args.batch_size,
                write_path,
                args.bank_dtype,
            )
            write_bank_summary_markdown(ds, write_path, payload)
        except Exception as e:
            print(f"[error] {label}: {e}")
            failed.append((label, str(e)))

    print(f"Done. Built {total} bank(s), skipped {skipped} existing.")
    if failed:
        for label, err in failed:
            print(f"  FAIL {label}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
