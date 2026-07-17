"""Smoke-test ImageNet variant indices and canonical bank-row mapping."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloading.dataloader import get_osr_centralized_loaders  # noqa: E402
from methods.openmix.openmix_train import build_custom_openmix_batch_from_bank  # noqa: E402


def _load_index(root: Path, pool: str) -> dict:
    path = root / "indices" / f"{pool}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_indices(root: Path, pool: str) -> dict:
    canonical = _load_index(root, "canonical")
    variant = _load_index(root, pool)
    canonical_train = {
        str(entry["sample_id"]).replace("\\", "/"): i
        for i, entry in enumerate(canonical["splits"]["train"])
    }
    canonical_all = {
        str(entry["sample_id"]).replace("\\", "/")
        for split in ("train", "test")
        for entry in canonical["splits"][split]
    }
    missing = []
    for split in ("train", "test"):
        for entry in variant["splits"][split]:
            sid = str(entry["sample_id"]).replace("\\", "/")
            if sid not in canonical_all:
                missing.append((split, sid))
                if len(missing) >= 10:
                    break
        if len(missing) >= 10:
            break
    if missing:
        raise AssertionError(f"{pool} has sample IDs missing from canonical index: {missing}")
    return {
        "canonical_train_rows": len(canonical_train),
        f"{pool}_train_rows": len(variant["splits"]["train"]),
        f"{pool}_test_rows": len(variant["splits"]["test"]),
    }


def verify_bank_lookup(datadir: Path, pool: str, batch_size: int) -> dict:
    from argparse import Namespace

    args = Namespace(pool=pool, pool_version=pool, device="cpu", num_workers=0)
    train_loader, _test_loader, _ = get_osr_centralized_loaders(
        "imagenet",
        str(datadir),
        known_classes=[0],
        train_bs=batch_size,
        test_bs=256,
        drop_last=False,
        positive_aug="none",
        args=args,
        return_train_sample_index=True,
        train_shuffle=False,
    )
    X, y, sample_idx = next(iter(train_loader))
    if tuple(X.shape[-2:]) != (64, 64):
        raise AssertionError(f"Expected ImageNet-64 tensors, got {tuple(X.shape)}")
    max_idx = int(sample_idx.max().item())
    bank = torch.zeros((max_idx + 1, 1, 1, *X.shape[1:]), dtype=X.dtype)
    for idx in sample_idx.tolist():
        bank[int(idx), 0, 0].fill_(float(idx))
    X_cat, y_cat = build_custom_openmix_batch_from_bank(
        X,
        y,
        sample_idx,
        bank,
        active_aug_indices=[0],
        active_aug_groups=[[0]],
    )
    neg = X_cat[X.size(0):]
    observed = neg.flatten(1).mean(dim=1).round().to(dtype=torch.long)
    if not torch.equal(observed.cpu(), sample_idx.cpu().to(dtype=torch.long)):
        raise AssertionError(
            f"Bank rows did not follow canonical sample_idx. expected={sample_idx.tolist()} observed={observed.tolist()}"
        )
    if int(y_cat[: X.size(0)].min().item()) != 1 or int(y_cat[X.size(0):].max().item()) != 0:
        raise AssertionError("Unexpected k+1 labels from bank batch builder")
    return {
        "batch_size": int(X.size(0)),
        "image_shape": list(X.shape[1:]),
        "sample_idx": [int(i) for i in sample_idx.tolist()],
        "observed_bank_rows": [int(i) for i in observed.tolist()],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--pool", default="v500")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    datadir = Path(args.datadir)
    root = datadir / "imagenet"
    result = {
        "indices": verify_indices(root, str(args.pool)),
        "bank_lookup": verify_bank_lookup(datadir, str(args.pool), int(args.batch_size)),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
