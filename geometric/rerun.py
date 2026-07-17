#!/usr/bin/env python3
"""
Recompute geometric analysis for saved OSR runs and write one JSON per seed.

Outputs:
  <run_dir>/geometric/geometric_seed_<seed>.json

By default the file includes all geometric sections:
  - penultimate
  - logits
  - classifier
  - circuit

Use ``--spaces`` and ``--metric`` to narrow what is saved. DINO sections are
available only when explicitly requested with ``--spaces dino dino_penultimate``.
"""

from __future__ import annotations

import argparse
import json
import random
import traceback
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from dataloading.dataloader import get_osr_centralized_loaders
from geometric import learned_metrics as ga
from main import _find_result_root_for_run_dir, _parse_saved_run_parts, build_model


SECTION_METRICS = {
    "penultimate": [k for k, _ in ga.LATENT_SPACE_METRIC_ROWS],
    "logits": [k for k, _ in ga.LATENT_SPACE_METRIC_ROWS if k != "jacobian_effective_rank"],
    "classifier": [k for k, _ in ga.CLASSIFIER_SCALAR_ROWS],
    "circuit": ["gated_pattern_count", "weight_entropy"],
    "dino": [k for k, _ in getattr(ga, "DINO_METRIC_ROWS", ())],
    "dino_penultimate": [k for k, _ in getattr(ga, "DINO_PENULTIMATE_RATIO_ROWS", ())],
}


def _load_json(path: Path) -> dict | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _decode_known_classes(payload: dict) -> list[int]:
    known = payload.get("known_classes", [])
    if isinstance(known, str):
        known = [int(x.strip()) for x in known.split(",") if x.strip()]
    return [int(x) for x in known]


def _dataset_shape(dataset: str) -> tuple[int, int]:
    dataset = str(dataset or "").lower()
    if dataset in {"mnist", "mnist-emnist", "fashion-mnist"}:
        return 3, 28
    if dataset in {"cifar10", "cifar10-100", "cifar100", "svhn"}:
        return 3, 32
    if dataset == "tiny-imagenet":
        return 3, 32
    return 3, 224


def _state_out_dim(state_dict: dict, fallback: int) -> int:
    w = state_dict.get("classifier.weight")
    if hasattr(w, "shape") and len(w.shape) >= 1:
        return int(w.shape[0])
    return int(fallback)


def _normalize_spaces(spaces: list[str] | None) -> list[str]:
    if not spaces:
        return ["penultimate", "logits", "classifier", "circuit"]
    flat: list[str] = []
    for item in spaces:
        for part in str(item).replace(",", " ").split():
            part = part.strip().lower()
            if part:
                flat.append(part)
    if "all" in flat:
        return ["penultimate", "logits", "classifier", "circuit"]
    valid = [s for s in flat if s in SECTION_METRICS]
    return valid or ["penultimate", "logits", "classifier", "circuit"]


def _needs_jacobian_metric(spaces: list[str], metric_keys: list[str] | None) -> bool:
    if "penultimate" not in spaces:
        return False
    metric_set = {str(m).strip() for m in (metric_keys or []) if str(m).strip()}
    return not metric_set or "jacobian_effective_rank" in metric_set


def _collect_known_inputs(loader, device, known_classes, max_samples: int) -> torch.Tensor | None:
    known_set = set(int(c) for c in known_classes)
    samples: list[torch.Tensor] = []
    limit = max(0, int(max_samples))
    if limit <= 0:
        return None
    for X, y in loader:
        y_np = y.numpy() if hasattr(y, "numpy") else np.array(y)
        keep = [i for i, lbl in enumerate(y_np) if int(lbl) in known_set]
        for idx in keep:
            samples.append(X[idx].detach().cpu())
            if len(samples) >= limit:
                return torch.stack(samples, dim=0).to(device)
    if not samples:
        return None
    return torch.stack(samples, dim=0).to(device)


def _filter_payload(payload: dict, spaces: list[str], metric_keys: list[str] | None) -> dict:
    metric_set = {m.strip() for m in (metric_keys or []) if str(m).strip()}
    out: dict = {}
    for section in spaces:
        sub = payload.get(section)
        if not isinstance(sub, dict):
            continue
        if metric_set:
            keep = {k: v for k, v in sub.items() if k in metric_set}
        else:
            keep = dict(sub)
        if keep:
            out[section] = keep
    return out


def _seed_files(run_dir: Path, seed: int | None) -> list[int]:
    if seed is not None:
        return [int(seed)]
    out: list[int] = []
    for ckpt in sorted((run_dir / "model_weights").glob("model_seed_*.pt")):
        try:
            out.append(int(ckpt.stem.replace("model_seed_", "")))
        except ValueError:
            continue
    return out


def _build_model_from_payload(payload: dict, state_dict: dict) -> tuple[torch.nn.Module, int, int]:
    dataset = str(payload.get("dataset", "")).strip()
    model_name = str(payload.get("model", "")).strip()
    channels, size = _dataset_shape(dataset)
    fallback_out_dim = len(_decode_known_classes(payload)) or 1
    out_dim = _state_out_dim(state_dict, fallback_out_dim)
    build_args = SimpleNamespace(
        model=model_name,
        dropout=float(payload.get("dropout", 0.0)),
        use_batchnorm=int(payload.get("use_batchnorm", 1)),
    )
    model = build_model(build_args, channels, size, out_dim)
    model.load_state_dict(state_dict, strict=True)
    return model, channels, size


def _compute_geometric_for_seed(run_dir: Path, seed: int, args) -> Path | None:
    result_json = run_dir / "result_json" / f"results_seed_{seed}.json"
    payload = _load_json(result_json)
    if payload is None:
        print(f"[skip] missing result_json: {result_json}")
        return None

    state_path = run_dir / "model_weights" / f"model_seed_{seed}.pt"
    if not state_path.is_file():
        print(f"[skip] missing model weights: {state_path}")
        return None

    state = torch.load(state_path, map_location="cpu")
    model, _channels, _size = _build_model_from_payload(payload, state)

    dataset = str(payload.get("dataset", "")).strip()
    model_name = str(payload.get("model", "")).strip()
    known_classes = _decode_known_classes(payload)
    if not known_classes:
        method = str(payload.get("method", "")).strip()
        rel_known = str(payload.get("known_folder", "")).strip()
        if not rel_known:
            try:
                result_root, rel = _find_result_root_for_run_dir(Path.cwd().resolve(), run_dir)
                parsed = _parse_saved_run_parts(rel.parts)
                if parsed is not None:
                    _path_method, _dataset, rel_known, _model, _optimizer, _epochs = parsed
                    dataset = dataset or _dataset
                    model_name = model_name or _model
            except Exception:
                pass
        if not known_classes:
            from study.known_layouts import resolve_known_classes_value

            kc = resolve_known_classes_value(dataset, rel_known)
            if kc:
                known_classes = [int(x) for x in str(kc).split(",") if str(x).strip()]
    if not known_classes:
        raise RuntimeError(f"Could not resolve known classes for {run_dir} seed {seed}")

    method = str(payload.get("method", "")).strip() or "none"
    dl_args = SimpleNamespace(method=method, model=model_name, dataset=dataset)
    train_bs = int(payload.get("batch_size", 64))
    eval_bs = int(payload.get("eval_batch_size", train_bs))

    train_loader, test_loader, _ = get_osr_centralized_loaders(
        dataset=dataset,
        datadir=args.datadir,
        known_classes=known_classes,
        train_bs=train_bs,
        test_bs=eval_bs,
        drop_last=False,
        positive_aug="none",
        args=dl_args,
    )

    device = torch.device(args.device)
    model = model.to(device)
    model.eval()

    selected_spaces = _normalize_spaces(args.spaces)

    feats, logits, types, display_labels = ga.collect_embeddings(
        model,
        test_loader,
        device,
        known_classes,
        include_synthetic=0,
        neg_gen=None,
        train_loader=None,
        args=args,
    )
    dino_feats = dino_types = dino_labels = None
    needs_dino_for_penultimate_gain = (
        "penultimate" in selected_spaces
        and (
            not args.metric
            or "neighborhood_purity_gain_over_dino_k10" in set(args.metric or [])
        )
    )
    if any(space in selected_spaces for space in ("dino", "dino_penultimate")) or needs_dino_for_penultimate_gain:
        dino_feats, dino_types, dino_labels = ga.collect_dino_embeddings(
            test_loader,
            device,
            dataset,
            known_classes,
        )
    jacobian_inputs = None
    if _needs_jacobian_metric(selected_spaces, args.metric):
        jacobian_inputs = _collect_known_inputs(
            test_loader,
            device,
            known_classes,
            max_samples=args.jacobian_max_samples,
        )
    full_payload = ga.compute_metrics_dict(
        feats,
        logits,
        types,
        display_labels,
        model=model,
        dino_feats=dino_feats,
        dino_types=dino_types,
        dino_labels=dino_labels,
        jacobian_inputs=jacobian_inputs,
        jacobian_n_dirs=args.jacobian_n_dirs,
        jacobian_max_samples=args.jacobian_max_samples,
        jacobian_seed=seed,
    )

    filtered = _filter_payload(full_payload, selected_spaces, args.metric)
    out_payload = {
        "metadata": {
            "run_dir": str(run_dir),
            "seed": int(seed),
            "source_result_json": str(result_json),
            "dataset": dataset,
            "model": model_name,
            "method": method,
            "optimizer": str(payload.get("optimizer", "")),
            "epochs": int(payload.get("epochs", 0) or 0),
            "known_classes": known_classes,
            "spaces": selected_spaces,
            "metrics": list(args.metric or []),
            "jacobian_n_dirs": int(args.jacobian_n_dirs),
            "jacobian_max_samples": int(args.jacobian_max_samples),
        }
    }
    out_payload.update(filtered)

    out_dir = run_dir / "geometric"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"geometric_seed_{seed}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute geometric metrics for saved OSR runs.")
    parser.add_argument("--run_dir", type=Path, required=True, help="Saved run directory containing model_weights/ and result_json/.")
    parser.add_argument("--seed", type=int, default=None, help="Specific seed to process; omit to process every checkpoint seed in the run.")
    parser.add_argument(
        "--spaces",
        nargs="+",
        default=["all"],
        help=(
            "Geometric sections to save: all, penultimate, logits, classifier, circuit. "
            "DINO sections are not part of all; request dino/dino_penultimate explicitly."
        ),
    )
    parser.add_argument(
        "--metric",
        action="append",
        default=[],
        help="Keep only these metric keys. Repeat to keep multiple keys. Omit to keep all metrics in the selected spaces.",
    )
    parser.add_argument("--datadir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--jacobian_n_dirs", type=int, default=16, help="Random input directions per sample for Jacobian effective rank.")
    parser.add_argument("--jacobian_max_samples", type=int, default=8, help="Known test samples used for Jacobian effective rank.")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"--run_dir is not a directory: {run_dir}")

    seed_list = _seed_files(run_dir, args.seed)
    if not seed_list:
        raise SystemExit(f"No model_seed_*.pt files found under {run_dir / 'model_weights'}")

    ok = 0
    fail = 0
    for seed in seed_list:
        try:
            out_path = _compute_geometric_for_seed(run_dir, seed, args)
            if out_path is None:
                fail += 1
            else:
                print(f"[ok] seed={seed} -> {out_path}")
                ok += 1
        except Exception as exc:
            fail += 1
            print(f"[fail] seed={seed}: {exc}")
            traceback.print_exc()

    print(f"Done. ok={ok} failed={fail}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

