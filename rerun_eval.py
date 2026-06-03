#!/usr/bin/env python3
"""
Re-run centralized OSR evaluation for every trained run under a results directory tree.

Discovers leaf experiment folders that contain model_weights/model_seed_*.pt, then invokes the same
pipeline as `main.py --eval_only` for each checkpoint seed (rewrites result_json and confusion_matrix).

Run from the project root so paths and experiments.workspaces resolve correctly.

If --result_root is omitted, it defaults to ``results`` and every subtree with checkpoints is re-evaluated.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path


def discover_run_dirs(result_root: Path) -> list[Path]:
    """Return sorted unique parent dirs of .../model_weights/ that contain at least one model_seed_*.pt."""
    result_root = result_root.resolve()
    if not result_root.is_dir():
        return []
    seen: set[Path] = set()
    out: list[Path] = []
    for mw in result_root.rglob("model_weights"):
        if not mw.is_dir():
            continue
        if not any(mw.glob("model_seed_*.pt")):
            continue
        parent = mw.parent.resolve()
        if parent not in seen:
            seen.add(parent)
            out.append(parent)
    out.sort(key=lambda p: str(p))
    return out


def parse_seed_from_checkpoint(path: Path) -> int | None:
    stem = path.stem  # model_seed_2
    if not stem.startswith("model_seed_"):
        return None
    try:
        return int(stem[len("model_seed_") :])
    except ValueError:
        return None


def _normalize_method_family(value: str) -> str:
    s = str(value or "").strip().lower()
    aliases = {
        "none": "basic",
        "basic": "basic",
        "pos": "positive",
        "positive": "positive",
        "negative": "negative",
        "combined": "combined",
    }
    return aliases.get(s, s)


def _infer_method_family(run_dir: Path, result_root: Path) -> str | None:
    try:
        rel = run_dir.resolve().relative_to(result_root.resolve())
    except Exception:
        return None
    parts = list(rel.parts)
    for part in parts:
        fam = _normalize_method_family(part)
        if fam in {"basic", "positive", "negative", "combined"}:
            return fam
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-evaluate all runs under a results folder (same as main.py --eval_only per seed)."
    )
    parser.add_argument(
        "--result_root",
        type=Path,
        default=Path("results"),
        help="Directory tree to search for .../model_weights/model_seed_*.pt (default: results — all subfolders).",
    )
    parser.add_argument("--datadir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--no_bls_evt",
        action="store_true",
        help="Skip BLS/EVT (and train_loader during eval); faster but fewer metrics.",
    )
    parser.add_argument("--dry_run", action="store_true", help="List runs and seeds only.")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many eval jobs (for testing).")
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="Exit on the first failed evaluation (default: keep going).",
    )
    parser.add_argument(
        "--method_family",
        type=str,
        default="all",
        choices=["all", "basic", "positive", "negative", "combined"],
        help="Only evaluate one top-level method family (basic=none, positive=pos, negative=negative, combined=combined).",
    )
    args_ns = parser.parse_args()

    continue_on_error = not args_ns.fail_fast

    runs = discover_run_dirs(args_ns.result_root)
    if not runs:
        print(f"No runs with model_weights/model_seed_*.pt under {args_ns.result_root.resolve()}", file=sys.stderr)
        return 1

    print(f"Found {len(runs)} run director(ies).")

    jobs: list[tuple[Path, int]] = []
    selected_family = _normalize_method_family(args_ns.method_family)
    for run_dir in runs:
        if selected_family != "all":
            run_family = _infer_method_family(run_dir, args_ns.result_root)
            if run_family != selected_family:
                continue
        mw = run_dir / "model_weights"
        for ckpt in sorted(mw.glob("model_seed_*.pt")):
            seed = parse_seed_from_checkpoint(ckpt)
            if seed is None:
                continue
            jobs.append((run_dir, seed))

    if args_ns.limit is not None:
        jobs = jobs[: args_ns.limit]

    print(f"Scheduled {len(jobs)} eval job(s).")

    if args_ns.dry_run:
        for run_dir, seed in jobs:
            print(f"  dry_run: seed={seed}  {run_dir}")
        return 0

    # Import after argparse so --help is fast
    from main import _run_eval_only, get_args

    n_ok, n_fail = 0, 0
    for i, (run_dir, seed) in enumerate(jobs, start=1):
        argv = [
            "--eval_only",
            "--run_dir",
            str(run_dir),
            "--init_seed",
            str(seed),
            "--datadir",
            args_ns.datadir,
            "--device",
            args_ns.device,
        ]
        if args_ns.no_bls_evt:
            argv.append("--no_bls_evt")
        try:
            eval_args = get_args(argv)
            print(f"[{i}/{len(jobs)}] eval run_dir={run_dir} seed={seed}")
            _run_eval_only(eval_args)
            n_ok += 1
        except SystemExit as e:
            print(f"FAILED (SystemExit {e.args}) run_dir={run_dir} seed={seed}", file=sys.stderr)
            n_fail += 1
            if not continue_on_error:
                return 2
        except Exception:
            print(f"FAILED run_dir={run_dir} seed={seed}", file=sys.stderr)
            traceback.print_exc()
            n_fail += 1
            if not continue_on_error:
                return 2

    print(f"Done. ok={n_ok} failed={n_fail}")
    return 0 if n_fail == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
