from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geometric.metrics.diversity import (
    compute_inter_class_image_diversity,
    compute_image_geometric_metrics,
    compute_semantic_inter_class_diversity,
    compute_semantic_geometric_metrics,
    compute_semantic_within_class_diversity,
    compute_within_class_image_diversity,
    discover_custom_model_runs,
    load_custom_model_embedding_backend,
    load_dino_embedding_backend,
    load_class_similarity_cache,
    save_class_similarity_cache,
)


def _iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _job_state_path() -> Path | None:
    raw = os.environ.get("OSR_SIM_JOB_STATE_PATH")
    return Path(raw) if raw else None


def _job_progress_path() -> Path | None:
    raw = os.environ.get("OSR_SIM_JOB_PROGRESS_PATH")
    return Path(raw) if raw else None


def _read_json(path: Path | None):
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_json(path: Path | None, payload) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        pass


def _merge_job_state(**updates) -> None:
    path = _job_state_path()
    if path is None:
        return
    cur = _read_json(path) or {}
    cur.update(updates)
    _write_json(path, cur)


def _publish_progress(payload: dict) -> None:
    if not isinstance(payload, dict):
        return
    _write_json(_job_progress_path(), payload)
    _merge_job_state(progress=payload, stage=payload.get("stage"), stage_label=payload.get("stage_label"))


def _job_start(args: argparse.Namespace) -> None:
    _merge_job_state(
        status="running",
        pid=os.getpid(),
        task=args.task,
        dataset=getattr(args, "dataset", None),
        split=getattr(args, "split", None),
        scope=getattr(args, "scope", None),
        model=getattr(args, "model", None),
        seed=getattr(args, "seed", None),
        started_at=_iso_now(),
        state_path=str(_job_state_path()) if _job_state_path() else None,
        progress_path=str(_job_progress_path()) if _job_progress_path() else None,
    )


def _job_finish(status: str, *, error: str | None = None) -> None:
    updates = {"status": status, "ended_at": _iso_now()}
    if error:
        updates["error"] = error
    _merge_job_state(**updates)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Background task runner for class-similarity dashboard jobs.")
    parser.add_argument("--task", required=True, choices=["image_space", "semantic_dino", "custom_metrics"])
    parser.add_argument("--scope", default="both", choices=["within", "inter", "geometry", "both"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--datadir", default="./data")
    parser.add_argument("--max_images_per_class", type=int, default=128)
    parser.add_argument("--fourier_low_freq_size", type=int, default=4)
    parser.add_argument("--lab_bins_per_channel", type=int, default=8)
    parser.add_argument("--lab_pair_samples", type=int, default=512)
    parser.add_argument("--rng_seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--pairwise_target_samples", type=int, default=250)
    parser.add_argument("--within_pairwise_target_samples", type=int, default=500)
    parser.add_argument("--pairwise_rng_seed", type=int, default=0)
    parser.add_argument(
        "--semantic_scope",
        action="append",
        choices=["within", "inter", "geometry", "all"],
        default=[],
        help="Semantic metric groups to recompute. Repeat for multiple groups. Default is all groups.",
    )
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--custom_method", default="none")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--result_root", default="geometry_results/diversity")
    parser.add_argument("--run_dir")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _use_train(args: argparse.Namespace) -> bool:
    return str(args.split).strip().lower() == "train"


def _semantic_scopes(args: argparse.Namespace, allowed: tuple[str, ...]) -> set[str]:
    raw = [str(v).strip().lower() for v in (getattr(args, "semantic_scope", None) or []) if str(v).strip()]
    allowed_set = set(allowed)
    if not raw or "all" in raw:
        return set(allowed_set)
    selected = {v for v in raw if v in allowed_set}
    return selected or set(allowed_set)


def _inter_anchor_ids(dataset_key: str):
    key = str(dataset_key).strip().lower()
    return list(range(10)) if key in ("cifar10-to-cifar100", "mnist-to-emnist") else None


def _inter_candidate_ids(dataset_key: str):
    key = str(dataset_key).strip().lower()
    if key == "cifar10-to-cifar100":
        return list(range(10, 110))
    if key == "mnist-to-emnist":
        return list(range(10, 36))
    return None


def _inter_compute_dataset_key(dataset_key: str) -> str:
    key = str(dataset_key).strip().lower()
    if key in ("cifar100", "cifar10-100", "cifar10+cifar100"):
        return "cifar10-to-cifar100"
    if key in ("mnist-emnist", "mnist+emnist"):
        return "mnist-to-emnist"
    return str(dataset_key)


SEMANTIC_INTER_CACHE_VERSION = "classifier_weight_projection_v3"
SEMANTIC_WITHIN_CACHE_VERSION = "within_pairwise_v1"
SEMANTIC_GEOMETRY_CACHE_VERSION = "twonn_density_purity_margin_pairshare_v2"
SEMANTIC_GEOMETRY_DENSITY_K = 10
SEMANTIC_GEOMETRY_PURITY_KS = (5, 10, 20)
SEMANTIC_GEOMETRY_MARGIN_K = 10
SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS = 128


def _saved_custom_method_label(method: str) -> str:
    text = str(method or "none").strip()
    if text == "openmix_bank":
        return "negative"
    if text == "openmix_bank_ra":
        return "combined"
    return text


def _run_image_space(args: argparse.Namespace) -> None:
    _job_start(args)
    inter_dataset = _inter_compute_dataset_key(args.dataset)
    within_key = {
        "dataset_keys": [args.dataset],
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "fourier_low_freq_size": int(args.fourier_low_freq_size),
        "lab_bins_per_channel": int(args.lab_bins_per_channel),
        "lab_pair_samples": int(args.lab_pair_samples),
        "rng_seed": int(args.rng_seed),
    }
    inter_key = {
        "dataset_key": inter_dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "fourier_low_freq_size": int(args.fourier_low_freq_size),
        "lab_bins_per_channel": int(args.lab_bins_per_channel),
    }
    geometry_key = {
        "dataset_key": args.dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "source_kind": "image",
        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        "margin_rng_seed": int(args.rng_seed),
        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
    }
    datadir = Path(args.datadir)
    if args.scope in ("within", "both"):
        if args.recompute or load_class_similarity_cache("image_within", within_key) is None:
            _merge_job_state(stage="within", stage_label="Within class")
            print("Computing within-class image-space diversity...", flush=True)
            print(
                "Settings: "
                f"dataset={args.dataset} split={args.split} "
                f"max_images_per_class={'all' if int(args.max_images_per_class) <= 0 else int(args.max_images_per_class)} "
                f"lab_pair_samples={'all' if int(args.lab_pair_samples) <= 0 else int(args.lab_pair_samples)}",
                flush=True,
            )

            def _progress(**info):
                payload = {
                    "task": args.task,
                    "stage": "within",
                    "stage_label": "Within class",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "lab_pair_target": int(info.get("lab_pair_target", 0) or 0),
                    "lab_all_possible_pairs": int(info.get("lab_all_possible_pairs", 0) or 0),
                    "max_images_per_class": int(args.max_images_per_class),
                }
                _publish_progress(payload)

            within_rows = compute_within_class_image_diversity(
                datadir,
                [args.dataset],
                use_train=_use_train(args),
                max_images_per_class=args.max_images_per_class,
                fourier_low_freq_size=args.fourier_low_freq_size,
                lab_bins_per_channel=args.lab_bins_per_channel,
                lab_pair_samples=args.lab_pair_samples,
                rng_seed=args.rng_seed,
                progress_callback=_progress,
            )
            path = save_class_similarity_cache("image_within", within_key, within_rows)
            print(f"Saved within-class cache: {path}", flush=True)
        else:
            print("Within-class image-space cache already present; skipping.", flush=True)
    if args.scope in ("inter", "both") and (args.recompute or load_class_similarity_cache("image_inter", inter_key) is None):
        _merge_job_state(stage="inter", stage_label="Inter class")
        print("Computing inter-class image-space diversity...", flush=True)
        inter_rows = compute_inter_class_image_diversity(
            datadir,
            inter_dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            fourier_low_freq_size=args.fourier_low_freq_size,
            lab_bins_per_channel=args.lab_bins_per_channel,
            anchor_class_ids=_inter_anchor_ids(inter_dataset),
            candidate_class_ids=_inter_candidate_ids(inter_dataset),
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "inter",
                    "stage_label": "Inter class",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "max_images_per_class": int(args.max_images_per_class),
                }
            ),
        )
        path = save_class_similarity_cache("image_inter", inter_key, inter_rows)
        print(f"Saved inter-class cache: {path}", flush=True)
    elif args.scope in ("inter", "both"):
        print("Inter-class image-space cache already present; skipping.", flush=True)
    if args.scope in ("geometry", "both") and (args.recompute or load_class_similarity_cache("image_geometry", geometry_key) is None):
        _merge_job_state(stage="geometry", stage_label="Image geometry")
        print("Computing image-space neighborhood geometry...", flush=True)
        geometry_rows = compute_image_geometric_metrics(
            datadir,
            args.dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            density_k=int(SEMANTIC_GEOMETRY_DENSITY_K),
            purity_ks=tuple(int(k) for k in SEMANTIC_GEOMETRY_PURITY_KS),
            margin_k=int(SEMANTIC_GEOMETRY_MARGIN_K),
            margin_anchor_samples_per_class=int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
            margin_rng_seed=int(args.rng_seed),
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "geometry",
                    "stage_label": "Image geometry",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                }
            ),
        )
        path = save_class_similarity_cache("image_geometry", geometry_key, geometry_rows)
        print(f"Saved image geometry cache: {path}", flush=True)
    elif args.scope in ("geometry", "both"):
        print("Image geometry cache already present; skipping.", flush=True)
    _job_finish("completed")


def _run_semantic_dino(args: argparse.Namespace) -> None:
    _job_start(args)
    selected_scopes = _semantic_scopes(args, ("within", "inter", "geometry"))
    inter_dataset = _inter_compute_dataset_key(args.dataset)
    within_key = {
        "dataset_key": args.dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "batch_size": int(args.batch_size),
        "source_kind": "dino",
        "pairwise_target_samples": int(args.within_pairwise_target_samples),
        "pairwise_rng_seed": int(args.pairwise_rng_seed),
        "metrics_version": SEMANTIC_WITHIN_CACHE_VERSION,
    }
    inter_key = {
        "dataset_key": inter_dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "batch_size": int(args.batch_size),
        "source_kind": "dino",
        "pairwise_target_samples": int(args.pairwise_target_samples),
        "pairwise_rng_seed": int(args.pairwise_rng_seed),
        "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
    }
    geometry_key = {
        "dataset_key": args.dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "batch_size": int(args.batch_size),
        "source_kind": "dino",
        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        "margin_rng_seed": int(args.pairwise_rng_seed),
        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
    }
    datadir = Path(args.datadir)
    backend = None
    if "within" in selected_scopes and (args.recompute or load_class_similarity_cache("semantic_within", within_key) is None):
        _merge_job_state(stage="within", stage_label="Within class")
        print("Loading DINOv2 backend...")
        backend = backend or load_dino_embedding_backend(device=args.device)
        print("Computing within-class semantic diversity...")
        within_rows = compute_semantic_within_class_diversity(
            datadir,
            args.dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            batch_size=args.batch_size,
            backend=backend,
            pairwise_target_samples=int(args.within_pairwise_target_samples),
            pairwise_rng_seed=int(args.pairwise_rng_seed),
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "within",
                    "stage_label": "Within class",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                    "batch_size": int(args.batch_size),
                }
            ),
        )
        path = save_class_similarity_cache("semantic_within", within_key, within_rows)
        print(f"Saved within-class cache: {path}")
    elif "within" in selected_scopes:
        print("Within-class DINO semantic cache already present; skipping.")
    if "inter" in selected_scopes and (args.recompute or load_class_similarity_cache("semantic_inter", inter_key) is None):
        _merge_job_state(stage="inter", stage_label="Inter class")
        backend = backend or load_dino_embedding_backend(device=args.device)
        print("Computing inter-class semantic diversity...")
        inter_rows = compute_semantic_inter_class_diversity(
            datadir,
            inter_dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            batch_size=args.batch_size,
            backend=backend,
            anchor_class_ids=_inter_anchor_ids(inter_dataset),
            candidate_class_ids=_inter_candidate_ids(inter_dataset),
            pairwise_target_samples=int(args.pairwise_target_samples),
            pairwise_rng_seed=int(args.pairwise_rng_seed),
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "inter",
                    "stage_label": "Inter class",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                    "batch_size": int(args.batch_size),
                }
            ),
        )
        path = save_class_similarity_cache("semantic_inter", inter_key, inter_rows)
        print(f"Saved inter-class cache: {path}")
    elif "inter" in selected_scopes:
        print("Inter-class DINO semantic cache already present; skipping.")
    if "geometry" in selected_scopes and (args.recompute or load_class_similarity_cache("semantic_geometry", geometry_key) is None):
        _merge_job_state(stage="geometry", stage_label="Embedding geometry")
        backend = backend or load_dino_embedding_backend(device=args.device)
        print("Computing DINO embedding geometry metrics...")
        geometry_rows = compute_semantic_geometric_metrics(
            datadir,
            args.dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            batch_size=args.batch_size,
            backend=backend,
            density_k=int(SEMANTIC_GEOMETRY_DENSITY_K),
            purity_ks=tuple(int(k) for k in SEMANTIC_GEOMETRY_PURITY_KS),
            margin_k=int(SEMANTIC_GEOMETRY_MARGIN_K),
            margin_anchor_samples_per_class=int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
            margin_rng_seed=int(args.pairwise_rng_seed),
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "geometry",
                    "stage_label": "Embedding geometry",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                    "batch_size": int(args.batch_size),
                }
            ),
        )
        path = save_class_similarity_cache("semantic_geometry", geometry_key, geometry_rows)
        print(f"Saved DINO embedding geometry cache: {path}")
    elif "geometry" in selected_scopes:
        print("DINO embedding geometry cache already present; skipping.")
    _job_finish("completed")


def _run_custom_metrics(args: argparse.Namespace) -> None:
    _job_start(args)
    selected_scopes = _semantic_scopes(args, ("within", "inter", "geometry"))
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        if not args.model:
            raise ValueError("--model is required when --run_dir is not provided")
        matches = [
            row
            for row in discover_custom_model_runs(Path(args.result_root))
            if str(row.get("dataset")) == str(args.dataset)
            and str(row.get("model")) == str(args.model)
            and str(row.get("method")) == _saved_custom_method_label(args.custom_method)
            and int(args.seed) in [int(s) for s in row.get("seeds", [])]
        ]
        if not matches:
            _job_finish("failed", error="No matching saved custom checkpoint was discovered.")
            raise RuntimeError("No matching saved custom checkpoint was discovered.")
        matches.sort(key=lambda row: Path(row["run_dir"]).stat().st_mtime, reverse=True)
        run_dir = Path(matches[0]["run_dir"])
    print(f"Using run directory: {run_dir}")
    backend = load_custom_model_embedding_backend(run_dir, args.seed, device=args.device)
    inter_dataset = _inter_compute_dataset_key(args.dataset)
    if str(args.dataset).strip().lower() == "cifar10+cifar100":
        inter_dataset = "cifar10-to-cifar100"
    elif str(args.dataset).strip().lower() == "mnist+emnist":
        inter_dataset = "mnist-to-emnist"
    include_unknown_head = bool(backend.get("has_unknown_head") and inter_dataset == "cifar10-to-cifar100")
    within_key = {
        "dataset_key": args.dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "batch_size": int(args.batch_size),
        "source_kind": "custom",
        "run_dir": str(run_dir),
        "seed": int(args.seed),
        "pairwise_target_samples": int(args.within_pairwise_target_samples),
        "pairwise_rng_seed": int(args.pairwise_rng_seed),
        "metrics_version": SEMANTIC_WITHIN_CACHE_VERSION,
    }
    inter_key = {
        "dataset_key": inter_dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "batch_size": int(args.batch_size),
        "source_kind": "custom",
        "run_dir": str(run_dir),
        "seed": int(args.seed),
        "pairwise_target_samples": int(args.pairwise_target_samples),
        "pairwise_rng_seed": int(args.pairwise_rng_seed),
        "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
        "include_unknown_head": bool(include_unknown_head),
    }
    geometry_key = {
        "dataset_key": args.dataset,
        "use_train": _use_train(args),
        "max_images_per_class": int(args.max_images_per_class),
        "batch_size": int(args.batch_size),
        "source_kind": "custom",
        "run_dir": str(run_dir),
        "seed": int(args.seed),
        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        "margin_rng_seed": int(args.pairwise_rng_seed),
        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
    }

    if "within" in selected_scopes:
        _merge_job_state(stage="within", stage_label="Custom embeddings: within")
        print("Computing custom semantic within-class diversity...")
        within_rows = compute_semantic_within_class_diversity(
            Path(args.datadir),
            args.dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            batch_size=args.batch_size,
            backend=backend,
            pairwise_target_samples=int(args.within_pairwise_target_samples),
            pairwise_rng_seed=int(args.pairwise_rng_seed),
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "within",
                    "stage_label": "Custom embeddings: within",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                    "batch_size": int(args.batch_size),
                }
            ),
        )
        path = save_class_similarity_cache("semantic_within", within_key, within_rows)
        print(f"Saved within-class custom semantic cache: {path}")

    if "inter" in selected_scopes:
        _merge_job_state(stage="inter", stage_label="Custom embeddings: inter")
        print("Computing custom semantic inter-class diversity...")
        inter_rows = compute_semantic_inter_class_diversity(
            Path(args.datadir),
            inter_dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            batch_size=args.batch_size,
            backend=backend,
            anchor_class_ids=_inter_anchor_ids(inter_dataset),
            candidate_class_ids=list((_inter_candidate_ids(inter_dataset) or [])) + ([110] if include_unknown_head else []),
            pairwise_target_samples=int(args.pairwise_target_samples),
            pairwise_rng_seed=int(args.pairwise_rng_seed),
            extra_class_embeddings={110: backend.get("unknown_head_vector")} if include_unknown_head and backend.get("unknown_head_vector") is not None else None,
            extra_class_names={110: "unknown head"} if include_unknown_head and backend.get("unknown_head_vector") is not None else None,
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "inter",
                    "stage_label": "Custom embeddings: inter",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                    "batch_size": int(args.batch_size),
                }
            ),
        )
        path = save_class_similarity_cache("semantic_inter", inter_key, inter_rows)
        print(f"Saved inter-class custom semantic cache: {path}")
    if "geometry" in selected_scopes:
        _merge_job_state(stage="geometry", stage_label="Custom embeddings: geometry")
        print("Computing custom penultimate neighborhood geometry...")
        geometry_rows = compute_semantic_geometric_metrics(
            Path(args.datadir),
            args.dataset,
            use_train=_use_train(args),
            max_images_per_class=args.max_images_per_class,
            batch_size=args.batch_size,
            backend=backend,
            density_k=int(SEMANTIC_GEOMETRY_DENSITY_K),
            purity_ks=tuple(int(k) for k in SEMANTIC_GEOMETRY_PURITY_KS),
            margin_k=int(SEMANTIC_GEOMETRY_MARGIN_K),
            margin_anchor_samples_per_class=int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
            margin_rng_seed=int(args.pairwise_rng_seed),
            include_intrinsic_dimension=False,
            progress_callback=lambda **info: _publish_progress(
                {
                    "task": args.task,
                    "stage": "geometry",
                    "stage_label": "Custom embeddings: geometry",
                    "dataset_key": info.get("dataset_key"),
                    "class_index": int(info.get("class_index", 0) or 0),
                    "class_position": int(info.get("class_position", 0) or 0),
                    "class_total": int(info.get("class_total", 0) or 0),
                    "sample_count": int(info.get("sample_count", 0) or 0),
                    "source_kind": info.get("source_kind"),
                    "batch_size": int(args.batch_size),
                }
            ),
        )
        path = save_class_similarity_cache("semantic_geometry", geometry_key, geometry_rows)
        print(f"Saved custom embedding geometry cache: {path}")
    _job_finish("completed")


def main() -> None:
    args = _parse_args()
    try:
        if args.task == "image_space":
            _run_image_space(args)
        elif args.task == "semantic_dino":
            _run_semantic_dino(args)
        else:
            _run_custom_metrics(args)
    except Exception as exc:
        _job_finish("failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
