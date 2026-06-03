"""
Build dataset-level consensus similarity from per-model aggregate JSON outputs.

Reads:
  <result_dir>/<dataset>/<model>/aggregate/{penultimate,logit,combined}_aggregate.json

Writes:
  <result_dir>/<dataset>/consensus/
    - penultimate_consensus.json
    - logit_consensus.json
    - combined_consensus.json
    - known_preset_rankings_consensus.json
    - consensus_meta.json
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def parse_str_list(text):
    if text is None:
        return []
    return [x.strip() for x in str(text).replace(",", " ").split() if x.strip()]


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def _offdiag_mean(matrix):
    if matrix.shape[0] <= 1:
        return 0.0
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    vals = matrix[mask]
    return float(np.mean(vals)) if vals.size else 0.0


def _split_metrics(sim_m, known_idx):
    n = int(sim_m.shape[0])
    known = sorted(int(x) for x in known_idx)
    known_set = set(known)
    unknown = [i for i in range(n) if i not in known_set]
    kk = sim_m[np.ix_(known, known)]
    known_internal_mean = _offdiag_mean(kk)
    if not unknown:
        return {
            "known_classes": known,
            "unknown_classes": [],
            "known_internal_mean": known_internal_mean,
            "unknown_to_known_mean": 0.0,
            "unknown_to_known_max_mean": 0.0,
            "hard_score": known_internal_mean * 0.1,
        }
    uk = sim_m[np.ix_(unknown, known)]
    unknown_to_known_mean = float(np.mean(uk)) if uk.size else 0.0
    unknown_to_known_max_mean = float(np.mean(np.max(uk, axis=1))) if uk.size else 0.0
    hard_score = (
        (0.10 * known_internal_mean)
        + (0.35 * unknown_to_known_mean)
        + (0.55 * unknown_to_known_max_mean)
    )
    return {
        "known_classes": known,
        "unknown_classes": unknown,
        "known_internal_mean": known_internal_mean,
        "unknown_to_known_mean": unknown_to_known_mean,
        "unknown_to_known_max_mean": unknown_to_known_max_mean,
        "hard_score": hard_score,
    }


def _recommended_known_counts(num_classes):
    counts = list(range(1, 10)) + [50, 100]
    return [k for k in counts if 1 <= k < int(num_classes)]


def _build_presets_for_k(sim_m, k, exhaustive_limit=20000, top_keep=30):
    n = int(sim_m.shape[0])
    total_combos = math.comb(n, k)
    rows = []
    mode = "greedy_approx"
    if total_combos <= exhaustive_limit:
        mode = "exhaustive"
        for combo in itertools.combinations(range(n), k):
            rows.append(_split_metrics(sim_m, combo))
        rows.sort(key=lambda r: r["hard_score"], reverse=True)
        hardest = rows[0]
        easiest = rows[-1]
        top_hard = rows[: min(top_keep, len(rows))]
        top_easy = list(reversed(rows[-min(top_keep, len(rows)) :]))
        return {
            "k_known": int(k),
            "mode": mode,
            "total_combinations": int(total_combos),
            "variant1_easy": easiest,
            "variant2_hard": hardest,
            "top_hard_ranked": top_hard,
            "top_easy_ranked": top_easy,
        }

    centrality = np.asarray(sim_m, dtype=np.float64).mean(axis=1)
    hard_known = np.argsort(-centrality)[:k].tolist()
    easy_known = np.argsort(centrality)[:k].tolist()
    return {
        "k_known": int(k),
        "mode": mode,
        "total_combinations": int(total_combos),
        "variant1_easy": _split_metrics(sim_m, easy_known),
        "variant2_hard": _split_metrics(sim_m, hard_known),
        "top_hard_ranked": [],
        "top_easy_ranked": [],
    }


def build_known_preset_rankings(sim_m):
    n = int(sim_m.shape[0])
    out = {
        "num_classes": n,
        "counts_requested": [1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 100],
        "counts_computed": _recommended_known_counts(n),
        "by_k": {},
    }
    for k in out["counts_computed"]:
        out["by_k"][f"{k}_known"] = _build_presets_for_k(sim_m, int(k))
    return out


def _load_matrix(path):
    payload = read_json(path)
    if not isinstance(payload, dict):
        return None
    mat = payload.get("matrix")
    if mat is None:
        return None
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return None
    return arr


def _discover_models(dataset_dir):
    out = []
    if not dataset_dir.exists():
        return out
    for p in sorted(dataset_dir.iterdir()):
        if not p.is_dir():
            continue
        if p.name.lower() in {"consensus"}:
            continue
        if (p / "aggregate").is_dir():
            out.append(p.name)
    return out


def build_dataset_consensus(result_dir, dataset, selected_models=None):
    dataset_dir = Path(result_dir) / dataset
    model_names = _discover_models(dataset_dir)
    if selected_models:
        selected = set(selected_models)
        model_names = [m for m in model_names if m in selected]
    if not model_names:
        print(f"[skip] {dataset}: no model aggregate folders found")
        return

    per_metric = {"penultimate": [], "logit": [], "combined": []}
    used_models = []
    dropped_models = []

    for model_name in model_names:
        agg_dir = dataset_dir / model_name / "aggregate"
        mats = {
            "penultimate": _load_matrix(agg_dir / "penultimate_aggregate.json"),
            "logit": _load_matrix(agg_dir / "logit_aggregate.json"),
            "combined": _load_matrix(agg_dir / "combined_aggregate.json"),
        }
        if any(v is None for v in mats.values()):
            dropped_models.append(model_name)
            continue
        shapes = {m.shape for m in mats.values()}
        if len(shapes) != 1:
            dropped_models.append(model_name)
            continue
        used_models.append(model_name)
        for metric_name, matrix in mats.items():
            per_metric[metric_name].append(matrix)

    if not used_models:
        print(f"[skip] {dataset}: no valid models with aggregate JSON matrices")
        return

    # Ensure all models share same class dimension.
    dims = {m.shape for mats in per_metric.values() for m in mats}
    if len(dims) != 1:
        print(f"[skip] {dataset}: class dimensions mismatch across models")
        return

    mean_metric = {
        metric_name: np.mean(np.stack(mats, axis=0), axis=0)
        for metric_name, mats in per_metric.items()
    }

    out_dir = dataset_dir / "consensus"
    write_json(
        out_dir / "penultimate_consensus.json",
        {"matrix": np.asarray(mean_metric["penultimate"], dtype=np.float64).round(8).tolist()},
    )
    write_json(
        out_dir / "logit_consensus.json",
        {"matrix": np.asarray(mean_metric["logit"], dtype=np.float64).round(8).tolist()},
    )
    write_json(
        out_dir / "combined_consensus.json",
        {"matrix": np.asarray(mean_metric["combined"], dtype=np.float64).round(8).tolist()},
    )
    write_json(
        out_dir / "known_preset_rankings_consensus.json",
        {
            "penultimate": build_known_preset_rankings(mean_metric["penultimate"]),
            "logit": build_known_preset_rankings(mean_metric["logit"]),
            "combined": build_known_preset_rankings(mean_metric["combined"]),
            "difficulty_definition": {
                "variant1": "easy (unknown classes dissimilar to known classes)",
                "variant2": "hard (unknown classes similar to known classes)",
            },
        },
    )
    write_json(
        out_dir / "consensus_meta.json",
        {
            "dataset": dataset,
            "models_used": used_models,
            "models_dropped": dropped_models,
            "num_models_used": len(used_models),
            "source_layout": "<result_dir>/<dataset>/<model>/aggregate/*_aggregate.json",
        },
    )
    print(f"[ok] {dataset}: consensus built from {len(used_models)} model(s)")


def main():
    parser = argparse.ArgumentParser(description="Build dataset-level similarity consensus from model aggregates.")
    parser.add_argument("--result_dir", type=str, default="similarity_result")
    parser.add_argument("--datasets", type=str, default="")
    parser.add_argument("--models", type=str, default="")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    if not result_dir.exists():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    datasets = parse_str_list(args.datasets)
    if not datasets:
        datasets = [p.name for p in sorted(result_dir.iterdir()) if p.is_dir()]
    selected_models = parse_str_list(args.models)

    for dataset in datasets:
        build_dataset_consensus(result_dir, dataset, selected_models=selected_models or None)


if __name__ == "__main__":
    main()
