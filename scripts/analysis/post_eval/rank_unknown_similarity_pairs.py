from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[3]
OUT = REPO / ".tmp_analysis" / "post_eval_main_correlations"


def ranked_pairs(dataset: str, model: str = "SimpleCNN4") -> pd.DataFrame:
    frames = []
    base = REPO / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("pair_rows") or []
        if not rows:
            continue
        label = str(rows[0].get("source_label") or "")
        parts = label.replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(parts) != 2 or parts[0].strip() != model or not parts[1].isdigit():
            continue
        if rows[0].get("dataset") != dataset:
            continue
        df = pd.DataFrame(rows)
        df["embedding_seed"] = int(parts[1])
        frames.append(df)
    if not frames:
        raise RuntimeError(f"No rows for {dataset} / {model}")
    raw = pd.concat(frames, ignore_index=True)
    raw["centroid_cosine"] = np.cos(pd.to_numeric(raw["angular_distance"], errors="coerce"))
    raw["pairwise_cosine"] = np.cos(pd.to_numeric(raw["pairwise_angular_distance"], errors="coerce"))
    grouped = raw.groupby(
        ["class_index", "class_label", "other_class_index", "other_class_label"], as_index=False
    ).agg(
        centroid_cosine=("centroid_cosine", "mean"),
        centroid_cosine_sd=("centroid_cosine", "std"),
        pairwise_cosine=("pairwise_cosine", "mean"),
        pairwise_cosine_sd=("pairwise_cosine", "std"),
        euclidean_distance=("euclidean_distance", "mean"),
        pairwise_euclidean_distance=("pairwise_euclidean_distance", "mean"),
        embedding_seeds=("embedding_seed", "nunique"),
    )
    grouped = grouped.sort_values("centroid_cosine", ascending=False).reset_index(drop=True)
    grouped["rank_high_to_low"] = grouped.index + 1
    return grouped


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset in ["mnist-to-emnist", "cifar10-to-cifar100"]:
        df = ranked_pairs(dataset)
        df.to_csv(OUT / f"{dataset}_simplecnn4_unknown_similarity_pairs.csv", index=False)
        print(f"\n{dataset} TOP 15")
        print(
            df.head(15)[
                [
                    "rank_high_to_low",
                    "class_label",
                    "other_class_label",
                    "centroid_cosine",
                    "centroid_cosine_sd",
                    "pairwise_cosine",
                    "euclidean_distance",
                ]
            ].round(4).to_string(index=False)
        )
        print(f"\n{dataset} BOTTOM 15")
        print(
            df.tail(15).sort_values("centroid_cosine", ascending=True)[
                [
                    "rank_high_to_low",
                    "class_label",
                    "other_class_label",
                    "centroid_cosine",
                    "centroid_cosine_sd",
                    "pairwise_cosine",
                    "euclidean_distance",
                ]
            ].round(4).to_string(index=False)
        )


if __name__ == "__main__":
    main()
