from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[3]
OUT = REPO / ".tmp_analysis" / "post_eval_main_correlations"


def load_pairs(dataset: str) -> pd.DataFrame:
    frames = []
    base = REPO / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("pair_rows") or []
        if not rows:
            continue
        label = str(rows[0].get("source_label") or "")
        parts = label.replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(parts) != 2 or parts[0].strip() != "SimpleCNN4" or rows[0].get("dataset") != dataset:
            continue
        df = pd.DataFrame(rows)
        df["embedding_seed"] = int(parts[1])
        frames.append(df)
    if not frames:
        raise RuntimeError(f"No SimpleCNN4 custom cache for {dataset}")
    out = pd.concat(frames, ignore_index=True)
    out["class_index"] = pd.to_numeric(out["class_index"], errors="coerce").astype(int)
    out["other_class_index"] = pd.to_numeric(out["other_class_index"], errors="coerce").astype(int)
    out["centroid_cosine"] = np.cos(pd.to_numeric(out["angular_distance"], errors="coerce"))
    out["pairwise_cosine"] = np.cos(pd.to_numeric(out["pairwise_angular_distance"], errors="coerce"))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    within = load_pairs("mnist")
    unknown = load_pairs("mnist-to-emnist")

    w = within[within["class_index"] != within["other_class_index"]].copy()
    # Cache contains directed rows; average each digit over all other digits.
    known = w.groupby("class_index", as_index=False).agg(
        mean_known_similarity=("centroid_cosine", "mean"),
        mean_known_pairwise_similarity=("pairwise_cosine", "mean"),
        max_known_similarity=("centroid_cosine", "max"),
        min_known_similarity=("centroid_cosine", "min"),
        known_pairs=("centroid_cosine", "size"),
    ).rename(columns={"class_index": "digit"})

    u = unknown[unknown["other_class_index"].between(10, 35)].copy()
    unk = u.groupby("class_index", as_index=False).agg(
        mean_unknown_similarity=("centroid_cosine", "mean"),
        mean_unknown_pairwise_similarity=("pairwise_cosine", "mean"),
        max_unknown_similarity=("centroid_cosine", "max"),
        min_unknown_similarity=("centroid_cosine", "min"),
        closest_letter=("other_class_label", lambda s: s.iloc[u.loc[s.index, "centroid_cosine"].argmax()]),
        farthest_letter=("other_class_label", lambda s: s.iloc[u.loc[s.index, "centroid_cosine"].argmin()]),
        unknown_pairs=("centroid_cosine", "size"),
    ).rename(columns={"class_index": "digit"})

    out = known.merge(unk, on="digit", how="outer").sort_values("digit")
    out["unknown_rank_high"] = out["mean_unknown_similarity"].rank(ascending=False, method="min").astype(int)
    out["known_rank_high"] = out["mean_known_similarity"].rank(ascending=False, method="min").astype(int)
    out["unknown_minus_known"] = out["mean_unknown_similarity"] - out["mean_known_similarity"]
    out["unknown_minus_known_rank_high"] = out["unknown_minus_known"].rank(ascending=False, method="min").astype(int)
    out = out[
        [
            "digit",
            "unknown_rank_high",
            "mean_unknown_similarity",
            "closest_letter",
            "farthest_letter",
            "known_rank_high",
            "mean_known_similarity",
            "max_known_similarity",
            "unknown_minus_known",
            "unknown_minus_known_rank_high",
            "mean_unknown_pairwise_similarity",
            "mean_known_pairwise_similarity",
        ]
    ]
    out.to_csv(OUT / "mnist_digit_known_unknown_similarity_ranking.csv", index=False)
    print(out.round(4).to_string(index=False))
    print("\nBY UNKNOWN RANK")
    print(out.sort_values("unknown_rank_high").round(4).to_string(index=False))
    print("\nBY KNOWN RANK")
    print(out.sort_values("known_rank_high").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
