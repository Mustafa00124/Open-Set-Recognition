from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO = Path(__file__).resolve().parents[3]
OUT = REPO / ".tmp_analysis" / "post_eval_main_correlations"

POOLS = {
    "A": list(range(10)),
    "B": [3, 5],
    "C": [8, 9],
    "D": [3, 9],
    "E": [1, 3],
    "F": [6, 7],
    "G": [3, 4],
    "H": [3, 5, 7],
    "I": [7, 8, 9],
    "J": [3, 7, 9],
    "K": [1, 3, 7],
    "L": [3, 4, 7],
    "M": [3, 4, 5],
    "N": [4, 8, 9],
    "O": [3, 4, 9],
    "P": [1, 3, 4],
    "Q": [4, 6, 7],
    "R": [3, 5, 8],
    "S": [3, 8, 9],
    "T": [1, 3, 8],
    "U": [6, 7, 8],
    "V": [3, 4, 8],
}
VARIANT_SAMPLES = {"1": 4800, "2": 2000, "3": 800, "4": 100}


def load_snapshot() -> pd.DataFrame:
    df = pd.read_pickle(REPO / "dashboard" / "cache" / "results" / "snapshots" / "main_experiments.pkl")
    df = df[(df["dataset"] == "mnist-emnist") & (df["method"] == "none")].copy()
    df["sample_count"] = df["pool_variant"].astype(str).map(VARIANT_SAMPLES)
    df["auroc"] = pd.to_numeric(df["auroc"], errors="coerce")
    df["csa"] = pd.to_numeric(df["cs_accuracy"], errors="coerce")
    return df


def digit_unknown_similarity() -> pd.DataFrame:
    frames = []
    base = REPO / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("pair_rows") or []
        if not rows:
            continue
        label = str(rows[0].get("source_label") or "")
        parts = label.replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(parts) != 2 or parts[0].strip() != "SimpleCNN4" or rows[0].get("dataset") != "mnist-to-emnist":
            continue
        df = pd.DataFrame(rows)
        df["embedding_seed"] = int(parts[1])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["digit"] = pd.to_numeric(raw["class_index"], errors="coerce").astype(int)
    raw["letter"] = pd.to_numeric(raw["other_class_index"], errors="coerce").astype(int)
    raw = raw[raw["letter"].between(10, 35)].copy()
    raw["similarity"] = np.cos(pd.to_numeric(raw["angular_distance"], errors="coerce"))
    out = raw.groupby("digit", as_index=False).agg(
        added_digit_unknown_similarity=("similarity", "mean"),
        similarity_sd=("similarity", "std"),
        pairs=("similarity", "size"),
    )
    out = out.rename(columns={"digit": "added_digit"})
    # Tertiles over the 10 candidate digits.
    out["similarity_rank"] = out["added_digit_unknown_similarity"].rank(method="first")
    out["similarity_bin"] = pd.qcut(out["similarity_rank"], q=3, labels=["Low", "Medium", "High"])
    return out


def digit_pair_known_similarity() -> pd.DataFrame:
    frames = []
    base = REPO / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("pair_rows") or []
        if not rows:
            continue
        label = str(rows[0].get("source_label") or "")
        parts = label.replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(parts) != 2 or parts[0].strip() != "SimpleCNN4" or rows[0].get("dataset") != "mnist":
            continue
        df = pd.DataFrame(rows)
        df["embedding_seed"] = int(parts[1])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["digit_a"] = pd.to_numeric(raw["class_index"], errors="coerce").astype(int)
    raw["digit_b"] = pd.to_numeric(raw["other_class_index"], errors="coerce").astype(int)
    raw = raw[raw["digit_a"] != raw["digit_b"]].copy()
    raw["similarity"] = np.cos(pd.to_numeric(raw["angular_distance"], errors="coerce"))
    raw["pairwise_similarity"] = np.cos(pd.to_numeric(raw["pairwise_angular_distance"], errors="coerce"))
    raw["lo"] = raw[["digit_a", "digit_b"]].min(axis=1)
    raw["hi"] = raw[["digit_a", "digit_b"]].max(axis=1)
    return raw.groupby(["lo", "hi"], as_index=False).agg(
        known_pair_similarity=("similarity", "mean"),
        known_pair_pairwise_similarity=("pairwise_similarity", "mean"),
        known_pair_similarity_sd=("similarity", "std"),
    )


def add_parent_similarity(interventions: pd.DataFrame, known_pairs: pd.DataFrame) -> pd.DataFrame:
    lookup = {
        (int(row.lo), int(row.hi)): row
        for row in known_pairs.itertuples(index=False)
    }
    rows = []
    for row in interventions.to_dict("records"):
        parent = [int(x) for x in str(row["pair_digits"]).split(",")]
        added = int(row["added_digit"])
        vals = []
        pairwise_vals = []
        for digit in parent:
            key = tuple(sorted((digit, added)))
            item = lookup.get(key)
            if item is not None:
                vals.append(float(item.known_pair_similarity))
                pairwise_vals.append(float(item.known_pair_pairwise_similarity))
        out = dict(row)
        out["added_to_parent_similarity"] = float(np.mean(vals)) if vals else np.nan
        out["added_to_parent_pairwise_similarity"] = float(np.mean(pairwise_vals)) if pairwise_vals else np.nan
        out["unknown_minus_parent_similarity"] = out["added_digit_unknown_similarity"] - out["added_to_parent_similarity"]
        rows.append(out)
    return pd.DataFrame(rows)


def pool_unknown_similarity_from_digits(digit_sim: pd.DataFrame) -> dict[tuple[int, ...], float]:
    lookup = {
        int(row.added_digit): float(row.added_digit_unknown_similarity)
        for row in digit_sim.itertuples(index=False)
    }
    out = {}
    for pool_classes in {tuple(sorted(v)) for v in POOLS.values()}:
        vals = [lookup[d] for d in pool_classes if d in lookup]
        out[pool_classes] = float(np.mean(vals)) if vals else np.nan
    return out


def add_pool_unknown_context(interventions: pd.DataFrame, digit_sim: pd.DataFrame) -> pd.DataFrame:
    pool_unknown = pool_unknown_similarity_from_digits(digit_sim)
    rows = []
    for row in interventions.to_dict("records"):
        pair_digits = tuple(int(x) for x in str(row["pair_digits"]).split(","))
        trio_digits = tuple(int(x) for x in str(row["trio_digits"]).split(","))
        out = dict(row)
        out["parent_pair_unknown_similarity"] = pool_unknown.get(tuple(sorted(pair_digits)), np.nan)
        out["trio_unknown_similarity"] = pool_unknown.get(tuple(sorted(trio_digits)), np.nan)
        out["delta_pool_unknown_similarity"] = out["trio_unknown_similarity"] - out["parent_pair_unknown_similarity"]
        rows.append(out)
    return pd.DataFrame(rows)


def intervention_pairs() -> pd.DataFrame:
    pair_pools = {p: set(v) for p, v in POOLS.items() if len(v) == 2}
    trio_pools = {p: set(v) for p, v in POOLS.items() if len(v) == 3}
    rows = []
    for pair_pool, pair_classes in pair_pools.items():
        for trio_pool, trio_classes in trio_pools.items():
            if pair_classes < trio_classes and len(trio_classes - pair_classes) == 1:
                added = list(trio_classes - pair_classes)[0]
                rows.append(
                    {
                        "pair_pool": pair_pool,
                        "pair_digits": ",".join(map(str, sorted(pair_classes))),
                        "trio_pool": trio_pool,
                        "trio_digits": ",".join(map(str, sorted(trio_classes))),
                        "added_digit": int(added),
                    }
                )
    return pd.DataFrame(rows).sort_values(["pair_pool", "added_digit", "trio_pool"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    perf = load_snapshot().groupby(["pool_base", "pool_variant", "sample_count"], as_index=False).agg(
        auroc=("auroc", "mean"),
        csa=("csa", "mean"),
        runs=("json_path", "count"),
    )
    digit_sim = digit_unknown_similarity()
    known_pair_sim = digit_pair_known_similarity()
    interventions = intervention_pairs().merge(digit_sim, on="added_digit", how="left", validate="many_to_one")
    interventions = add_parent_similarity(interventions, known_pair_sim)
    interventions = add_pool_unknown_context(interventions, digit_sim)

    rows = []
    for item in interventions.to_dict("records"):
        pair = perf[perf["pool_base"] == item["pair_pool"]].copy()
        trio = perf[perf["pool_base"] == item["trio_pool"]].copy()
        merged = pair.merge(trio, on=["pool_variant", "sample_count"], suffixes=("_pair", "_trio"))
        for row in merged.to_dict("records"):
            rows.append(
                {
                    **item,
                    "pool_variant": row["pool_variant"],
                    "sample_count": int(row["sample_count"]),
                    "pair_auroc": row["auroc_pair"],
                    "trio_auroc": row["auroc_trio"],
                    "delta_auroc": row["auroc_trio"] - row["auroc_pair"],
                    "pair_csa": row["csa_pair"],
                    "trio_csa": row["csa_trio"],
                    "delta_csa": row["csa_trio"] - row["csa_pair"],
                }
            )
    deltas = pd.DataFrame(rows)

    summary = deltas.groupby(["similarity_bin"], observed=True, as_index=False).agg(
        interventions=("pair_pool", "count"),
        mean_delta_auroc=("delta_auroc", "mean"),
        median_delta_auroc=("delta_auroc", "median"),
        auroc_positive_rate=("delta_auroc", lambda s: float((s > 0).mean())),
        mean_delta_csa=("delta_csa", "mean"),
        median_delta_csa=("delta_csa", "median"),
        csa_positive_rate=("delta_csa", lambda s: float((s > 0).mean())),
    )
    by_variant = deltas.groupby(["sample_count", "similarity_bin"], observed=True, as_index=False).agg(
        interventions=("pair_pool", "count"),
        mean_delta_auroc=("delta_auroc", "mean"),
        auroc_positive_rate=("delta_auroc", lambda s: float((s > 0).mean())),
        mean_delta_csa=("delta_csa", "mean"),
        csa_positive_rate=("delta_csa", lambda s: float((s > 0).mean())),
    ).sort_values(["sample_count", "similarity_bin"], ascending=[False, True])
    intervention_mean = deltas.groupby(
            [
                "pair_pool",
                "pair_digits",
                "trio_pool",
                "trio_digits",
                "added_digit",
                "added_digit_unknown_similarity",
                "parent_pair_unknown_similarity",
                "trio_unknown_similarity",
                "delta_pool_unknown_similarity",
                "added_to_parent_similarity",
                "unknown_minus_parent_similarity",
                "similarity_bin",
            ],
        observed=True,
        as_index=False,
    ).agg(
        mean_delta_auroc=("delta_auroc", "mean"),
        auroc_positive_variants=("delta_auroc", lambda s: int((s > 0).sum())),
        mean_delta_csa=("delta_csa", "mean"),
        csa_positive_variants=("delta_csa", lambda s: int((s > 0).sum())),
    ).sort_values("added_digit_unknown_similarity", ascending=False)

    r_auroc = spearmanr(intervention_mean["added_digit_unknown_similarity"], intervention_mean["mean_delta_auroc"])
    r_csa = spearmanr(intervention_mean["added_digit_unknown_similarity"], intervention_mean["mean_delta_csa"])

    digit_sim.to_csv(OUT / "mnist_digit_unknown_similarity.csv", index=False)
    interventions.to_csv(OUT / "mnist_pair_to_trio_interventions.csv", index=False)
    deltas.to_csv(OUT / "mnist_pair_to_trio_variant_deltas.csv", index=False)
    summary.to_csv(OUT / "mnist_pair_to_trio_bin_summary.csv", index=False)
    by_variant.to_csv(OUT / "mnist_pair_to_trio_bin_summary_by_variant.csv", index=False)
    intervention_mean.to_csv(OUT / "mnist_pair_to_trio_intervention_means.csv", index=False)

    print("\nDIGIT UNKNOWN SIMILARITY")
    print(digit_sim.sort_values("added_digit_unknown_similarity", ascending=False).round(4).to_string(index=False))
    print("\nINTERVENTION MEANS")
    print(intervention_mean.round(4).to_string(index=False))
    print("\nINTERVENTION MEANS SORTED BY DELTA AUROC")
    print(intervention_mean.sort_values("mean_delta_auroc", ascending=False).round(4).to_string(index=False))
    print("\nBIN SUMMARY")
    print(summary.round(4).to_string(index=False))
    print("\nBIN SUMMARY BY VARIANT")
    print(by_variant.round(4).to_string(index=False))
    print("\nSPEARMAN added_digit_similarity vs mean_delta")
    print("auroc", round(float(r_auroc.statistic), 4), "p", round(float(r_auroc.pvalue), 4))
    print("csa", round(float(r_csa.statistic), 4), "p", round(float(r_csa.pvalue), 4))
    for feature in [
        "parent_pair_unknown_similarity",
        "added_digit_unknown_similarity",
        "delta_pool_unknown_similarity",
        "added_to_parent_similarity",
        "unknown_minus_parent_similarity",
    ]:
        r_a = spearmanr(intervention_mean[feature], intervention_mean["mean_delta_auroc"])
        r_c = spearmanr(intervention_mean[feature], intervention_mean["mean_delta_csa"])
        print(feature, "vs auroc", round(float(r_a.statistic), 4), "p", round(float(r_a.pvalue), 4))
        print(feature, "vs csa", round(float(r_c.statistic), 4), "p", round(float(r_c.pvalue), 4))


if __name__ == "__main__":
    main()
