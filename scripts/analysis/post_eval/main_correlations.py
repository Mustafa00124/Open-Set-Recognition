from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / ".tmp_analysis"
OUT = ROOT / "post_eval_main_correlations"

CIFAR_POOLS = {
    "A": list(range(10)),
    "B": [2, 3, 4, 5, 6, 7],
    "C": [0, 1, 8, 9],
    "D": [1, 5, 9],
    "E": [0, 1, 5],
    "F": [3, 5, 9],
    "G": [4, 7, 9],
    "H": [3, 5],
    "I": [4, 7],
    "J": [0, 5],
    "K": [6, 8],
    "L": [1, 9],
    "M": [0, 1],
    "N": [1, 4],
    "O": [2, 3, 5],
    "P": [2, 4, 7],
    "Q": [0, 2, 5],
    "R": [2, 6, 8],
    "S": [1, 3, 5],
    "T": [1, 4, 7],
    "U": [1, 6, 8],
}
MNIST_POOLS = {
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
POOL_CLASSES = {"cifar10-100": CIFAR_POOLS, "mnist-emnist": MNIST_POOLS}
SIM_DATASETS = {
    "cifar10-100": ("cifar10", "cifar10-to-cifar100"),
    "mnist-emnist": ("mnist", "mnist-to-emnist"),
}
METHOD_LABELS = {"none": "Basic", "pos": "Positive", "negative": "Negative", "combined": "Combined"}
METHOD_ORDER = ["Basic", "Positive", "Negative", "Combined"]
VARIANT_SAMPLES = {"1": 4800, "2": 2000, "3": 800, "4": 100}


def load_snapshot() -> pd.DataFrame:
    path = REPO / "dashboard" / "cache" / "results" / "snapshots" / "main_experiments.pkl"
    df = pd.read_pickle(path)
    df = df[df["dataset"].isin(["cifar10-100", "mnist-emnist"])].copy()
    df["method_label"] = df["method"].map(METHOD_LABELS).fillna(df["method"].astype(str))
    df["sample_count"] = df["pool_variant"].astype(str).map(VARIANT_SAMPLES)
    # Pool A stores max-per-class as 0, but variant 1 is the full-data preset.
    df.loc[df["sample_count"].isna() & (df["pool_variant"].astype(str) == "1"), "sample_count"] = 4800
    df["csa"] = pd.to_numeric(df["cs_accuracy"], errors="coerce")
    df["auroc"] = pd.to_numeric(df["auroc"], errors="coerce")
    return df


def load_custom_pairs(dataset: str, model: str = "SimpleCNN4") -> pd.DataFrame:
    frames = []
    base = REPO / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = payload.get("pair_rows") or []
        if not rows:
            continue
        label = str(rows[0].get("source_label") or "")
        if rows[0].get("dataset") != dataset or rows[0].get("source_kind") != "custom":
            continue
        parts = label.replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(parts) != 2 or parts[0].strip() != model or not parts[1].isdigit():
            continue
        df = pd.DataFrame(rows)
        df["embedding_model"] = parts[0].strip()
        df["embedding_seed"] = int(parts[1])
        frames.append(df)
    if not frames:
        raise RuntimeError(f"No {model} custom similarity cache for {dataset}")
    out = pd.concat(frames, ignore_index=True)
    out["class_index"] = pd.to_numeric(out["class_index"], errors="coerce")
    out["other_class_index"] = pd.to_numeric(out["other_class_index"], errors="coerce")
    out["similarity"] = np.cos(pd.to_numeric(out["angular_distance"], errors="coerce"))
    return out


def similarity_table() -> pd.DataFrame:
    rows = []
    for dataset, pools in POOL_CLASSES.items():
        within_key, unknown_key = SIM_DATASETS[dataset]
        within = load_custom_pairs(within_key)
        unknown = load_custom_pairs(unknown_key)
        for seed in sorted(within["embedding_seed"].dropna().unique()):
            wm = within[within["embedding_seed"] == seed]
            um = unknown[unknown["embedding_seed"] == seed]
            for pool, classes in pools.items():
                w = wm[wm["class_index"].isin(classes) & wm["other_class_index"].isin(classes)].copy()
                w = w[w["class_index"] < w["other_class_index"]]
                u = um[um["class_index"].isin(classes)].copy()
                if dataset == "cifar10-100":
                    u = u[u["other_class_index"].between(10, 109)]
                else:
                    u = u[u["other_class_index"].between(10, 35)]
                rows.append(
                    {
                        "dataset": dataset,
                        "pool_base": pool,
                        "embedding_seed": int(seed),
                        "within_known_similarity": float(w["similarity"].mean()),
                        "unknown_similarity": float(u["similarity"].mean()),
                        "within_pair_count": int(w["similarity"].notna().sum()),
                        "unknown_pair_count": int(u["similarity"].notna().sum()),
                    }
                )
    seed_level = pd.DataFrame(rows)
    pooled = seed_level.groupby(["dataset", "pool_base"], as_index=False).agg(
        within_known_similarity=("within_known_similarity", "mean"),
        unknown_similarity=("unknown_similarity", "mean"),
        within_similarity_sd=("within_known_similarity", "std"),
        unknown_similarity_sd=("unknown_similarity", "std"),
        embedding_seeds=("embedding_seed", "nunique"),
        within_pair_count=("within_pair_count", "mean"),
        unknown_pair_count=("unknown_pair_count", "mean"),
    )
    seed_level.to_csv(OUT / "simplecnn4_similarity_by_seed.csv", index=False)
    pooled.to_csv(OUT / "simplecnn4_similarity_by_pool.csv", index=False)
    return pooled


def rank01(s: pd.Series) -> pd.Series:
    r = s.rank(method="average")
    if len(r) <= 1:
        return r * np.nan
    return (r - 1.0) / (len(r) - 1.0)


def rank_regression(df: pd.DataFrame, outcome: str) -> dict:
    cols = ["within_known_similarity", "unknown_similarity", outcome]
    g = df[cols].dropna().copy()
    out = {"n": int(len(g))}
    if len(g) < 5:
        return {**out, "r2": np.nan, "beta_within": np.nan, "p_within": np.nan, "beta_unknown": np.nan, "p_unknown": np.nan}
    y = rank01(g[outcome])
    X = pd.DataFrame(
        {
            "within_rank": rank01(g["within_known_similarity"]),
            "unknown_rank": rank01(g["unknown_similarity"]),
        },
        index=g.index,
    )
    X = sm.add_constant(X)
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    out.update(
        {
            "r2": float(fit.rsquared),
            "beta_within": float(fit.params["within_rank"]),
            "p_within": float(fit.pvalues["within_rank"]),
            "beta_unknown": float(fit.params["unknown_rank"]),
            "p_unknown": float(fit.pvalues["unknown_rank"]),
            "spearman_within": float(spearmanr(g["within_known_similarity"], g[outcome]).statistic),
            "spearman_unknown": float(spearmanr(g["unknown_similarity"], g[outcome]).statistic),
        }
    )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_snapshot()
    sim = similarity_table()

    # One row per pool, variant, method after averaging over trained model and seed.
    perf = df.groupby(["dataset", "pool_base", "pool_variant", "sample_count", "method_label"], as_index=False).agg(
        auroc=("auroc", "mean"),
        csa=("csa", "mean"),
        runs=("json_path", "count"),
        models=("model_display", "nunique"),
        seeds=("seed", "nunique"),
    )
    perf = perf.merge(sim, on=["dataset", "pool_base"], how="left", validate="many_to_one")
    perf.to_csv(OUT / "pool_variant_method_performance_with_similarity.csv", index=False)

    basic = perf[perf["method_label"] == "Basic"].copy()
    sample_table = basic.groupby(["dataset", "sample_count"], as_index=False).agg(
        pools=("pool_base", "nunique"),
        auroc_mean=("auroc", "mean"),
        auroc_sd_across_pools=("auroc", "std"),
        csa_mean=("csa", "mean"),
        csa_sd_across_pools=("csa", "std"),
    ).sort_values(["dataset", "sample_count"], ascending=[True, False])
    sample_table["auroc_delta_vs_4800"] = np.nan
    sample_table["csa_delta_vs_4800"] = np.nan
    for dataset, idxs in sample_table.groupby("dataset").groups.items():
        base_row = sample_table.loc[list(idxs)]
        base = base_row[base_row["sample_count"] == 4800]
        if not base.empty:
            b_auroc = float(base["auroc_mean"].iloc[0])
            b_csa = float(base["csa_mean"].iloc[0])
            sample_table.loc[list(idxs), "auroc_delta_vs_4800"] = sample_table.loc[list(idxs), "auroc_mean"] - b_auroc
            sample_table.loc[list(idxs), "csa_delta_vs_4800"] = sample_table.loc[list(idxs), "csa_mean"] - b_csa

    sample_effect_rows = []
    for dataset, g in basic.groupby("dataset"):
        for outcome in ["auroc", "csa"]:
            z = g[["sample_count", outcome]].dropna().copy()
            z["log10_samples"] = np.log10(z["sample_count"])
            z["rank_log10_samples"] = rank01(z["log10_samples"])
            z["rank_outcome"] = rank01(z[outcome])
            fit = sm.OLS(z["rank_outcome"], sm.add_constant(z[["rank_log10_samples"]])).fit(cov_type="HC3")
            rho = spearmanr(z["sample_count"], z[outcome]).statistic
            sample_effect_rows.append(
                {
                    "dataset": dataset,
                    "outcome": outcome,
                    "n_pool_variants": int(len(z)),
                    "spearman_samples": float(rho),
                    "rank_slope_samples": float(fit.params["rank_log10_samples"]),
                    "p_value": float(fit.pvalues["rank_log10_samples"]),
                    "r2": float(fit.rsquared),
                }
            )
    sample_effect = pd.DataFrame(sample_effect_rows)

    reg_rows = []
    for dataset, gd in perf.groupby("dataset"):
        for method, gm in gd.groupby("method_label"):
            for variant, gv in gm.groupby("pool_variant"):
                for outcome in ["auroc", "csa"]:
                    reg_rows.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "pool_variant": variant,
                            "sample_count": int(gv["sample_count"].iloc[0]),
                            "outcome": outcome,
                            **rank_regression(gv, outcome),
                        }
                    )
            # Also an all-variant summary after averaging variants per pool.
            gp = gm.groupby(["dataset", "pool_base", "method_label"], as_index=False).agg(
                auroc=("auroc", "mean"),
                csa=("csa", "mean"),
                within_known_similarity=("within_known_similarity", "mean"),
                unknown_similarity=("unknown_similarity", "mean"),
            )
            for outcome in ["auroc", "csa"]:
                reg_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "pool_variant": "all_mean",
                        "sample_count": 0,
                        "outcome": outcome,
                        **rank_regression(gp, outcome),
                    }
                )
    regressions = pd.DataFrame(reg_rows)

    method_means = perf.groupby(["dataset", "method_label"], as_index=False).agg(
        auroc_mean=("auroc", "mean"),
        auroc_sd_pool_variant=("auroc", "std"),
        csa_mean=("csa", "mean"),
        csa_sd_pool_variant=("csa", "std"),
        cells=("auroc", "size"),
    )
    winner_rows = []
    for dataset, gd in perf.groupby("dataset"):
        for outcome in ["auroc", "csa"]:
            wide = gd.pivot_table(index=["pool_base", "pool_variant"], columns="method_label", values=outcome, aggfunc="mean")
            wide = wide[[m for m in METHOD_ORDER if m in wide.columns]].dropna()
            winners = wide.idxmax(axis=1)
            for method in METHOD_ORDER:
                if method not in wide.columns:
                    continue
                winner_rows.append(
                    {
                        "dataset": dataset,
                        "outcome": outcome,
                        "method": method,
                        "wins": int((winners == method).sum()),
                        "comparisons": int(len(wide)),
                        "win_rate": float((winners == method).mean()),
                        "mean_delta_vs_basic": float((wide[method] - wide["Basic"]).mean()) if "Basic" in wide.columns else np.nan,
                    }
                )
    winners = pd.DataFrame(winner_rows)

    sample_table.to_csv(OUT / "basic_sample_count_table.csv", index=False)
    sample_effect.to_csv(OUT / "basic_sample_count_rank_effect.csv", index=False)
    regressions.to_csv(OUT / "rank_regression_similarity.csv", index=False)
    method_means.to_csv(OUT / "method_overall_means.csv", index=False)
    winners.to_csv(OUT / "method_winners.csv", index=False)

    print("\nBASIC_SAMPLE_TABLE")
    print(sample_table.round(4).to_string(index=False))
    print("\nBASIC_SAMPLE_EFFECT")
    print(sample_effect.round(4).to_string(index=False))
    print("\nRANK_REGRESSION_ALL_MEAN")
    print(regressions[regressions["pool_variant"] == "all_mean"].round(4).to_string(index=False))
    print("\nRANK_REGRESSION_BY_VARIANT")
    print(regressions[regressions["pool_variant"] != "all_mean"].round(4).to_string(index=False))
    print("\nMETHOD_MEANS")
    print(method_means.round(4).to_string(index=False))
    print("\nMETHOD_WINNERS")
    print(winners.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
