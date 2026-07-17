from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".tmp_analysis" / "mnist_pool_similarity"
POOLS = {
    "A": list(range(10)), "B": [3, 5], "C": [8, 9], "D": [3, 9], "E": [1, 3],
    "F": [6, 7], "G": [3, 4], "H": [3, 5, 7], "I": [7, 8, 9], "J": [3, 7, 9],
    "K": [1, 3, 7], "L": [3, 4, 7], "M": [3, 4, 5], "N": [4, 8, 9],
    "O": [3, 4, 9], "P": [1, 3, 4], "Q": [4, 6, 7], "R": [3, 5, 8],
    "S": [3, 8, 9], "T": [1, 3, 8], "U": [6, 7, 8], "V": [3, 4, 8],
}
METHODS = {"none": "Basic", "pos": "Positive", "negative": "Negative", "combined": "Combined"}


def custom_pairs(dataset: str) -> pd.DataFrame:
    frames = []
    base = ROOT / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = payload.get("pair_rows") or []
        if not rows or rows[0].get("dataset") != dataset or rows[0].get("source_kind") != "custom":
            continue
        label = str(rows[0].get("source_label") or "").replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(label) != 2 or not label[1].isdigit():
            continue
        df = pd.DataFrame(rows)
        df["model"], df["seed"] = label[0], int(label[1])
        frames.append(df)
    if not frames:
        raise RuntimeError(f"Missing custom cache for {dataset}")
    return pd.concat(frames, ignore_index=True)


def similarity_rows() -> pd.DataFrame:
    within, unknown = custom_pairs("mnist"), custom_pairs("mnist-to-emnist")
    for df in (within, unknown):
        df["class_index"] = pd.to_numeric(df["class_index"], errors="coerce")
        df["other_class_index"] = pd.to_numeric(df["other_class_index"], errors="coerce")
        df["similarity"] = np.cos(pd.to_numeric(df["angular_distance"], errors="coerce"))
    rows = []
    for model, seed in within[["model", "seed"]].drop_duplicates().itertuples(index=False):
        wm = within[(within.model == model) & (within.seed == seed)]
        um = unknown[(unknown.model == model) & (unknown.seed == seed)]
        for pool, classes in POOLS.items():
            w = wm[wm.class_index.isin(classes) & wm.other_class_index.isin(classes)]
            w = w[w.class_index < w.other_class_index]
            u = um[um.class_index.isin(classes) & ~um.other_class_index.isin(range(10))]
            held_out_digits = sorted(set(range(10)) - set(classes))
            u_digits = wm[wm.class_index.isin(classes) & wm.other_class_index.isin(held_out_digits)]
            u_eval = pd.concat([u_digits[["similarity"]], u[["similarity"]]], ignore_index=True)
            rows.append({"pool": pool, "model": model, "seed": seed,
                         "pool_similarity": w.similarity.mean(), "unknown_similarity": u.similarity.mean(),
                         "evaluation_unknown_similarity": u_eval.similarity.mean(),
                         "within_pairs": w.similarity.notna().sum(), "unknown_pairs": u.similarity.notna().sum()})
    return pd.DataFrame(rows)


def result_rows() -> pd.DataFrame:
    rows = []
    base = ROOT / "results" / "main_experiments" / "large"
    for root, dirs, files in os.walk(base):
        if Path(root).name != "result_json" or "mnist-emnist" not in root:
            continue
        match = re.search(r"(?:^|[\\/])pool_([A-Va-v])([1-4])(?:[\\/]|$)", root)
        if not match:
            continue
        for name in files:
            if not name.startswith("results_seed_"):
                continue
            try:
                d = json.loads((Path(root) / name).read_text(encoding="utf-8"))
            except Exception:
                continue
            method = METHODS.get(str(d.get("method", "")).lower())
            if d.get("dataset") != "mnist-emnist" or method is None:
                continue
            rows.append({"pool": match.group(1).upper(), "variant": match.group(2), "method": method,
                         "model": d.get("model"), "seed": d.get("seed"),
                         "auroc": d.get("auroc"), "csa": d.get("cs_accuracy")})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sim, raw = similarity_rows(), result_rows()
    paired = raw.merge(sim, on=["pool", "model", "seed"], how="left", validate="many_to_one")
    pv = paired.groupby(["pool", "variant", "method"], as_index=False).agg(
        auroc=("auroc", "mean"), csa=("csa", "mean"), pool_similarity=("pool_similarity", "mean"),
        unknown_similarity=("unknown_similarity", "mean"), evaluation_unknown_similarity=("evaluation_unknown_similarity", "mean"),
        runs=("seed", "size"))
    spearman_rows, joint_rows = [], []
    for (variant, method), g in pv.groupby(["variant", "method"]):
        for similarity in ["pool_similarity", "unknown_similarity", "evaluation_unknown_similarity"]:
            for outcome in ["auroc", "csa"]:
                r, p = spearmanr(g[similarity], g[outcome])
                spearman_rows.append({"variant": variant, "method": method, "similarity": similarity,
                                      "outcome": outcome, "n": len(g), "rho": r, "p_value": p})
        X = g[["pool_similarity", "unknown_similarity"]]
        X = (X - X.mean()) / X.std(ddof=0)
        y = (g.auroc - g.auroc.mean()) / g.auroc.std(ddof=0)
        fit = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
        joint_rows.append({"variant": variant, "method": method, "n": len(g), "r2": fit.rsquared,
                           "adjusted_r2": fit.rsquared_adj, "beta_within": fit.params.pool_similarity,
                           "within_p": fit.pvalues.pool_similarity, "beta_unknown": fit.params.unknown_similarity,
                           "unknown_p": fit.pvalues.unknown_similarity})
    spearman = pd.DataFrame(spearman_rows)
    joint = pd.DataFrame(joint_rows)
    sim.to_csv(OUT / "pool_similarity_by_model_seed.csv", index=False)
    raw.to_csv(OUT / "run_level_results.csv", index=False)
    pv.to_csv(OUT / "pool_variant_method_means.csv", index=False)
    spearman.to_csv(OUT / "variant_spearman.csv", index=False)
    joint.to_csv(OUT / "joint_regression_by_variant.csv", index=False)

    plot = spearman[spearman.outcome == "auroc"].copy()
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.lineplot(data=plot, x="variant", y="rho", hue="method", style="similarity", markers=True,
                 dashes=True, palette="deep", ax=ax)
    ax.axhline(0, color="#333", linewidth=1)
    ax.set(title="MNIST→EMNIST: similarity–AUROC rank relationships by pool variant",
           xlabel="Pool variant (1=4,800; 2=2,000; 3=800; 4=100 samples/class)", ylabel="Spearman rho across 22 pools")
    ax.legend(title="Method / similarity", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "variant_spearman_auroc.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>MNIST Pool Similarity Analysis</title>
<style>body{{font-family:Arial;max-width:1200px;margin:36px auto;color:#17202a}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:6px;border-bottom:1px solid #ddd;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{width:100%}}</style></head><body>
<h1>MNIST→EMNIST Pool Similarity Analysis</h1><p>Custom model embeddings; complete 3,168-run design; analysis separated by pool variant.</p>
<img src='variant_spearman_auroc.png'><h2>Per-variant Spearman</h2>{spearman.round(4).to_html(index=False)}
<h2>Joint AUROC Regression</h2>{joint.round(4).to_html(index=False)}</body></html>"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    print("SPEARMAN AUROC\n", spearman[spearman.outcome == "auroc"].round(3).to_string(index=False))
    print("\nSPEARMAN CSA\n", spearman[spearman.outcome == "csa"].round(3).to_string(index=False))
    print("\nJOINT\n", joint.round(3).to_string(index=False))
    print("\ncoverage", len(raw), "similarity rows", len(sim), "missing", paired[["pool_similarity","unknown_similarity"]].isna().any(axis=1).sum())


if __name__ == "__main__":
    main()
