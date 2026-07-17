from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import LeaveOneOut, cross_val_predict


REPO = Path(__file__).resolve().parents[3]
OUT = REPO / ".tmp_analysis" / "cifar10_pool_similarity"


def fit_summary(g: pd.DataFrame, outcome: str = "auroc") -> dict:
    cols = ["pool_similarity", "unknown_similarity"]
    X = g[cols].copy()
    y = g[outcome].to_numpy()
    Xz = (X - X.mean()) / X.std(ddof=0)
    yz = (y - y.mean()) / y.std(ddof=0)
    both = LinearRegression().fit(Xz, yz)
    within = LinearRegression().fit(Xz[[cols[0]]], yz)
    unknown = LinearRegression().fit(Xz[[cols[1]]], yz)
    pred = cross_val_predict(LinearRegression(), Xz, yz, cv=LeaveOneOut())
    return {
        "beta_within": both.coef_[0], "beta_unknown": both.coef_[1],
        "r2_both": both.score(Xz, yz), "r2_within": within.score(Xz[[cols[0]]], yz),
        "r2_unknown": unknown.score(Xz[[cols[1]]], yz),
        "increment_unknown_after_within": both.score(Xz, yz) - within.score(Xz[[cols[0]]], yz),
        "increment_within_after_unknown": both.score(Xz, yz) - unknown.score(Xz[[cols[1]]], yz),
        "loocv_rmse_z": mean_squared_error(yz, pred) ** 0.5,
        "predictor_r": X.corr().iloc[0, 1],
    }


def rank_fit(g: pd.DataFrame) -> dict:
    work = g[["pool_similarity", "unknown_similarity", "auroc"]].rank(method="average")
    return fit_summary(work, "auroc")


def monotonic_exceptions(g: pd.DataFrame, similarity: str) -> dict:
    g = g.sort_values(similarity).reset_index(drop=True)
    adjacent = g["auroc"].diff().iloc[1:]
    # A positive adjacent step is a direct example where greater similarity accompanies greater AUROC.
    examples = g.loc[adjacent[adjacent > 0].index, ["pool", similarity, "auroc"]].copy()
    examples["previous_pool"] = g.loc[examples.index - 1, "pool"].to_numpy()
    examples["previous_similarity"] = g.loc[examples.index - 1, similarity].to_numpy()
    examples["previous_auroc"] = g.loc[examples.index - 1, "auroc"].to_numpy()
    examples["auroc_increase"] = examples["auroc"] - examples["previous_auroc"]
    return {"adjacent_increases": int((adjacent > 0).sum()), "adjacent_comparisons": len(adjacent), "examples": examples}


def main() -> None:
    d = pd.read_csv(OUT / "pool_method_means.csv")
    c = pd.read_csv(OUT / "correlations.csv")
    variant = c[(c["cut"].str.startswith("variant_")) & (c["outcome"].isin(["auroc", "csa"]))]
    variant_rank = variant[["cut", "method", "similarity", "outcome", "n", "spearman_rho", "spearman_p"]].copy()
    variant_rank.to_csv(OUT / "variant_spearman.csv", index=False)

    joint_rows, rank_rows, exception_rows, high_rows = [], [], [], []
    for method, g in d.groupby("method"):
        joint_rows.append({"method": method, **fit_summary(g)})
        rank_rows.append({"method": method, **rank_fit(g)})
        for sim in ["pool_similarity", "unknown_similarity"]:
            ex = monotonic_exceptions(g, sim)
            for _, row in ex["examples"].nlargest(3, "auroc_increase").iterrows():
                exception_rows.append({"method": method, "similarity": sim,
                    "adjacent_increases": ex["adjacent_increases"], "adjacent_comparisons": ex["adjacent_comparisons"], **row.to_dict()})
            # Top half of CSA within each method avoids an arbitrary cross-method accuracy cutoff.
            high = g[g["csa"] >= g["csa"].median()]
            rho, p = spearmanr(high[sim], high["auroc"])
            high_rows.append({"method": method, "similarity": sim, "n": len(high),
                              "csa_min": high["csa"].min(), "spearman_rho": rho, "p_value": p})

    joint = pd.DataFrame(joint_rows)
    rank_joint = pd.DataFrame(rank_rows)
    exceptions = pd.DataFrame(exception_rows)
    high_csa = pd.DataFrame(high_rows)
    joint.to_csv(OUT / "joint_regression.csv", index=False)
    rank_joint.to_csv(OUT / "joint_rank_regression.csv", index=False)
    exceptions.to_csv(OUT / "monotonic_exceptions.csv", index=False)
    high_csa.to_csv(OUT / "high_csa_spearman.csv", index=False)

    plot = variant_rank[variant_rank["outcome"] == "auroc"].copy()
    plot["variant"] = plot["cut"].str.replace("variant_", "", regex=False)
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.lineplot(data=plot, x="variant", y="spearman_rho", hue="method", style="similarity",
                 markers=True, dashes=True, palette="deep", ax=ax)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set(title="AUROC rank relationship remains negative across all pool variants",
           xlabel="Pool variant (1=4,800; 2=2,000; 3=800; 4=100 samples/class)", ylabel="Spearman rho across 21 pools")
    ax.legend(title="Method / similarity", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "variant_spearman_auroc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>CIFAR-10 Similarity Follow-up</title>
<style>body{{font-family:Arial,sans-serif;max-width:1200px;margin:36px auto;color:#17202a;line-height:1.5}}h1,h2{{color:#132f4c}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:6px;border-bottom:1px solid #ddd;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{width:100%}}.note{{background:#fff8e6;padding:12px}}</style></head><body>
<h1>CIFAR-10 Similarity Follow-up</h1><p>Custom model embeddings; 21 pools; performance and similarity averaged over corresponding seeds/models. Variant analyses retain separate sample-count interventions.</p>
<h2>Per-variant Spearman</h2><img src='variant_spearman_auroc.png'>{variant_rank.round(4).to_html(index=False)}
<h2>Joint AUROC Regression</h2><p>Standardized OLS with within-pool and unknown similarity together. Incremental R² shows unique contribution after the other predictor. LOOCV RMSE is in AUROC-standard-deviation units.</p>{joint.round(4).to_html(index=False)}
<h2>Joint Rank Regression</h2><p>The same model applied to ranks, addressing which predictor explains relative AUROC ordering.</p>{rank_joint.round(4).to_html(index=False)}
<h2>High-CSA Regime</h2><p>Spearman within the top half of CSA pools for each method. This is exploratory conditioning on an outcome-related variable, not causal evidence.</p>{high_csa.round(4).to_html(index=False)}
<h2>Monotonic Exceptions</h2><p>Largest adjacent examples after sorting pools by similarity where both similarity and AUROC increase.</p>{exceptions.round(4).to_html(index=False)}
<p class='note'>Small n=21 makes coefficient comparisons unstable when the two similarities are correlated. Use bootstrap confidence intervals or a hierarchical run-level model for confirmatory inference.</p></body></html>"""
    (OUT / "followup_report.html").write_text(html, encoding="utf-8")
    print("VARIANT SPEARMAN\n", variant_rank.round(3).to_string(index=False))
    print("\nJOINT\n", joint.round(3).to_string(index=False))
    print("\nRANK JOINT\n", rank_joint.round(3).to_string(index=False))
    print("\nHIGH CSA\n", high_csa.round(3).to_string(index=False))
    print("\nEXCEPTIONS\n", exceptions.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
