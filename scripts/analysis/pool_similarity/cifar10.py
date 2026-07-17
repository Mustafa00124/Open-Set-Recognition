from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".tmp_analysis" / "cifar10_pool_similarity"
POOL_CLASSES = {
    "A": list(range(10)), "B": [2, 3, 4, 5, 6, 7], "C": [0, 1, 8, 9],
    "D": [1, 5, 9], "E": [0, 1, 5], "F": [3, 5, 9], "G": [4, 7, 9],
    "H": [3, 5], "I": [4, 7], "J": [0, 5], "K": [6, 8], "L": [1, 9],
    "M": [0, 1], "N": [1, 4], "O": [2, 3, 5], "P": [2, 4, 7],
    "Q": [0, 2, 5], "R": [2, 6, 8], "S": [1, 3, 5], "T": [1, 4, 7],
    "U": [1, 6, 8],
}
METHODS = {"none": "Basic", "pos": "Positive", "negative": "Negative", "combined": "Combined"}
REVERSE_POOLS = {tuple(v): k for k, v in POOL_CLASSES.items()}
CAP_VARIANTS = {4800: "1", 2000: "2", 800: "3", 100: "4"}


def load_custom_pairs(dataset: str) -> pd.DataFrame:
    candidates = []
    base = ROOT / ".dashboard_cache" / "class_similarity" / "custom" / "semantic_inter"
    for path in base.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = payload.get("pair_rows") or []
        if not rows or rows[0].get("dataset") != dataset or rows[0].get("source_kind") != "custom":
            continue
        df = pd.DataFrame(rows)
        label = str(rows[0].get("source_label") or "")
        parts = label.replace("Custom:", "").strip().rsplit(" seed ", 1)
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        df["model"] = parts[0].strip()
        df["seed"] = int(parts[1])
        candidates.append(df)
    if not candidates:
        raise RuntimeError(f"No custom semantic-inter cache found for {dataset}")
    return pd.concat(candidates, ignore_index=True)


def pool_similarities() -> pd.DataFrame:
    within = load_custom_pairs("cifar10")
    unknown = load_custom_pairs("cifar10-to-cifar100")
    for df in (within, unknown):
        df["class_index"] = pd.to_numeric(df["class_index"], errors="coerce")
        df["other_class_index"] = pd.to_numeric(df["other_class_index"], errors="coerce")
        df["cosine_similarity"] = np.cos(pd.to_numeric(df["angular_distance"], errors="coerce"))
    rows = []
    run_keys = sorted(set(map(tuple, within[["model", "seed"]].drop_duplicates().to_numpy())))
    for model, seed in run_keys:
        wm = within[(within["model"] == model) & (within["seed"] == seed)]
        um = unknown[(unknown["model"] == model) & (unknown["seed"] == seed)]
        for pool, classes in POOL_CLASSES.items():
            # Unique unordered class pairs prevent directional pairs from being double-counted.
            w = wm[wm["class_index"].isin(classes) & wm["other_class_index"].isin(classes)].copy()
            w = w[w["class_index"] < w["other_class_index"]]
            u = um[um["class_index"].isin(classes) & um["other_class_index"].between(10, 109)]
            rows.append({
                "pool": pool, "model": model, "seed": seed,
                "class_count": len(classes), "classes": ",".join(map(str, classes)),
                "pool_similarity": w["cosine_similarity"].mean(),
                "pool_pair_count": int(w["cosine_similarity"].notna().sum()),
                "unknown_similarity": u["cosine_similarity"].mean(),
                "unknown_pair_count": int(u["cosine_similarity"].notna().sum()),
            })
    return pd.DataFrame(rows)


def result_rows() -> pd.DataFrame:
    rows = []
    base = ROOT / "results" / "main_experiments" / "large"
    for root, dirs, files in os.walk(base):
        if Path(root).name != "result_json":
            continue
        for name in files:
            if not (name.startswith("results_seed_") and name.endswith(".json")):
                continue
            path = Path(root) / name
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            method = METHODS.get(str(d.get("method", "")).lower())
            pool = str(d.get("pool") or "").upper()
            variant = str(d.get("pool_version") or "")
            path_match = re.search(r"(?:^|[\\/])pool_([A-Ua-u])([1-4])(?:[\\/]|$)", str(path))
            if path_match:
                pool = path_match.group(1).upper()
                variant = path_match.group(2)
            if pool not in POOL_CLASSES:
                pool = REVERSE_POOLS.get(tuple(d.get("known_classes") or []), "")
            if variant not in {"1", "2", "3", "4"}:
                variant = CAP_VARIANTS.get(int(d.get("max_train_samples_per_known_class") or 0), "")
            if d.get("dataset") != "cifar10-100" or method is None or pool not in POOL_CLASSES or variant not in {"1", "2", "3", "4"}:
                continue
            rows.append({
                "pool": pool, "variant": variant, "method": method,
                "model": d.get("model"), "seed": d.get("seed"),
                "auroc": pd.to_numeric(d.get("auroc"), errors="coerce"),
                "csa": pd.to_numeric(d.get("cs_accuracy"), errors="coerce"),
                "path": str(path.relative_to(ROOT)),
            })
    out = pd.DataFrame(rows)
    # Legacy and explicitly labeled Pool A runs overlap; retain one result per designed cell.
    return out.sort_values("path").drop_duplicates(["pool", "variant", "method", "model", "seed"], keep="first")


def corr(x: pd.Series, y: pd.Series) -> dict:
    z = pd.concat([x, y], axis=1).dropna()
    if len(z) < 3 or z.iloc[:, 0].nunique() < 2 or z.iloc[:, 1].nunique() < 2:
        return {"n": len(z), "pearson_r": np.nan, "pearson_p": np.nan, "spearman_rho": np.nan, "spearman_p": np.nan}
    pr = pearsonr(z.iloc[:, 0], z.iloc[:, 1])
    sr = spearmanr(z.iloc[:, 0], z.iloc[:, 1])
    return {"n": len(z), "pearson_r": pr.statistic, "pearson_p": pr.pvalue,
            "spearman_rho": sr.statistic, "spearman_p": sr.pvalue}


def correlation_table(pool_df: pd.DataFrame, perf: pd.DataFrame, cut: str) -> pd.DataFrame:
    rows = []
    for method, g in perf.groupby("method"):
        for similarity in ["pool_similarity", "unknown_similarity"]:
            for outcome in ["auroc", "csa"]:
                vals = corr(g[similarity], g[outcome])
                rows.append({"cut": cut, "method": method, "similarity": similarity, "outcome": outcome, **vals})
    return pd.DataFrame(rows)


def partial_auroc_table(perf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in perf.groupby("method"):
        z = g["csa"]
        for similarity in ["pool_similarity", "unknown_similarity"]:
            x = g[similarity]
            y = g["auroc"]
            x_resid = x - x.cov(z) / z.var() * z
            y_resid = y - y.cov(z) / z.var() * z
            result = pearsonr(x_resid, y_resid)
            rows.append({"method": method, "similarity": similarity, "n": len(g),
                         "partial_r_controlling_csa": result.statistic, "p_value": result.pvalue})
    return pd.DataFrame(rows)


def fmt(v, digits=3):
    return "NA" if pd.isna(v) else f"{v:.{digits}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pools = pool_similarities()
    raw = result_rows()
    expected = pd.MultiIndex.from_product([POOL_CLASSES, METHODS.values(), ["1", "2", "3", "4"], ["SimpleCNN4", "vgg11", "resnet18"], [1, 2, 3]], names=["pool", "method", "variant", "model", "seed"])
    actual = pd.MultiIndex.from_frame(raw[["pool", "method", "variant", "model", "seed"]].drop_duplicates())
    coverage = pd.DataFrame(index=expected).reset_index()
    coverage["result_available"] = coverage.set_index(["pool", "method", "variant", "model", "seed"]).index.isin(actual)
    coverage = coverage.groupby(["pool", "method", "variant"], as_index=False)["result_available"].agg(["sum", "count"]).reset_index()
    coverage["coverage_pct"] = 100 * coverage["sum"] / coverage["count"]

    paired = raw.merge(pools, on=["pool", "model", "seed"], how="left", validate="many_to_one")
    # First average paired stochastic/model replication, then variants, yielding one observation per pool-method.
    pv = paired.groupby(["pool", "method", "variant"], as_index=False).agg(
        auroc=("auroc", "mean"), csa=("csa", "mean"), pool_similarity=("pool_similarity", "mean"),
        unknown_similarity=("unknown_similarity", "mean"), runs=("path", "count"))
    pool_method = pv.groupby(["pool", "method"], as_index=False).agg(
        auroc=("auroc", "mean"), csa=("csa", "mean"), pool_similarity=("pool_similarity", "mean"),
        unknown_similarity=("unknown_similarity", "mean"), variants=("variant", "nunique"), runs=("runs", "sum"))
    all_corr = [correlation_table(pools, pool_method, "all_variants_mean")]
    for variant, g in pv.groupby("variant"):
        all_corr.append(correlation_table(pools, g, f"variant_{variant}"))
    correlations = pd.concat(all_corr, ignore_index=True)
    partial = partial_auroc_table(pool_method)

    pools.to_csv(OUT / "pool_metrics.csv", index=False)
    raw.to_csv(OUT / "run_level_results.csv", index=False)
    pool_method.to_csv(OUT / "pool_method_means.csv", index=False)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    correlations.to_csv(OUT / "correlations.csv", index=False)
    partial.to_csv(OUT / "partial_correlations.csv", index=False)

    sns.set_theme(style="whitegrid", context="talk")
    plot = pool_method.copy()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for ax, sim, outcome in [(axes[0,0], "pool_similarity", "auroc"), (axes[0,1], "pool_similarity", "csa"), (axes[1,0], "unknown_similarity", "auroc"), (axes[1,1], "unknown_similarity", "csa")]:
        sns.scatterplot(data=plot, x=sim, y=outcome, hue="method", style="method", s=90, ax=ax, palette="deep")
        ax.set_title(f"{sim.replace('_',' ').title()} vs {outcome.upper()}")
        ax.get_legend().remove()
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.suptitle("CIFAR-10 pool similarity and performance", y=0.995, fontsize=24)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False)
    fig.text(0.5, 0.895, "Pool-method outcomes averaged over seeds, models, and sample-count variants", ha="center", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(OUT / "similarity_scatter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    overall = correlations[correlations["cut"] == "all_variants_mean"].copy()
    pivot = overall.pivot_table(index=["method", "similarity"], columns="outcome", values=["pearson_r", "spearman_rho"]).round(3)
    missing_pool = pools[pools[["pool_similarity", "unknown_similarity"]].isna().any(axis=1)][["pool", "model", "seed"]].to_dict("records")
    incomplete = coverage[coverage["coverage_pct"] < 100]
    strongest = overall.loc[overall["pearson_r"].abs().sort_values(ascending=False).index].head(6)
    variant_range = correlations[correlations["cut"].str.startswith("variant_")].groupby(["method", "similarity", "outcome"])["pearson_r"].agg(["min", "max"]).reset_index()

    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>CIFAR-10 Pool Similarity Analysis</title>
<style>body{{font-family:Arial,sans-serif;max-width:1200px;margin:36px auto;color:#17202a;line-height:1.5}} h1,h2{{color:#132f4c}} .kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} .card{{background:#f4f7fa;padding:16px;border-radius:8px}} table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{padding:7px;border-bottom:1px solid #d8dee4;text-align:right}} th:first-child,td:first-child{{text-align:left}} img{{width:100%;height:auto}} code{{background:#eef1f4;padding:2px 4px}} .note{{background:#fff8e6;padding:12px;border-left:4px solid #c68a00}}</style></head><body>
<h1>CIFAR-10 Pool Similarity Analysis</h1>
<p><b>Scope:</b> pools A-U from <code>cifar10-100</code> main experiments. Performance is the stored primary AUROC and closed-set accuracy (CSA). Similarities use custom full-union geometry models' penultimate test embeddings: cosine similarity equals <code>cos(angular_distance)</code>.</p>
<div class='kpi'><div class='card'><b>21</b><br>pools</div><div class='card'><b>4</b><br>methods</div><div class='card'><b>{len(raw):,}</b><br>run results</div><div class='card'><b>{fmt(coverage.coverage_pct.mean(),1)}%</b><br>design coverage</div></div>
<h2>Answer</h2><p>All 21 pools have within-pool similarity, known-to-unknown similarity, AUROC, and CSA for the available custom model/seed pairings. {len(incomplete)} pool-method-variant cells have incomplete model/seed coverage; the detailed coverage file identifies them.</p>
<p>The table below reports correlations across 21 pools after averaging AUROC and CSA over seeds, models, and the four sample-count variants. Pearson measures linear association; Spearman checks whether the pool ranking is monotonic.</p>
{pivot.to_html()}
<h2>Strongest Associations</h2>{strongest[["method","similarity","outcome","n","pearson_r","pearson_p","spearman_rho","spearman_p"]].round(4).to_html(index=False)}
<h2>AUROC After Accounting for CSA</h2><p>These partial correlations residualize both similarity and AUROC on CSA. They help distinguish a direct AUROC association from a relationship explained by closed-set performance.</p>{partial.round(4).to_html(index=False)}
<h2>Variant Stability</h2><p>Ranges below show how much Pearson r changes when each sample-count variant is analyzed separately. Wide or sign-crossing ranges mean the apparent class-similarity relationship depends on training-set size.</p>{variant_range.round(3).to_html(index=False)}
<h2>Visual Check</h2><img src='similarity_scatter.png' alt='Similarity scatter plots'>
<h2>Methodology and Caveats</h2><ul><li>Within-pool similarity is the unweighted mean over unique unordered class-centroid pairs in each custom model/seed embedding.</li><li>Unknown similarity is the unweighted mean over every pool class × CIFAR-100 class pair in the corresponding custom embedding.</li><li>Similarity is paired to performance by pool, model, and seed before averaging; using one value per pool for correlation avoids inflated n.</li><li>Correlations are descriptive, not causal. Learned similarity and performance share a trained representation, and pools differ in class count and composition.</li><li>Variants intervene on sample count, not class membership; per-variant ranges show sensitivity to this intervention.</li></ul>
<p class='note'><b>Reproducibility:</b> source tables and exact calculations are in <code>pool_metrics.csv</code>, <code>pool_method_means.csv</code>, <code>correlations.csv</code>, <code>partial_correlations.csv</code>, <code>coverage.csv</code>, and this script.</p>
</body></html>"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    print(overall[["method", "similarity", "outcome", "n", "pearson_r", "pearson_p", "spearman_rho", "spearman_p"]].round(5).to_string(index=False))
    print(f"\nraw={len(raw)} incomplete_cells={len(incomplete)} missing_similarity_pools={missing_pool}")


if __name__ == "__main__":
    main()
