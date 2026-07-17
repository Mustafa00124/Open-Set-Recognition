"""
Insights tab: rankings narratives, hyperparameter analysis, dataset summaries,
HP-ablation dominance helpers, and dominance UI (main workspace).
"""
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:
    pearsonr = None
    spearmanr = None

from dashboard.analytics_common import (
    ALL_DATASETS_FIXED,
    DATASET_DISPLAY_NAMES,
    accent_value,
    format_lr_value,
    format_metric_value,
    metric_direction_word,
    metric_is_lower_better,
    sort_metric_df,
    style_pvals,
)

DOMINANCE_FREQ_HIGH = 0.50
DOMINANCE_FREQ_VERY_HIGH = 0.80
DOMINANCE_MARGIN_LOW_MAX = 0.02
DOMINANCE_MARGIN_MODERATE_MAX = 0.03
DOMINANCE_MARGIN_HIGH_MAX = 0.05
DOMINANCE_CLOSE_GAP = 0.02


def _safe_value_label(factor_col, value):
    text = _format_factor_value(factor_col, value)
    return "—" if text in {"", "nan", "None"} else text


def _dominance_scale_from_values(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        return 1.0
    vmax = float(finite.max())
    return 1.0 if vmax <= 1.5 else 100.0


def _margin_band(margin):
    if not np.isfinite(margin) or margin < 0:
        return "low"
    if margin <= DOMINANCE_MARGIN_LOW_MAX:
        return "low"
    if margin <= DOMINANCE_MARGIN_MODERATE_MAX:
        return "moderate"
    if margin <= DOMINANCE_MARGIN_HIGH_MAX:
        return "high"
    return "very high"


def _frequency_band(win_rate):
    if not np.isfinite(win_rate) or win_rate <= 0:
        return "low"
    if win_rate > DOMINANCE_FREQ_VERY_HIGH:
        return "very high"
    if win_rate > DOMINANCE_FREQ_HIGH:
        return "high"
    if win_rate >= 0.30:
        return "moderate"
    return "low"


def _dominance_level(win_rate, avg_margin, peak_margin):
    freq = _frequency_band(win_rate)
    avg_band = _margin_band(avg_margin)
    peak_band = _margin_band(peak_margin)
    if freq == "very high" and avg_band in {"high", "very high"} and peak_band in {"high", "very high"}:
        return "very high"
    if freq in {"high", "very high"} and avg_band in {"moderate", "high", "very high"}:
        return "high"
    if freq in {"moderate", "high", "very high"} and avg_band in {"moderate", "high", "very high"}:
        return "moderate"
    return "low"


def _dominance_phrase(level):
    if level == "very high":
        return "very strongly dominant"
    if level == "high":
        return "strongly dominant"
    if level == "moderate":
        return "moderately dominant"
    return "competitive rather than clearly dominant"


def _lead_verb_from_band(band):
    if band == "very high":
        return "very strongly leads"
    if band == "high":
        return "strongly leads"
    if band == "moderate":
        return "moderately leads"
    return "weakly leads"


def _score_advantage(best_score, ref_score, metric_key):
    if not (np.isfinite(best_score) and np.isfinite(ref_score)):
        return np.nan
    if metric_is_lower_better(metric_key):
        return float(ref_score) - float(best_score)
    return float(best_score) - float(ref_score)


def _peak_series_for_group(df, factor_col, metric_key, value_col="mean"):
    if df.empty or factor_col not in df.columns or value_col not in df.columns:
        return pd.DataFrame(columns=[factor_col, "peak"])
    lower = metric_is_lower_better(metric_key)
    agg_name = "min" if lower else "max"
    view = (
        df.groupby(factor_col, dropna=False)[value_col]
        .agg(agg_name)
        .reset_index()
        .rename(columns={value_col: "peak"})
        .sort_values(by="peak", ascending=lower, kind="mergesort")
        .reset_index(drop=True)
    )
    return view


def _table_style_factor_dataset_stats(df, factor_col, metric_key, value_col="mean"):
    """Compute table-aligned average and peak from factor×dataset cells."""
    if (
        df is None
        or df.empty
        or factor_col not in df.columns
        or "dataset" not in df.columns
        or value_col not in df.columns
    ):
        return pd.DataFrame(columns=[factor_col, "avg_score", "peak_score", "cells"])
    lower = metric_is_lower_better(metric_key)
    cell_df = (
        df.groupby([factor_col, "dataset"], dropna=False)[value_col]
        .mean()
        .reset_index()
        .rename(columns={value_col: "cell_score"})
    )
    if cell_df.empty:
        return pd.DataFrame(columns=[factor_col, "avg_score", "peak_score", "cells"])
    return (
        cell_df.groupby(factor_col, dropna=False)["cell_score"]
        .agg(avg_score="mean", peak_score=("min" if lower else "max"), cells="count")
        .reset_index()
        .sort_values(by=["peak_score", "avg_score"], ascending=[lower, lower], kind="mergesort")
        .reset_index(drop=True)
    )


def _find_close_candidates(rank_df, score_col, metric_key, top_n=2):
    if rank_df.empty or len(rank_df) < 2:
        return []
    lower = metric_is_lower_better(metric_key)
    scale = _dominance_scale_from_values(rank_df[score_col])
    best = float(rank_df.iloc[0][score_col])
    out = []
    for _, row in rank_df.iloc[1:].iterrows():
        val = float(row[score_col])
        if lower:
            rel_gap = (val - best) / max(scale, 1e-12)
        else:
            rel_gap = (best - val) / max(scale, 1e-12)
        if rel_gap <= DOMINANCE_CLOSE_GAP:
            out.append(row)
        if len(out) >= top_n:
            break
    return out


def _compute_factor_dominance(df, factor_col, metric_key, context_cols=None, score_col="mean"):
    if df is None or df.empty or factor_col not in df.columns or score_col not in df.columns:
        return pd.DataFrame(), 0
    work = df.copy()
    work = work[pd.notna(work[factor_col]) & pd.notna(work[score_col])]
    if work.empty:
        return pd.DataFrame(), 0
    if context_cols is None:
        excluded = {factor_col, score_col}
        context_cols = [c for c in ["dataset", "method", "method_display", "model", "optimizer", "batch_size", "cd_lr", "epochs", "known_count"] if c in work.columns and c not in excluded]
    context_cols = [c for c in context_cols if c in work.columns and c != factor_col]
    if not context_cols:
        return pd.DataFrame(), 0

    lower = metric_is_lower_better(metric_key)
    scale = _dominance_scale_from_values(work[score_col])
    wins = defaultdict(int)
    margins = defaultdict(list)
    context_scores = defaultdict(list)
    context_count = 0
    for _, grp in work.groupby(context_cols, dropna=False):
        local = grp[[factor_col, score_col]].dropna()
        if local[factor_col].nunique(dropna=True) < 2:
            continue
        local = (
            local.groupby(factor_col, dropna=False)[score_col]
            .mean()
            .reset_index()
            .sort_values(by=score_col, ascending=lower, kind="mergesort")
            .reset_index(drop=True)
        )
        if len(local) < 2:
            continue
        for _, row_local in local.iterrows():
            context_scores[row_local[factor_col]].append(float(row_local[score_col]))
        context_count += 1
        winner = local.iloc[0]
        runner = local.iloc[1]
        winner_val = winner[factor_col]
        wins[winner_val] += 1
        if lower:
            delta = float(runner[score_col]) - float(winner[score_col])
        else:
            delta = float(winner[score_col]) - float(runner[score_col])
        margin = float(delta / max(scale, 1e-12))
        if np.isfinite(margin):
            margins[winner_val].append(float(margin))

    if context_count == 0:
        return pd.DataFrame(), 0
    rows = []
    for value in sorted(work[factor_col].dropna().unique(), key=lambda v: str(v)):
        win_cnt = int(wins.get(value, 0))
        mags = margins.get(value, [])
        scores = context_scores.get(value, [])
        avg_margin = float(np.mean(mags)) if mags else 0.0
        peak_margin = float(np.max(mags)) if mags else 0.0
        if scores:
            mean_score = float(np.mean(scores))
            peak_score = float(np.min(scores)) if lower else float(np.max(scores))
        else:
            mean_score = np.nan
            peak_score = np.nan
        rows.append(
            {
                "value": value,
                "wins": win_cnt,
                "contexts": int(context_count),
                "win_rate": float(win_cnt / context_count),
                "avg_margin": avg_margin,
                "peak_margin": peak_margin,
                "mean_score": mean_score,
                "peak_score": peak_score,
            }
        )
    dom_df = pd.DataFrame(rows)
    if dom_df.empty:
        return dom_df, context_count
    dom_df = dom_df.sort_values(
        by=["win_rate", "avg_margin", "peak_margin", "mean_score"],
        ascending=[False, False, False, metric_is_lower_better(metric_key)],
        kind="mergesort",
    ).reset_index(drop=True)
    dom_df["dominance_level"] = dom_df.apply(
        lambda r: _dominance_level(r["win_rate"], r["avg_margin"], r["peak_margin"]),
        axis=1,
    )
    return dom_df, context_count

# ---------------------------------------------------------------------------
# Hyperparameter extended-analysis helpers
# ---------------------------------------------------------------------------

_HP_DELTA_DEFAULT = 2.0
_HP_COLLAPSE_THRESHOLD = 10.0
_HP_TOPK_FRACTION = 0.20
_HP_TOPK_MIN = 3


def _hp_scale_factor(scores):
    """1.0 for 0-100 scale, 0.01 for 0-1 scale."""
    if len(scores) == 0:
        return 1.0
    return 1.0 if float(np.nanmax(scores)) > 1.5 else 0.01


def _format_factor_value(factor_col, value):
    if factor_col == "cd_lr":
        return format_lr_value(value)
    if factor_col == "batch_size":
        return str(int(value)) if pd.notna(value) else "—"
    return str(value)


def _compute_extended_hp_stats(scores, metric_key, best_score_dataset, sf):
    """Extended statistics for one HP value's score distribution.

    *scores* — 1-D array-like of individual scores.
    *sf* — scale factor from ``_hp_scale_factor``.
    Returns dict or None.
    """
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return None

    lower = metric_is_lower_better(metric_key)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    median_val = float(np.median(arr))
    q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr_val = q3 - q1

    if lower:
        best_val = float(np.min(arr))
        sorted_best_first = np.sort(arr)
    else:
        best_val = float(np.max(arr))
        sorted_best_first = np.sort(arr)[::-1]

    k = min(max(_HP_TOPK_MIN, math.ceil(_HP_TOPK_FRACTION * n)), n)
    topk_mean = float(np.mean(sorted_best_first[:k]))

    delta = _HP_DELTA_DEFAULT * sf
    if lower:
        p_high = float(np.sum(arr <= best_score_dataset + delta)) / n
    else:
        p_high = float(np.sum(arr >= best_score_dataset - delta)) / n

    collapse_th = _HP_COLLAPSE_THRESHOLD * sf
    if lower:
        collapse_bound = (100.0 * sf) - collapse_th if sf < 1.0 else 100.0 - _HP_COLLAPSE_THRESHOLD
        collapse_rate = float(np.sum(arr >= collapse_bound)) / n
        success_mask = arr < collapse_bound
    else:
        collapse_rate = float(np.sum(arr <= collapse_th)) / n
        success_mask = arr > collapse_th

    successful_arr = arr[success_mask]
    successful_median = float(np.median(successful_arr)) if len(successful_arr) > 0 else None

    return {
        "mean": mean_val, "best": best_val, "std": std_val,
        "median": median_val, "q1": q1, "q3": q3, "iqr": iqr_val,
        "topk_mean": topk_mean, "p_high": p_high,
        "collapse_rate": collapse_rate, "successful_median": successful_median,
        "n": n,
    }


def _hp_is_better(a, b, metric_key):
    """True when *a* is a better score than *b*."""
    return a < b if metric_is_lower_better(metric_key) else a > b


def _hp_diff_signed(a, b, metric_key):
    """Signed advantage of *a* over *b* (positive = a is better)."""
    return b - a if metric_is_lower_better(metric_key) else a - b


def _hp_aggregate_qualitative_tail(vs, group, metric_key, sf):
    """Qualitative clause only (after the semicolon) for Option-1 aggregate sentences.

    Mean, best, std, and P(high) are stated in the fixed prefix; this returns the
    interpretive tail starting with a lowercase pronoun where possible.
    """
    if len(group) < 2:
        return ""

    others = {k: v for k, v in group.items() if v is not vs}
    if not others:
        return ""

    lower = metric_is_lower_better(metric_key)

    all_stats = list(group.values())
    grp_best = min(s["best"] for s in all_stats) if lower else max(s["best"] for s in all_stats)
    grp_max_mean = min(s["mean"] for s in all_stats) if lower else max(s["mean"] for s in all_stats)
    grp_max_median = min(s["median"] for s in all_stats) if lower else max(s["median"] for s in all_stats)
    grp_max_topk = min(s["topk_mean"] for s in all_stats) if lower else max(s["topk_mean"] for s in all_stats)
    grp_max_p_high = max(s["p_high"] for s in all_stats)
    grp_min_collapse = min(s["collapse_rate"] for s in all_stats)
    grp_median_collapse = float(np.median([s["collapse_rate"] for s in all_stats]))
    grp_median_std = float(np.median([s["std"] for s in all_stats]))
    sm_list = [s["successful_median"] for s in all_stats if s["successful_median"] is not None]
    grp_max_succ_med = (min(sm_list) if lower else max(sm_list)) if sm_list else None

    best_diff = abs(vs["best"] - grp_best)
    mean_adv = _hp_diff_signed(vs["mean"], grp_max_mean, metric_key)
    topk_diff = abs(vs["topk_mean"] - grp_max_topk)

    t_mean = 2.0 * sf
    t_median = 1.5 * sf
    t_best = 1.0 * sf
    t_topk = 1.0 * sf
    t_std_ratio = 0.85
    t_p_high = 0.15
    t_collapse = 0.10

    # --- Rule D: Mean dragged down by failures ---
    if (
        mean_adv < -t_mean
        and vs["collapse_rate"] >= grp_min_collapse + t_collapse
        and vs["successful_median"] is not None
        and grp_max_succ_med is not None
        and abs(vs["successful_median"] - grp_max_succ_med) <= 1.5 * sf
    ):
        return (
            f"its lower average appears driven largely by collapse frequency rather than weak "
            f"successful runs (collapse {vs['collapse_rate']:.0%} vs group-low {grp_min_collapse:.0%})."
        )

    # --- Rule A: Reliable high performer ---
    if (
        best_diff <= t_best
        and vs["p_high"] >= grp_max_p_high - 0.05
        and abs(vs["median"] - grp_max_median) <= t_median
        and vs["collapse_rate"] <= grp_median_collapse + 0.01
    ):
        return (
            "it is the most reliable option in this group, combining competitive top-end "
            "performance with the strongest consistency in the high-performing regime."
        )

    # --- Rule B: High ceiling but fragile ---
    if (
        best_diff <= t_best
        and topk_diff <= t_topk
        and vs["collapse_rate"] >= grp_min_collapse + t_collapse
        and vs["std"] >= 1.5 * grp_median_std
    ):
        return (
            f"it shows a more fragile regime than alternatives, with elevated spread and a "
            f"higher collapse rate ({vs['collapse_rate']:.0%})."
        )

    # --- Rule C: Safe default ---
    has_safe_adv = any(
        _hp_diff_signed(vs["mean"], o["mean"], metric_key) >= t_mean
        and _hp_diff_signed(vs["median"], o["median"], metric_key) >= t_median
        and vs["std"] <= t_std_ratio * o["std"]
        for o in others.values()
        if o["std"] > 0
    )
    if has_safe_adv and vs["p_high"] >= grp_max_p_high - 0.05:
        return (
            "it is the safer default in this group, with stronger typical performance and "
            "narrower spread than competitors that meet the stability checks."
        )

    # --- Rule E: Strong typical but slightly capped ---
    if (
        abs(vs["median"] - grp_max_median) <= t_median
        and vs["std"] <= grp_median_std
        and best_diff > t_best
    ):
        return (
            "it delivers consistent bulk performance even though its best observed score "
            "sits slightly below the very best in the group."
        )

    # --- Rule F: Opportunistic ---
    if (
        topk_diff <= 2.0 * sf
        and best_diff <= 2.0 * sf
        and vs["p_high"] < grp_max_p_high - t_p_high
        and vs["std"] >= grp_median_std
    ):
        return (
            "it can reach the strong regime in select runs but lacks broad reliability "
            "across the search space."
        )

    # --- Rule G: Fallback neutral ---
    return (
        "overall it sits in the middle of the pack without clearly dominating stability "
        "or top-end contribution relative to alternatives."
    )


def _format_hp_aggregate_sentence_option1(val_label, s, metric_key, qualitative_tail):
    """Option 1: stats prefix + semicolon + qualitative tail (single readable line)."""
    fmv = format_metric_value
    lower = metric_is_lower_better(metric_key)
    if lower:
        peak_seg = f"reaches its best (lowest) value of {accent_value(fmv(metric_key, s['best']))}"
    else:
        peak_seg = f"peaks at {accent_value(fmv(metric_key, s['best']))}"
    p_high_txt = f"{s['p_high']:.0%}" if s.get("p_high") is not None else "—"
    tail = qualitative_tail or (
        "under the current filters this is the only level at this factor, "
        "so pairwise contrasts are unavailable."
    )
    return (
        f"**{val_label}** averages {accent_value(fmv(metric_key, s['mean']))}, "
        f"{peak_seg}, "
        f"with spread {accent_value(fmv(metric_key, s['std']))} "
        f"and reaches the strong regime in {accent_value(p_high_txt)} of runs; "
        f"{tail}"
    )


# ---------------------------------------------------------------------------
# Slice analysis helpers (win counts by method / model)
# ---------------------------------------------------------------------------

def _compute_slice_wins(df_metric, factor_col, metric_key):
    """Win counts for *factor_col* across (dataset, method, model) slices.

    Returns ``(wins_total, wins_by_method, wins_by_model, n_slices,
               top2_total)`` where each ``wins_*`` is a ``{value: count}`` dict
    and ``top2_total`` counts how often a value appears in the top-2 of a
    slice.
    """
    lower = metric_is_lower_better(metric_key)
    slices = df_metric.groupby(["dataset", "method", "model"], dropna=False)

    wins_total: dict = defaultdict(int)
    top2_total: dict = defaultdict(int)
    wins_by_method: dict = defaultdict(lambda: defaultdict(int))
    wins_by_model: dict = defaultdict(lambda: defaultdict(int))
    n_slices = 0

    for (ds, meth, mdl), grp in slices:
        agg = grp.groupby(factor_col, dropna=False)["mean"].mean().reset_index()
        if agg.empty:
            continue
        agg_sorted = agg.sort_values("mean", ascending=lower, kind="mergesort").reset_index(drop=True)
        n_slices += 1
        winner = agg_sorted.iloc[0][factor_col]
        wins_total[winner] += 1
        wins_by_method[winner][meth] += 1
        wins_by_model[winner][mdl] += 1
        for v in agg_sorted.head(min(2, len(agg_sorted)))[factor_col]:
            top2_total[v] += 1

    return dict(wins_total), dict(wins_by_method), dict(wins_by_model), n_slices, dict(top2_total)


def _generate_slice_sentences(factor_col, factor_label, wins_total, wins_by_method,
                              wins_by_model, n_slices, top2_total):
    """Rule-based sentences for the slice-level analysis of one factor.

    Returns a list of sentence strings.
    """
    if n_slices == 0:
        return []
    sentences: list[str] = []
    win_rates = {v: c / n_slices for v, c in wins_total.items()}

    dominant = [(v, r) for v, r in win_rates.items() if r >= 0.70]

    # --- S1: Globally dominant ---
    if dominant:
        v, r = max(dominant, key=lambda x: x[1])
        fv = _format_factor_value(factor_col, v)
        sentences.append(
            f"{fv} is the dominant {factor_label.lower()} across fixed method-model slices, "
            f"winning {wins_total[v]}/{n_slices} local comparisons."
        )
    else:
        max_rate = max(win_rates.values()) if win_rates else 0
        # --- S2: Mixed preference ---
        if max_rate < 0.60:
            sentences.append(
                f"No single {factor_label.lower()} value dominates across slices; "
                f"preference depends strongly on method-model context."
            )

    # --- S3 / S4: method- or model-specific advantage ---
    for val, by_m in wins_by_method.items():
        if val in [v for v, _ in dominant]:
            continue
        for meth, cnt in by_m.items():
            slices_in_method = sum(1 for (v2, bm2) in wins_by_method.items() for m2, c2 in bm2.items() if m2 == meth)
            if slices_in_method > 0 and cnt / slices_in_method >= 0.70 and slices_in_method >= 2:
                fv = _format_factor_value(factor_col, val)
                sentences.append(
                    f"{fv} is especially competitive for {meth}, indicating a method-dependent preference."
                )

    for val, by_mdl in wins_by_model.items():
        if val in [v for v, _ in dominant]:
            continue
        for mdl, cnt in by_mdl.items():
            slices_in_model = sum(1 for (v2, bm2) in wins_by_model.items() for m2, c2 in bm2.items() if m2 == mdl)
            if slices_in_model > 0 and cnt / slices_in_model >= 0.70 and slices_in_model >= 2:
                fv = _format_factor_value(factor_col, val)
                sentences.append(
                    f"{fv} appears especially favorable for {mdl} configurations."
                )

    # --- S5: Strong top-end contributor without broad dominance ---
    for val, rate in win_rates.items():
        if val in [v for v, _ in dominant]:
            continue
        if 0.30 <= rate <= 0.55:
            t2 = top2_total.get(val, 0)
            if t2 >= n_slices * 0.50:
                fv = _format_factor_value(factor_col, val)
                sentences.append(
                    f"{fv} does not dominate across all slices, but it contributes "
                    f"several of the strongest local configurations (top-2 in {t2}/{n_slices})."
                )

    return sentences


def _format_hp_config_text(row, include_model=True):
    model_txt = f"model {accent_value(row.get('model', '—'))}, " if include_model else ""
    bs_val = row.get("batch_size")
    bs_txt = str(int(bs_val)) if pd.notna(bs_val) else "—"
    known_count = row.get("known_count")
    if pd.notna(known_count):
        try:
            known_txt = f"{int(known_count)}"
        except Exception:
            known_txt = str(known_count)
    else:
        known_txt = "—"
    return (
        f"{model_txt}optimizer {accent_value(row.get('optimizer', '—'))}, "
        f"batch size {accent_value(bs_txt)}, "
        f"learning rate {accent_value(format_lr_value(row.get('cd_lr')))}, "
        f"known classes {accent_value(known_txt)}, "
        f"epochs {accent_value(row.get('epochs', '—'))}"
    )


# ---------------------------------------------------------------------------
# Model / method analysis — relative peer-comparison within each dataset
# ---------------------------------------------------------------------------

_PEER_SLICE_TOPK_FRACTION = 0.20
_PEER_SLICE_TOPK_MIN = 3
_PEER_SLICE_REGION_FRACTION = 0.15
_PEER_SLICE_REGION_MIN = 5
_PEER_SLICE_DELTA = 2.0
_PEER_SLICE_COLLAPSE_THRESHOLD = 10.0


def _compute_peer_slice_stats(all_scores_dataset, group_scores, metric_key, sf):
    """Extended stats for one peer group's score distribution within a dataset.

    *group_scores* — scores for one model or one method. Returns dict or None.
    """
    arr = np.asarray(group_scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return None

    lower = metric_is_lower_better(metric_key)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    median_val = float(np.median(arr))
    q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr_val = q3 - q1

    if lower:
        best_val = float(np.min(arr))
        worst_val = float(np.max(arr))
        sorted_best = np.sort(arr)
    else:
        best_val = float(np.max(arr))
        worst_val = float(np.min(arr))
        sorted_best = np.sort(arr)[::-1]

    k = min(max(_PEER_SLICE_TOPK_MIN, math.ceil(_PEER_SLICE_TOPK_FRACTION * n)), n)
    topk_mean = float(np.mean(sorted_best[:k]))

    all_arr = np.asarray(all_scores_dataset, dtype=float)
    all_arr = all_arr[np.isfinite(all_arr)]
    dataset_best = float(np.min(all_arr)) if lower else float(np.max(all_arr))
    delta = _PEER_SLICE_DELTA * sf
    if lower:
        p_high = float(np.sum(arr <= dataset_best + delta)) / n
    else:
        p_high = float(np.sum(arr >= dataset_best - delta)) / n

    collapse_th = _PEER_SLICE_COLLAPSE_THRESHOLD * sf
    if lower:
        collapse_bound = (100.0 * sf) - collapse_th if sf < 1.0 else 100.0 - _PEER_SLICE_COLLAPSE_THRESHOLD
        collapse_rate = float(np.sum(arr >= collapse_bound)) / n
        success_mask = arr < collapse_bound
    else:
        collapse_rate = float(np.sum(arr <= collapse_th)) / n
        success_mask = arr > collapse_th

    successful_arr = arr[success_mask]
    successful_median = float(np.median(successful_arr)) if len(successful_arr) > 0 else None

    peak_gap = abs(best_val - median_val)

    total_runs = len(all_arr)
    region_k = max(_PEER_SLICE_REGION_MIN, math.ceil(_PEER_SLICE_REGION_FRACTION * total_runs))

    if lower:
        top_region_threshold = np.partition(all_arr, min(region_k, len(all_arr) - 1))[:region_k].max()
        top_count = int(np.sum(arr <= top_region_threshold))
        bottom_region_threshold = np.partition(all_arr, -min(region_k, len(all_arr)))[-region_k:].min()
        bottom_count = int(np.sum(arr >= bottom_region_threshold))
    else:
        top_sorted_all = np.sort(all_arr)[::-1]
        top_cutoff = top_sorted_all[min(region_k - 1, len(top_sorted_all) - 1)]
        top_count = int(np.sum(arr >= top_cutoff))
        bottom_sorted_all = np.sort(all_arr)
        bottom_cutoff = bottom_sorted_all[min(region_k - 1, len(bottom_sorted_all) - 1)]
        bottom_count = int(np.sum(arr <= bottom_cutoff))

    actual_top_k = min(region_k, total_runs)
    actual_bot_k = min(region_k, total_runs)
    top_region_share = top_count / actual_top_k if actual_top_k > 0 else 0.0
    bottom_region_share = bottom_count / actual_bot_k if actual_bot_k > 0 else 0.0

    return {
        "mean": mean_val, "best": best_val, "worst": worst_val, "std": std_val,
        "median": median_val, "q1": q1, "q3": q3, "iqr": iqr_val,
        "topk_mean": topk_mean, "p_high": p_high,
        "collapse_rate": collapse_rate, "successful_median": successful_median,
        "peak_gap": peak_gap,
        "top_region_share": top_region_share, "bottom_region_share": bottom_region_share,
        "n": n,
    }


def _classify_peer_slice_profile(ms, all_stats, metric_key, sf, slice_kind):
    """Assign profile rule (M1–M7) and return ``(rule_id, qualitative_tail)``.

    *slice_kind* — ``"model"`` or ``"method"`` (wording in tails).
    *qualitative_tail* is prose only (no mean/best/std).
    """
    if slice_kind not in ("model", "method"):
        slice_kind = "model"

    if len(all_stats) < 2:
        peer_plural = "models" if slice_kind == "model" else "methods"
        return "M7", (
            f"with no other {peer_plural} in view under these filters, peer comparisons on this "
            "dataset are unavailable."
        )

    lower = metric_is_lower_better(metric_key)
    peers = list(all_stats.values())

    def _best_peer(key, low=False):
        return min(s[key] for s in peers) if low else max(s[key] for s in peers)

    grp_best_best = _best_peer("best", low=lower)
    grp_best_mean = _best_peer("mean", low=lower)
    grp_best_median = _best_peer("median", low=lower)
    grp_best_topk = _best_peer("topk_mean", low=lower)
    grp_best_p_high = _best_peer("p_high")
    grp_min_std = _best_peer("std", low=True)
    grp_median_std = float(np.median([s["std"] for s in peers]))
    grp_min_collapse = _best_peer("collapse_rate", low=True)
    grp_median_peak_gap = float(np.median([s["peak_gap"] for s in peers]))

    def _gap(mine, best_val):
        return abs(mine - best_val)

    best_gap = _gap(ms["best"], grp_best_best)
    mean_gap = _gap(ms["mean"], grp_best_mean)
    median_gap = _gap(ms["median"], grp_best_median)
    topk_gap = _gap(ms["topk_mean"], grp_best_topk)
    p_high_gap = grp_best_p_high - ms["p_high"]

    t_mean = 2.0 * sf
    t_median = 1.5 * sf
    t_best = 1.0 * sf
    t_topk = 1.0 * sf

    # --- M1: Weak / non-competitive ---
    if (
        mean_gap >= 5.0 * sf
        and topk_gap >= 4.0 * sf
        and ms["p_high"] <= 0.10
    ):
        if slice_kind == "model":
            m1_txt = (
                "relative to the stronger architectures here, it rarely enters the "
                "strong-performance regime and contributes little to the top end."
            )
        else:
            m1_txt = (
                "relative to the stronger methods on this dataset, it rarely enters the "
                "strong-performance regime and contributes little to the top end."
            )
        return "M1", m1_txt

    # --- M2: Reliable high performer ---
    if (
        best_gap <= t_best
        and topk_gap <= t_topk
        and median_gap <= t_median
        and p_high_gap <= 0.05
        and ms["std"] <= grp_median_std * 1.15
        and ms["collapse_rate"] <= grp_min_collapse + 0.10
        and ms["top_region_share"] >= 0.20
    ):
        return "M2", (
            "it is the most dependable high performer in this group, pairing a competitive "
            "ceiling with peer-leading access to the strong regime without a volatility penalty."
        )

    # --- M3: High ceiling but unstable ---
    if (
        best_gap <= 0.5 * sf
        and topk_gap <= t_topk
        and ms["top_region_share"] >= 0.30
        and ms["std"] >= 1.5 * grp_median_std
        and (
            ms["collapse_rate"] >= grp_min_collapse + 0.10
            or ms["bottom_region_share"] >= 0.40
            or mean_gap >= t_mean
        )
    ):
        if ms["top_region_share"] >= 0.50:
            top_clause = "among peers it accounts for most of the highest-scoring runs"
        elif ms["top_region_share"] >= 0.30:
            top_clause = "among peers it contributes heavily to the upper tail"
        else:
            top_clause = "among peers it reaches elite scores in favorable settings"
        if ms["bottom_region_share"] >= 0.50:
            bot_clause = ", while also contributing disproportionately to the weakest runs"
        elif ms["bottom_region_share"] >= 0.30:
            bot_clause = ", while still accounting for a notable share of poor outcomes"
        else:
            bot_clause = ""
        other_peers = "models" if slice_kind == "model" else "methods"
        return "M3", (
            f"{top_clause}{bot_clause}; overall it is a high-ceiling, high-risk option "
            f"compared with the other {other_peers} on this dataset."
        )

    # --- M4: Top-end contributor without strong typical performance ---
    if (
        (topk_gap <= t_topk or ms["top_region_share"] >= 0.30)
        and best_gap <= t_best
        and (mean_gap >= t_mean or median_gap >= t_median)
    ):
        ent = "architecture" if slice_kind == "model" else "training method"
        return "M4", (
            "although typical-case strength lags the leaders, it stays relevant because "
            f"several of the strongest configurations on this dataset still involve this {ent}."
        )

    # --- M5: Stable baseline ---
    if (
        mean_gap <= t_mean
        and median_gap <= t_median
        and ms["std"] <= grp_min_std * 1.15
        and ms["collapse_rate"] <= 0.05
    ):
        alt = "model" if slice_kind == "model" else "method"
        return "M5", (
            "among peers it offers the cleanest stability–quality tradeoff, even when "
            f"another {alt} occasionally posts a slightly higher peak."
        )

    # --- M6: Opportunistic / spiky ---
    if (
        best_gap <= 2.0 * sf
        and ms["p_high"] < 0.35
        and ms["peak_gap"] >= grp_median_peak_gap + 2.0 * sf
        and ms["std"] >= grp_median_std
    ):
        return "M6", (
            "it can spike to strong results in select settings, but those peaks are not "
            "broadly repeatable across the search space."
        )

    # --- M7: Balanced contender ---
    return "M7", (
        "overall it sits in the middle of the pack without clearly dominating stability "
        "or ceiling relative to the alternatives on this dataset."
    )


def _format_peer_slice_paragraph_option1(slice_name, ms, metric_key, qualitative_tail):
    """Option 1: one verbal paragraph — stats first, then interpretive tail (model or method)."""
    fmv = format_metric_value
    lower = metric_is_lower_better(metric_key)
    if lower:
        peak_seg = f"its best (lowest) observed value is {accent_value(fmv(metric_key, ms['best']))}"
        floor_seg = f"its worst (highest) is {accent_value(fmv(metric_key, ms['worst']))}"
    else:
        peak_seg = f"peaks at {accent_value(fmv(metric_key, ms['best']))}"
        floor_seg = f"bottoms out at {accent_value(fmv(metric_key, ms['worst']))}"
    p_high_txt = f"{ms['p_high']:.0%}"
    coll_txt = f"{ms['collapse_rate']:.0%}"
    n_runs = int(ms["n"])
    return (
        f"**{slice_name}** averages {accent_value(fmv(metric_key, ms['mean']))}, "
        f"{peak_seg}, {floor_seg}, "
        f"with spread {accent_value(fmv(metric_key, ms['std']))} over {n_runs} runs; "
        f"it reaches the strong regime in {accent_value(p_high_txt)} of runs and "
        f"collapse occurs in {accent_value(coll_txt)} of runs; "
        f"{qualitative_tail}"
    )


def _detect_slice_patterns(runs_df_slice, metric_key, region="top", include_model=False):
    """Dominant factors in a slice's top or bottom region runs (HP; optionally model).

    Returns list of pattern strings.
    """
    if runs_df_slice.empty or len(runs_df_slice) < 3:
        return []
    lower = metric_is_lower_better(metric_key)
    sorted_runs = runs_df_slice.sort_values("score", ascending=(lower if region == "top" else not lower))
    k = max(3, math.ceil(0.25 * len(sorted_runs)))
    region_df = sorted_runs.head(k)
    patterns = []
    factor_specs = []
    if include_model and "model" in region_df.columns:
        factor_specs.append(("model", "model"))
    factor_specs.extend(
        [
            ("optimizer", "optimizer"),
            ("cd_lr", "learning rate"),
            ("batch_size", "batch size"),
        ]
    )
    for col, label in factor_specs:
        if col not in region_df.columns:
            continue
        vals = region_df[col].dropna()
        if vals.empty:
            continue
        top_val = vals.value_counts().iloc[0]
        top_frac = top_val / len(vals)
        if top_frac >= 0.60:
            val_name = vals.value_counts().index[0]
            if col == "cd_lr":
                val_name = format_lr_value(val_name)
            elif col == "batch_size":
                try:
                    val_name = str(int(val_name))
                except Exception:
                    val_name = str(val_name)
            patterns.append(f"{label} {val_name}")
    return patterns


def _peer_dataset_landscape_sentence(profiles, all_stats, metric_key, slice_kind):
    """One summary sentence for the dataset-level peer comparison."""
    rules = {name: r for name, (r, _) in profiles.items()}

    stable = [m for m, r in rules.items() if r == "M5"]
    ceiling = [m for m, r in rules.items() if r in ("M3", "M4")]
    reliable = [m for m, r in rules.items() if r == "M2"]

    if slice_kind == "method":
        if reliable:
            m = reliable[0]
            return (
                f"{m} stands out as the strongest all-around training method here, leading on both "
                f"reliability and top-end competitiveness."
            )
        if stable and ceiling:
            sm, cm = stable[0], ceiling[0]
            return (
                f"The method landscape shows a clear stability–ceiling tradeoff: "
                f"{sm} is the safer baseline, while {cm} provides the strongest top-end performance."
            )
        return (
            "No single method dominates all axes on this dataset; the choice depends on "
            "whether stability or top-end performance is prioritized."
        )

    if slice_kind == "known":
        if reliable:
            k = reliable[0]
            return (
                f"{k} known classes gives the strongest all-around operating point here, combining "
                f"reliability with competitive top-end performance."
            )
        if stable and ceiling:
            sk, ck = stable[0], ceiling[0]
            return (
                f"The known-class landscape shows a stabilityâ€“ceiling tradeoff: "
                f"{sk} known classes is the safer operating point, while {ck} known classes carries the stronger ceiling."
            )
        return (
            "No single known-class setting dominates all axes on this dataset; the effect depends on "
            "whether stability or top-end performance is prioritized."
        )

    if reliable:
        m = reliable[0]
        return (
            f"{m} stands out as the strongest all-around architecture, leading on both "
            f"reliability and top-end competitiveness."
        )
    if stable and ceiling:
        sm, cm = stable[0], ceiling[0]
        return (
            f"The model landscape shows a clear stability–ceiling tradeoff: "
            f"{sm} is the safer baseline, while {cm} provides the strongest top-end performance."
        )
    return (
        "No single model dominates all axes on this dataset; the choice depends on "
        "whether stability or top-end performance is prioritized."
    )


def _render_peer_slice_analysis(
    runs_df,
    df_metric,
    metric_key,
    group_col,
    slice_kind,
    *,
    empty_caption,
    pattern_include_model,
    group_display_formatter=None,
):
    """Shared renderer for model tab (*group_col* ``model``) and method tab (``method``)."""
    use_runs = runs_df is not None and not runs_df.empty
    source = runs_df if use_runs else df_metric
    score_col = "score" if use_runs else "mean"

    if source.empty or group_col not in source.columns:
        st.caption(empty_caption)
        return

    ordered_datasets = [d for d in ALL_DATASETS_FIXED if d in set(source["dataset"].unique())] + [
        d for d in sorted(source["dataset"].unique()) if d not in ALL_DATASETS_FIXED
    ]

    for dataset in ordered_datasets:
        ds_src = source[source["dataset"] == dataset]
        all_scores = ds_src[score_col].dropna().values
        if len(all_scores) == 0:
            continue

        sf = _hp_scale_factor(all_scores)
        ds_name = DATASET_DISPLAY_NAMES.get(dataset, dataset)
        st.markdown(f"#### {ds_name}")

        groups = sorted(ds_src[group_col].dropna().unique())
        if not groups:
            continue

        all_stats: dict = {}
        for g in groups:
            g_scores = ds_src[ds_src[group_col] == g][score_col].dropna().values
            s = _compute_peer_slice_stats(all_scores, g_scores, metric_key, sf)
            if s is not None:
                all_stats[g] = s

        if not all_stats:
            continue

        lower = metric_is_lower_better(metric_key)
        sorted_groups = sorted(
            all_stats.keys(),
            key=lambda x: all_stats[x]["mean"],
            reverse=not lower,
        )

        profiles: dict = {}
        for g in sorted_groups:
            ms = all_stats[g]
            rule_id, qual_tail = _classify_peer_slice_profile(
                ms, all_stats, metric_key, sf, slice_kind
            )
            profiles[g] = (rule_id, qual_tail)

        for g in sorted_groups:
            ms = all_stats[g]
            _, qual_tail = profiles[g]
            display_name = group_display_formatter(g) if group_display_formatter is not None else g
            para = _format_peer_slice_paragraph_option1(display_name, ms, metric_key, qual_tail)
            if use_runs:
                slice_runs = ds_src[ds_src[group_col] == g]
                top_pats = _detect_slice_patterns(
                    slice_runs, metric_key, region="top", include_model=pattern_include_model
                )
                if top_pats:
                    para += f" Its strongest runs concentrate under {', '.join(top_pats)}."
                bot_pats = _detect_slice_patterns(
                    slice_runs, metric_key, region="bottom", include_model=pattern_include_model
                )
                if bot_pats:
                    para += f" Most low-performing runs occur under {', '.join(bot_pats)}."
            st.markdown(para)

        landscape = _peer_dataset_landscape_sentence(profiles, all_stats, metric_key, slice_kind)
        st.markdown(f"*{landscape}*")


def _top_choice_line(df, metric_key, factor_col, factor_label):
    if df.empty or factor_col not in df.columns:
        return None
    view = _table_style_factor_dataset_stats(df, factor_col, metric_key, value_col="mean")
    if view.empty:
        return None
    best = view.iloc[0]
    close = _find_close_candidates(view, "peak_score", metric_key, top_n=2)
    best_txt = _safe_value_label(factor_col, best[factor_col])
    msg = (
        f"Best {factor_label}: {accent_value(best_txt)} "
        f"(peak {accent_value(format_metric_value(metric_key, best['peak_score']))}, "
        f"avg {accent_value(format_metric_value(metric_key, best['avg_score']))} across {int(best['cells'])} dataset-cells)."
    )
    if close:
        peers = ", ".join(_safe_value_label(factor_col, row[factor_col]) for row in close)
        msg += f" Close alternatives: {accent_value(peers)}."
    return msg


def _dominance_line(df, factor_col, metric_key, context_cols=None, factor_label="option"):
    dom_df, ctx = _compute_factor_dominance(
        df=df,
        factor_col=factor_col,
        metric_key=metric_key,
        context_cols=context_cols,
        score_col="mean",
    )
    if dom_df.empty or ctx == 0:
        return None
    scale = _dominance_scale_from_values(df["mean"]) if "mean" in df.columns else 1.0
    top_freq = dom_df.sort_values(by=["win_rate", "avg_margin", "peak_margin"], ascending=[False, False, False], kind="mergesort").iloc[0]

    freq_name = _safe_value_label(factor_col, top_freq["value"])
    avg_name = ""
    peak_name = ""
    freq_band = _frequency_band(float(top_freq["win_rate"]))
    avg_band = "low"
    peak_band = "low"
    freq_verb = _lead_verb_from_band(freq_band)
    avg_verb = "leads"
    peak_verb = "leads"
    table_stats = _table_style_factor_dataset_stats(df, factor_col, metric_key, value_col="mean")
    if table_stats.empty or len(table_stats) < 2:
        return (
            f"For {factor_label}, {accent_value(freq_name)} {freq_verb} by frequency with "
            f"{int(top_freq['wins'])}/{ctx} wins ({100.0 * float(top_freq['win_rate']):.1f}%)."
        )
    lower = metric_is_lower_better(metric_key)
    avg_rank_tbl = table_stats.sort_values(by=["avg_score", "peak_score"], ascending=[lower, lower], kind="mergesort").reset_index(drop=True)
    peak_rank_tbl = table_stats.sort_values(by=["peak_score", "avg_score"], ascending=[lower, lower], kind="mergesort").reset_index(drop=True)
    top_avg_tbl = avg_rank_tbl.iloc[0]
    second_avg_tbl = avg_rank_tbl.iloc[1]
    third_avg_tbl = avg_rank_tbl.iloc[2] if len(avg_rank_tbl) > 2 else None
    top_peak_tbl = peak_rank_tbl.iloc[0]
    second_peak_tbl = peak_rank_tbl.iloc[1]
    third_peak_tbl = peak_rank_tbl.iloc[2] if len(peak_rank_tbl) > 2 else None
    avg_adv_2 = _score_advantage(float(top_avg_tbl["avg_score"]), float(second_avg_tbl["avg_score"]), metric_key)
    peak_adv_2 = _score_advantage(float(top_peak_tbl["peak_score"]), float(second_peak_tbl["peak_score"]), metric_key)
    avg_adv_3 = (
        _score_advantage(float(top_avg_tbl["avg_score"]), float(third_avg_tbl["avg_score"]), metric_key)
        if third_avg_tbl is not None
        else np.nan
    )
    peak_adv_3 = (
        _score_advantage(float(top_peak_tbl["peak_score"]), float(third_peak_tbl["peak_score"]), metric_key)
        if third_peak_tbl is not None
        else np.nan
    )
    avg_med = float(avg_rank_tbl["avg_score"].median()) if len(avg_rank_tbl) > 2 else np.nan
    peak_med = float(peak_rank_tbl["peak_score"].median()) if len(peak_rank_tbl) > 2 else np.nan
    avg_adv_med = _score_advantage(float(top_avg_tbl["avg_score"]), avg_med, metric_key) if np.isfinite(avg_med) else np.nan
    peak_adv_med = _score_advantage(float(top_peak_tbl["peak_score"]), peak_med, metric_key) if np.isfinite(peak_med) else np.nan

    avg_leader_name = _safe_value_label(factor_col, top_avg_tbl[factor_col])
    peak_leader_name = _safe_value_label(factor_col, top_peak_tbl[factor_col])
    if freq_name == avg_leader_name == peak_leader_name:
        line = (
            f"For {factor_label}, {accent_value(freq_name)} is the clear all-around leader under current filters. "
            f"It {freq_verb} by frequency with {int(top_freq['wins'])}/{ctx} wins "
            f"({100.0 * float(top_freq['win_rate']):.1f}%)."
        )
    else:
        line = (
            f"For {factor_label}, leadership is split across contenders. "
            f"{accent_value(freq_name)} {freq_verb} by frequency with {int(top_freq['wins'])}/{ctx} wins "
            f"({100.0 * float(top_freq['win_rate']):.1f}%), while "
            f"{accent_value(avg_leader_name)} and {accent_value(peak_leader_name)} set the strongest mean/peak gaps."
        )

    line += (
        f" The mean performance margin is {100.0 * float(avg_adv_2) / max(scale, 1e-12):.2f}% ahead of "
        f"{accent_value(_safe_value_label(factor_col, second_avg_tbl[factor_col]))}"
    )
    if np.isfinite(avg_adv_3):
        line += (
            f", {100.0 * float(avg_adv_3) / max(scale, 1e-12):.2f}% ahead of "
            f"{accent_value(_safe_value_label(factor_col, third_avg_tbl[factor_col]))}"
        )
    if np.isfinite(avg_adv_med):
        line += f", and {100.0 * float(avg_adv_med) / max(scale, 1e-12):.2f}% ahead of the median."
    else:
        line += "."

    line += (
        f" The peak margin is {100.0 * float(peak_adv_2) / max(scale, 1e-12):.2f}% ahead of "
        f"{accent_value(_safe_value_label(factor_col, second_peak_tbl[factor_col]))}"
    )
    if np.isfinite(peak_adv_3):
        line += (
            f", {100.0 * float(peak_adv_3) / max(scale, 1e-12):.2f}% ahead of "
            f"{accent_value(_safe_value_label(factor_col, third_peak_tbl[factor_col]))}"
        )
    if np.isfinite(peak_adv_med):
        line += f", and {100.0 * float(peak_adv_med) / max(scale, 1e-12):.2f}% ahead of the median."
    else:
        line += "."

    return line


def _render_entity_perspective(df_metric, metric_key, entity_col, entity_label):
    if df_metric.empty or entity_col not in df_metric.columns:
        st.caption(f"No rows available for {entity_label} analysis.")
        return
    for entity_value, grp in df_metric.groupby(entity_col, dropna=False):
        if grp.empty:
            continue
        st.markdown(f"#### {_safe_value_label(entity_col, entity_value)}")
        lower = metric_is_lower_better(metric_key)
        ds = (
            grp.groupby("dataset", dropna=False)["mean"]
            .mean()
            .reset_index()
            .sort_values(by="mean", ascending=lower, kind="mergesort")
            .reset_index(drop=True)
            if "dataset" in grp.columns
            else pd.DataFrame()
        )
        if not ds.empty:
            best_ds = ds.iloc[0]
            close_ds = _find_close_candidates(ds, "mean", metric_key, top_n=2)
            msg = (
                f"Best dataset: {accent_value(DATASET_DISPLAY_NAMES.get(best_ds['dataset'], best_ds['dataset']))} "
                f"(mean {accent_value(format_metric_value(metric_key, best_ds['mean']))})."
            )
            if close_ds:
                peers = ", ".join(DATASET_DISPLAY_NAMES.get(r["dataset"], r["dataset"]) for r in close_ds)
                msg += f" Also close: {accent_value(peers)}."
            st.markdown(msg)
        for factor_col, factor_label in [("model", "model"), ("optimizer", "optimizer"), ("batch_size", "batch size"), ("cd_lr", "learning rate")]:
            line = _top_choice_line(grp, metric_key, factor_col, factor_label)
            if line:
                st.markdown(line)

        context_cols = [c for c in ["dataset", "model", "optimizer", "batch_size", "cd_lr", "epochs", "known_count"] if c in grp.columns]
        dom_line = _dominance_line(grp, "dataset", metric_key, context_cols=context_cols, factor_label="dataset")
        if dom_line:
            st.caption(dom_line)


def render_model_analysis(runs_df, df_metric, metric_key):
    """Model-centric statements with frequency+magnitude dominance."""
    _render_entity_perspective(df_metric, metric_key, "model", "model")


def render_method_analysis(runs_df, df_metric, metric_key):
    """Method-centric statements with frequency+magnitude dominance."""
    method_col = "method_display" if "method_display" in df_metric.columns else "method"
    _render_entity_perspective(df_metric, metric_key, method_col, "method")


def render_known_analysis(runs_df, df_metric, metric_key):
    """Known-count-centric statements with frequency+magnitude dominance."""
    _render_entity_perspective(df_metric, metric_key, "known_count", "known")


def render_hyperparameter_slice_analysis(
    df_metric,
    hp_rank_df,
    metric_key,
    factor_specs=None,
    *,
    dataset_heading_suffix: str | None = None,
    show_slice_best_config: bool = True,
):
    """Section 2 — Dataset-method-model slice analysis with interaction sentences.

    Keeps the per-slice best-config identification *and* adds win-count
    summaries with rule-based interaction sentences.

    *factor_specs* limits which HP dimensions get win counts / sentences (default: optimizer, LR, BS, WD).
    *show_slice_best_config* controls the full best-config lines (use False on secondary HP tabs to avoid repetition).
    """
    if df_metric.empty:
        st.caption("No rows available for the selected metric and filters.")
        return

    if factor_specs is None:
        factor_specs = [
            ("optimizer", "Optimizer"),
            ("cd_lr", "Learning rate"),
            ("batch_size", "Batch size"),
            ("weight_decay", "Weight decay"),
        ]

    ordered_datasets = [d for d in ALL_DATASETS_FIXED if d in set(df_metric["dataset"].unique())] + [
        d for d in sorted(df_metric["dataset"].unique()) if d not in ALL_DATASETS_FIXED
    ]

    slice_heading = dataset_heading_suffix or "Slice analysis"

    for dataset in ordered_datasets:
        ds_metric = df_metric[df_metric["dataset"] == dataset].copy()
        ds_rank = hp_rank_df[hp_rank_df["dataset"] == dataset].copy() if not hp_rank_df.empty else pd.DataFrame()
        if ds_metric.empty:
            continue
        ds_name = DATASET_DISPLAY_NAMES.get(dataset, dataset)
        st.markdown(f"#### {ds_name} — {slice_heading}")

        # -- A: Best config per slice (preserved) --
        if show_slice_best_config and not ds_rank.empty:
            combos = ds_rank[["method", "model"]].drop_duplicates().sort_values(
                by=["method", "model"], kind="mergesort"
            )
            for _, combo in combos.iterrows():
                meth, mdl = combo["method"], combo["model"]
                pair = ds_rank[(ds_rank["method"] == meth) & (ds_rank["model"] == mdl)]
                if pair.empty:
                    continue
                best_row = sort_metric_df(pair, metric_key, score_col="avg_score").iloc[0]
                bs_val = best_row.get("batch_size")
                bs_txt = str(int(bs_val)) if pd.notna(bs_val) else "—"
                known_val = best_row.get("known_count")
                known_txt = str(int(known_val)) if pd.notna(known_val) else "—"
                st.markdown(
                    f"For method {accent_value(meth)} and model {accent_value(mdl)}, the best config was "
                    f"optimizer {accent_value(best_row.get('optimizer', '—'))}, "
                    f"lr {accent_value(format_lr_value(best_row.get('cd_lr')))}, "
                    f"batch {accent_value(bs_txt)}, known {accent_value(known_txt)}, "
                    f"wd {accent_value(format_lr_value(best_row.get('weight_decay')))}, "
                    f"epochs {accent_value(best_row.get('epochs', '—'))} "
                    f"(mean {accent_value(format_metric_value(metric_key, best_row['avg_score']))})."
                )

        # -- B / C: Win counts and interaction sentences per factor --
        for factor_col, factor_label in factor_specs:
            if factor_col not in ds_metric.columns or ds_metric[factor_col].nunique(dropna=True) < 2:
                continue

            wins, by_meth, by_mdl, n_slices, top2 = _compute_slice_wins(
                ds_metric, factor_col, metric_key,
            )
            if n_slices == 0:
                continue

            win_lines = []
            for val in sorted(wins, key=wins.get, reverse=True):
                fv = _format_factor_value(factor_col, val)
                win_lines.append(f"{fv} wins {wins[val]}/{n_slices}")
            st.markdown(f"**{factor_label} wins:** " + " · ".join(win_lines))

            sents = _generate_slice_sentences(
                factor_col, factor_label, wins, by_meth, by_mdl, n_slices, top2,
            )
            for sent in sents:
                st.caption(sent)


def render_hyperparameter_factor_stats(
    runs_df,
    df_metric,
    metric_key,
    factor_specs=None,
    *,
    dataset_heading_suffix: str | None = None,
):
    """Section 1 — Aggregate summary by HP value with interpretation sentences.

    Uses run-level scores (*runs_df*) when available; otherwise falls back to
    config-level means from *df_metric*.

    *factor_specs* selects which HP columns to summarize (default: optimizer, LR, BS, WD).
    """
    use_runs = runs_df is not None and not runs_df.empty
    source = runs_df if use_runs else df_metric
    score_col = "score" if use_runs else "mean"

    if source.empty:
        st.caption("No rows available for hyperparameter statistics.")
        return

    if factor_specs is None:
        factor_specs = [
            ("optimizer", "Optimizer"),
            ("cd_lr", "Learning rate"),
            ("batch_size", "Batch size"),
            ("weight_decay", "Weight decay"),
        ]

    ordered_datasets = [d for d in ALL_DATASETS_FIXED if d in set(source["dataset"].unique())] + [
        d for d in sorted(source["dataset"].unique()) if d not in ALL_DATASETS_FIXED
    ]
    lower = metric_is_lower_better(metric_key)

    agg_heading = dataset_heading_suffix or "Hyperparameter aggregates"

    for dataset in ordered_datasets:
        ds_src = source[source["dataset"] == dataset]
        all_scores = ds_src[score_col].dropna().values
        if len(all_scores) == 0:
            continue
        sf = _hp_scale_factor(all_scores)
        best_dataset = float(np.nanmin(all_scores)) if lower else float(np.nanmax(all_scores))
        ds_name = DATASET_DISPLAY_NAMES.get(dataset, dataset)
        st.markdown(f"#### {ds_name} — {agg_heading}")

        for factor_col, factor_label in factor_specs:
            if factor_col not in ds_src.columns:
                continue
            unique_vals = ds_src[factor_col].dropna().unique()
            if len(unique_vals) == 0:
                continue

            group_stats: dict = {}
            for val in unique_vals:
                val_scores = ds_src[ds_src[factor_col] == val][score_col].dropna().values
                stats = _compute_extended_hp_stats(val_scores, metric_key, best_dataset, sf)
                if stats is not None:
                    group_stats[val] = stats
            if not group_stats:
                continue

            dom_df, dom_ctx = _compute_factor_dominance(
                ds_src.rename(columns={score_col: "mean"}) if score_col != "mean" else ds_src,
                factor_col=factor_col,
                metric_key=metric_key,
                context_cols=[c for c in ["method", "method_display", "model", "known_count", "epochs"] if c in ds_src.columns],
                score_col="mean",
            )
            if not dom_df.empty and dom_ctx > 0:
                top_dom = dom_df.iloc[0]
                st.caption(
                    f"{factor_label} dominance: {accent_value(_safe_value_label(factor_col, top_dom['value']))} "
                    f"wins {int(top_dom['wins'])}/{dom_ctx} contexts "
                    f"(avg margin {100.0 * float(top_dom['avg_margin']):.2f}%, "
                    f"peak margin {100.0 * float(top_dom['peak_margin']):.2f}%)."
                )

            sorted_vals = sorted(
                group_stats.keys(),
                key=lambda v: group_stats[v]["mean"],
                reverse=not lower,
            )

            st.markdown(f"**{factor_label}**")
            for val in sorted_vals:
                s = group_stats[val]
                dv = _format_factor_value(factor_col, val)
                tail = _hp_aggregate_qualitative_tail(s, group_stats, metric_key, sf)
                line = _format_hp_aggregate_sentence_option1(dv, s, metric_key, tail)
                st.markdown(line)


FACTOR_IMPORTANCE_ORDER = [
    ("method", "Method"),
    ("known_count", "Known classes"),
    ("known_variant", "Known variant"),
    ("model", "Model"),
    ("optimizer", "Optimizer"),
    ("epochs", "Epochs"),
    ("batch_size", "Batch size"),
    ("cd_lr", "Learning rate"),
    ("weight_decay", "Weight decay"),
]


def _insights_known_variant_from_path(known_folder) -> str:
    token = str(known_folder).replace("\\", "/")
    parts = token.split("/", 1)
    if len(parts) == 2 and str(parts[1]).startswith("variant"):
        return parts[1]
    return "default"


def _insights_method_column(df: pd.DataFrame) -> str:
    return "method_display" if "method_display" in df.columns else "method"


def _prepare_ds_for_factor_importance(ds_agg: pd.DataFrame) -> pd.DataFrame:
    w = ds_agg.copy()
    if w.empty:
        return w
    if "known_variant" not in w.columns and "known" in w.columns:
        w["known_variant"] = w["known"].map(_insights_known_variant_from_path)
    return w


def _spread_thresholds(metric_key: str) -> tuple[float, float]:
    """(large, moderate) on the same raw scale as the metric (Δ on mean score)."""
    if metric_is_lower_better(metric_key):
        return 0.05, 0.02
    if metric_key in {"auroc", "aupr", "aupr_in", "aupr_out", "oscr"}:
        return 0.05, 0.02
    return 3.0, 1.0


def _band_label(score: float, large_t: float, mod_t: float) -> str:
    if not np.isfinite(score):
        return "—"
    if score >= large_t:
        return "large"
    if score >= mod_t:
        return "moderate"
    return "small"


def _usable_factor_dims_for_importance(w: pd.DataFrame, method_col: str) -> tuple[list[str], dict[str, str]]:
    dim_labels = {dim: lbl for dim, lbl in FACTOR_IMPORTANCE_ORDER}
    col_for = {
        "method": method_col,
        "known_count": "known_count",
        "known_variant": "known_variant",
        "model": "model",
        "optimizer": "optimizer",
        "epochs": "epochs",
        "batch_size": "batch_size",
        "cd_lr": "cd_lr",
        "weight_decay": "weight_decay",
    }
    dims = []
    for dim, _lbl in FACTOR_IMPORTANCE_ORDER:
        c = col_for[dim]
        if c not in w.columns:
            continue
        col = w[c].dropna()
        if len(col) < 2 or col.nunique() < 2:
            continue
        dims.append(dim)
    return dims, dim_labels


def _row_factor_level(row: pd.Series, dim: str, method_col: str):
    if dim == "method":
        return row[method_col]
    if dim == "known_count":
        return int(round(float(row["known_count"])))
    if dim == "known_variant":
        return str(row.get("known_variant", "default"))
    if dim == "model":
        return str(row["model"])
    if dim == "optimizer":
        return str(row["optimizer"]).strip().lower()
    if dim == "epochs":
        return int(round(float(row["epochs"])))
    if dim == "batch_size":
        return int(round(float(row["batch_size"])))
    if dim == "cd_lr":
        return round(float(row["cd_lr"]), 12)
    if dim == "weight_decay":
        v = row.get("weight_decay")
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            return 0.0
        return round(float(v), 12)
    raise KeyError(dim)


def _signature_parts_excluding_factor(row: pd.Series, omit_dim: str, method_col: str, dims_in_use: list[str]):
    parts = {}
    for d in dims_in_use:
        if d == omit_dim:
            continue
        parts[d] = _row_factor_level(row, d, method_col)
    return tuple(sorted(parts.items()))


def _level_metric_map_matched_configs(
    w: pd.DataFrame,
    factor_dim: str,
    method_col: str,
    dims_in_use: list[str],
    score_col: str = "mean",
):
    """Same matching idea as Tables → Factor variation: group by all factors except ``factor_dim``."""
    level_metric: dict = defaultdict(lambda: defaultdict(list))
    for _, row in w.iterrows():
        try:
            fv = _row_factor_level(row, factor_dim, method_col)
            sig = _signature_parts_excluding_factor(row, factor_dim, method_col, dims_in_use)
        except Exception:
            continue
        v = row.get(score_col)
        if v is None:
            continue
        try:
            fv_f = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(fv_f):
            continue
        level_metric[sig][fv].append(fv_f)
    return {sig: {fv: float(np.mean(vals)) for fv, vals in fm.items()} for sig, fm in level_metric.items()}


def _per_sig_importance_contributions(level_map: dict, metric_key: str) -> list[float]:
    """Per matched context: max of (best−worst, 2nd−3rd gap, best−median-rank gap) on the metric scale."""
    lower = metric_is_lower_better(metric_key)
    out = []
    for _sig, fac_map in level_map.items():
        if len(fac_map) < 2:
            continue
        items = sorted(fac_map.items(), key=lambda kv: kv[1], reverse=not lower)
        s = [float(v) for _, v in items]
        if lower:
            d_bw = s[-1] - s[0]
            d_23 = (s[2] - s[1]) if len(s) >= 3 else 0.0
            m = len(s) // 2
            d_med = s[m] - s[0]
        else:
            d_bw = s[0] - s[-1]
            d_23 = (s[1] - s[2]) if len(s) >= 3 else 0.0
            m = len(s) // 2
            d_med = s[0] - s[m]
        out.append(float(max(d_bw, d_23, d_med)))
    return out


def _factor_importance_scores(w: pd.DataFrame, metric_key: str, method_col: str, dims_in_use: list[str]) -> dict[str, float]:
    scores = {}
    for dim in dims_in_use:
        lm = _level_metric_map_matched_configs(w, dim, method_col, dims_in_use)
        contribs = _per_sig_importance_contributions(lm, metric_key)
        scores[dim] = float(np.mean(contribs)) if contribs else float("nan")
    return scores


def _factor_importance_opening_markdown(
    w: pd.DataFrame,
    metric_key: str,
    dataset_display: str,
):
    """Opening narrative: rank factors by average matched-configuration spread scores for this dataset."""
    if w.shape[0] < 3:
        return None
    method_col = _insights_method_column(w)
    dims_in_use, dim_labels = _usable_factor_dims_for_importance(w, method_col)
    if len(dims_in_use) < 2:
        return None

    scores = _factor_importance_scores(w, metric_key, method_col, dims_in_use)
    ranked = sorted(((d, scores[d]) for d in dims_in_use if np.isfinite(scores[d])), key=lambda x: (-x[1], x[0]))
    if len(ranked) < 2:
        return None

    large_t, mod_t = _spread_thresholds(metric_key)
    mk = INSIGHTS_METRIC_LABELS.get(metric_key, metric_key)
    lead_bits = []
    for dim, sc in ranked[: min(5, len(ranked))]:
        b = _band_label(sc, large_t, mod_t)
        short = format_metric_value(metric_key, sc)
        lead_bits.append(f"**{dim_labels[dim]}** ({b}; avg spread {short})")

    rest = ", then ".join(lead_bits)
    tail = (
        "Each score is the mean, over all matched experimental contexts in the current filters, of the largest of: "
        "best vs worst factor level, gap between 2nd- and 3rd-best levels, and best vs median-ranked level — "
        "mirroring the Factor variation tables’ paired-configuration logic."
    )
    return (
        f"**Factor importance ({mk}) for {dataset_display}:** {rest}. "
        f"Thresholds: “large” ≥ {format_metric_value(metric_key, large_t)}, “moderate” ≥ {format_metric_value(metric_key, mod_t)}. "
        f"{tail}"
    )


def render_dataset_insight_tab(runs_df_metric, df_metric, metric_key):
    """Per-dataset dominance summary using win frequency and margin magnitude."""
    if df_metric.empty:
        st.caption("No aggregated rows for dataset summaries.")
        return
    ordered_datasets = [d for d in ALL_DATASETS_FIXED if d in set(df_metric["dataset"].unique())] + [
        d for d in sorted(df_metric["dataset"].unique()) if d not in ALL_DATASETS_FIXED
    ]
    for dataset in ordered_datasets:
        ds_name = DATASET_DISPLAY_NAMES.get(dataset, dataset)
        st.markdown(f"#### {ds_name}")
        ds_agg = df_metric[df_metric["dataset"] == dataset].copy()
        if ds_agg.empty:
            st.caption("No configuration rows for dominance summary.")
            continue

        w_imp = _prepare_ds_for_factor_importance(ds_agg)
        opening = _factor_importance_opening_markdown(w_imp, metric_key, ds_name)
        if opening:
            st.markdown(opening)

        method_col = "method_display" if "method_display" in ds_agg.columns else "method"
        dom_specs = [
            (method_col, "method", ["model", "optimizer", "batch_size", "cd_lr", "epochs", "known_count"]),
            ("model", "model", [method_col, "optimizer", "batch_size", "cd_lr", "epochs", "known_count"]),
            ("optimizer", "optimizer", [method_col, "model", "batch_size", "cd_lr", "epochs", "known_count"]),
            ("batch_size", "batch size", [method_col, "model", "optimizer", "cd_lr", "epochs", "known_count"]),
            ("cd_lr", "learning rate", [method_col, "model", "optimizer", "batch_size", "epochs", "known_count"]),
        ]
        for factor_col, label, context_cols in dom_specs:
            line = _dominance_line(
                ds_agg,
                factor_col=factor_col,
                metric_key=metric_key,
                context_cols=[c for c in context_cols if c in ds_agg.columns],
                factor_label=label,
            )
            if line:
                st.markdown(line)
            top_line = _top_choice_line(ds_agg, metric_key, factor_col, label)
            if top_line:
                st.caption(top_line)


def _build_hp_insights(dfm, metric_key):
    insight_lines = []
    if dfm.empty:
        return [], pd.DataFrame(), pd.DataFrame()

    if "cd_lr" in dfm.columns and dfm["cd_lr"].notna().any():
        lr_group = (
            dfm.dropna(subset=["cd_lr"])
            .groupby(["method_display", "dataset", "cd_lr"], dropna=False)["score"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "mean_score", "count": "runs"})
        )
        best_lr_rows = []
        if not lr_group.empty:
            for (_, _), g in lr_group.groupby(["method_display", "dataset"], sort=True):
                ordered = sort_metric_df(g, metric_key, score_col="mean_score")
                best_lr_rows.append(ordered.iloc[0])
        best_lr_df = pd.DataFrame(best_lr_rows)
        if not best_lr_df.empty:
            best_lr_df = best_lr_df.sort_values(by=["method_display", "dataset"], kind="mergesort").reset_index(drop=True)
            for _, row in best_lr_df.head(6).iterrows():
                insight_lines.append(
                    f"{row['method_display']} on {row['dataset']}: {metric_direction_word(metric_key)} mean {metric_key} occurs at lr {format_lr_value(row['cd_lr'])} "
                    f"({format_metric_value(metric_key, row['mean_score'])}, n={int(row['runs'])} runs)."
                )
        else:
            best_lr_df = pd.DataFrame()
    else:
        best_lr_df = pd.DataFrame()

    top_cfg = (
        dfm.groupby(
            ["method_display", "dataset", "model", "optimizer", "batch_size", "cd_lr", "known_preset", "epochs"],
            dropna=False,
        )["score"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_score", "count": "runs"})
    )
    if not top_cfg.empty:
        top_cfg = sort_metric_df(top_cfg, metric_key, score_col="mean_score").reset_index(drop=True)
        top_row = top_cfg.iloc[0]
        insight_lines.append(
            f"Best observed configuration for {metric_key}: method={top_row['method_display']}, dataset={top_row['dataset']}, "
            f"model={top_row['model']}, optimizer={top_row['optimizer']}, batch_size={top_row['batch_size']}, "
            f"lr={format_lr_value(top_row['cd_lr'])}, known={top_row['known_preset']}, epochs={int(top_row['epochs'])} "
            f"with mean score {format_metric_value(metric_key, top_row['mean_score'])} across {int(top_row['runs'])} run(s)."
        )

    return insight_lines, best_lr_df, pd.DataFrame()


# Order matches Results & Analytics → Result metrics subtabs (AUROC … UK accuracy).
INSIGHTS_METRIC_LABELS = {
    "auroc": "AUROC (%)",
    "aupr": "AUPR",
    "fpr95": "FPR95",
    "oscr": "OSCR",
    "cs_accuracy": "CS accuracy",
    "os_accuracy": "OS accuracy",
    "unknown_accuracy": "UK accuracy",
}

# Insights UI and narratives only use these targets; other metrics stay in Tables.
INSIGHTS_CORE_METRIC_KEYS = ("auroc", "cs_accuracy", "os_accuracy")


def _available_metric_selection_keys(df_metric: pd.DataFrame, metric_col: str = "metric") -> list[str]:
    if df_metric is None or df_metric.empty or metric_col not in df_metric.columns:
        return []
    present = set(df_metric[metric_col].dropna().astype(str).tolist())
    out = []
    for k in INSIGHTS_CORE_METRIC_KEYS:
        if k in present:
            out.append(k)
    return out


def _subset_for_metric_selection(df_metric: pd.DataFrame, metric_key: str, metric_col: str = "metric") -> pd.DataFrame:
    if df_metric is None or df_metric.empty or metric_col not in df_metric.columns:
        return pd.DataFrame()
    if metric_key != "aupr":
        return df_metric[df_metric[metric_col] == metric_key].copy()

    work = df_metric[df_metric[metric_col].isin(["aupr_in", "aupr_out"])].copy()
    if work.empty:
        return pd.DataFrame()
    value_cols = [c for c in ["mean", "std", "score", "n_seeds"] if c in work.columns]
    id_cols = [c for c in work.columns if c not in set([metric_col] + value_cols)]
    if not id_cols:
        return pd.DataFrame()
    agg_map = {}
    for c in value_cols:
        if c in {"mean", "std", "score"}:
            agg_map[c] = "mean"
        elif c == "n_seeds":
            agg_map[c] = "max"
    merged = (
        work.groupby(id_cols, dropna=False)
        .agg(agg_map)
        .reset_index()
    )
    merged[metric_col] = "aupr"
    return merged


def _prepare_target_metric_frame(df_in: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if df_in is None or df_in.empty:
        return pd.DataFrame(), []
    df = df_in.copy()
    target_keys: list[str] = []
    for k in INSIGHTS_CORE_METRIC_KEYS:
        if k in df.columns:
            target_keys.append(k)
    return df, target_keys

GEOMETRY_METRIC_LABELS = {
    "global_participation_ratio": "Global participation ratio",
    "global_isotropy": "Global isotropy",
    "local_participation_ratio": "Local participation ratio",
    "inter_centroid_distance": "Inter-centroid distance",
    "min_centroid_distance": "Min centroid distance",
    "within_class_spread": "Global intra-class spread",
    "separation_ratio": "Separation ratio",
    "local_isotropy": "Local isotropy",
    "coverage": "Coverage",
    "coverage_macro": "Coverage macro",
    "intrinsic_dimension": "Intrinsic dimension",
    "local_intrinsic_dimension": "Local intrinsic dimension",
    "coverage_over_penultimate_spread": "Coverage / penultimate spread",
    "global_isotropy_ratio": "Global isotropy ratio",
    "local_isotropy_ratio": "Local isotropy ratio",
    "intrinsic_dimension_ratio": "Intrinsic dimension ratio",
    "local_intrinsic_dimension_ratio": "Local intrinsic dimension ratio",
}


def _build_target_relationship_wide_df(df_s: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        "dataset",
        "method",
        "known",
        "known_count",
        "model",
        "optimizer",
        "epochs",
        "batch_size",
        "cd_lr",
        "weight_decay",
        "momentum",
    ]
    present_id_cols = [c for c in id_cols if c in df_s.columns]
    if not present_id_cols:
        return pd.DataFrame()
    wide = (
        df_s.pivot_table(
            index=present_id_cols,
            columns="metric",
            values="mean",
            aggfunc="mean",
        )
        .reset_index()
    )
    wide.columns.name = None
    return wide


def _safe_pair_corr(x: pd.Series, y: pd.Series, method_name: str):
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return np.nan, np.nan
    try:
        if method_name == "pearson":
            if pearsonr is not None:
                r_val, p_val = pearsonr(x, y)
                return float(r_val), float(p_val)
            return float(pd.Series(x).corr(pd.Series(y), method="pearson")), np.nan
        if spearmanr is not None:
            r_val, p_val = spearmanr(x, y)
            return float(r_val), float(p_val)
        return float(pd.Series(x).corr(pd.Series(y), method="spearman")), np.nan
    except Exception:
        return np.nan, np.nan


def _top_k_metric_indices(df_pair: pd.DataFrame, metric_key: str, frac: float = 0.20, min_k: int = 3):
    if df_pair.empty:
        return set(), 0
    ascending = metric_is_lower_better(metric_key)
    ranked = df_pair.sort_values(metric_key, ascending=ascending, kind="mergesort")
    k = min(max(min_k, math.ceil(frac * len(ranked))), len(ranked))
    return set(ranked.head(k).index.tolist()), k


def _pair_top_overlap(df_pair: pd.DataFrame, left_metric: str, right_metric: str):
    left_top, left_k = _top_k_metric_indices(df_pair, left_metric)
    right_top, right_k = _top_k_metric_indices(df_pair, right_metric)
    if left_k == 0 or right_k == 0:
        return np.nan, 0, np.nan
    inter = len(left_top & right_top)
    union = len(left_top | right_top)
    overlap_rate = inter / min(left_k, right_k) if min(left_k, right_k) else np.nan
    jaccard = inter / union if union else np.nan
    return overlap_rate, inter, jaccard


def _relationship_strength_label(value: float) -> str:
    if not np.isfinite(value):
        return "insufficient data"
    av = abs(value)
    if av >= 0.80:
        return "very strong"
    if av >= 0.60:
        return "strong"
    if av >= 0.35:
        return "moderate"
    if av >= 0.15:
        return "weak"
    return "little"


def _relationship_direction_label(value: float) -> str:
    if not np.isfinite(value):
        return "unclear"
    if value >= 0.15:
        return "positive"
    if value <= -0.15:
        return "negative"
    return "flat"


def _summarize_group_alignment(group_rhos):
    finite = [float(v) for v in group_rhos if np.isfinite(v)]
    if not finite:
        return "insufficient grouped slices"
    pos = sum(v >= 0.15 for v in finite)
    neg = sum(v <= -0.15 for v in finite)
    flat = len(finite) - pos - neg
    if pos == len(finite):
        return f"positive in all {len(finite)} slices"
    if neg == len(finite):
        return f"negative in all {len(finite)} slices"
    if pos > neg and pos > flat:
        return f"mostly positive ({pos}/{len(finite)})"
    if neg > pos and neg > flat:
        return f"mostly negative ({neg}/{len(finite)})"
    return f"mixed across {len(finite)} slices"


def _target_effect_band(abs_rho: float) -> str:
    if not np.isfinite(abs_rho):
        return "insufficient"
    if abs_rho >= 0.60:
        return "strong"
    if abs_rho >= 0.35:
        return "moderate"
    if abs_rho >= 0.15:
        return "weak"
    return "little"


def _target_direction_from_group_values(values: list[float]) -> str:
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return "unclear"
    pos = sum(v >= 0.15 for v in finite)
    neg = sum(v <= -0.15 for v in finite)
    if pos == 0 and neg == 0:
        return "flat"
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "mixed"


def _target_pair_statement_from_tables(
    pair_label: str,
    global_rho: float,
    global_p: float,
    method_breakdown: pd.DataFrame,
    dataset_breakdown: pd.DataFrame,
) -> str:
    rho_vals = []
    p_vals = []
    for df in (method_breakdown, dataset_breakdown):
        if not df.empty and "Spearman rho" in df.columns:
            rho_vals.extend(pd.to_numeric(df["Spearman rho"], errors="coerce").dropna().tolist())
        if not df.empty and "p-value" in df.columns:
            p_vals.extend(pd.to_numeric(df["p-value"], errors="coerce").dropna().tolist())
    if np.isfinite(global_rho):
        rho_vals.append(float(global_rho))
    if np.isfinite(global_p):
        p_vals.append(float(global_p))

    if not rho_vals:
        return f"{pair_label}: not enough paired variation to estimate alignment."

    avg_signed = float(np.mean(rho_vals))
    avg_abs = float(np.mean(np.abs(rho_vals)))
    direction = _target_direction_from_group_values(rho_vals)
    effect_band = _target_effect_band(avg_abs)

    sig_rate = float(np.mean([1.0 if p < 0.05 else 0.0 for p in p_vals])) if p_vals else np.nan
    if not np.isfinite(sig_rate):
        sig_text = "significance is unavailable for many slices"
    elif sig_rate >= 0.70:
        sig_text = "the relationship is statistically consistent across most slices"
    elif sig_rate >= 0.40:
        sig_text = "the relationship is statistically present in many slices"
    else:
        sig_text = "the relationship is weak/inconsistent and often looks random"

    if direction == "positive":
        dir_text = "AUROC tends to rise together with the paired target"
    elif direction == "negative":
        dir_text = "AUROC tends to move opposite to the paired target"
    elif direction == "flat":
        dir_text = "AUROC and the paired target are mostly flat relative to each other"
    else:
        dir_text = "direction is mixed across methods/datasets"

    return (
        f"{pair_label}: average Spearman ≈ {avg_signed:.2f} "
        f"(average |rho| ≈ {avg_abs:.2f}, {effect_band} effect). "
        f"{dir_text}; {sig_text}."
    )


def _target_group_breakdown(df_wide: pd.DataFrame, group_col: str, left_metric: str, right_metric: str) -> pd.DataFrame:
    if group_col not in df_wide.columns:
        return pd.DataFrame()
    rows = []
    for group_name, grp in df_wide.groupby(group_col, dropna=False):
        sub = grp[[left_metric, right_metric]].dropna()
        if len(sub) < 4:
            continue
        rho, p_val = _safe_pair_corr(sub[left_metric], sub[right_metric], "spearman")
        if not np.isfinite(rho):
            continue
        rows.append(
            {
                group_col.title(): group_name,
                "Paired configs": int(len(sub)),
                "Spearman rho": float(rho),
                "p-value": float(p_val) if np.isfinite(p_val) else np.nan,
                "Relationship": f"{_relationship_strength_label(rho)} {_relationship_direction_label(rho)}",
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        by=["Spearman rho", "Paired configs"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)


def render_experimental_target_relationships(df_s: pd.DataFrame):
    """Experimental-relationships sub-tab target alignment (prose only)."""
    st.caption(
        "Human-readable target-relationship findings under the current sidebar filters. "
        "Detailed coefficient tables belong in the Tables view."
    )
    if df_s.empty:
        st.caption("No aggregated rows available under current filters.")
        return

    pair_df, df_wide = _compute_target_relationships(df_s)
    if df_wide.empty or pair_df.empty:
        st.caption("No matched configuration rows available.")
        return

    findings = _generate_target_relationship_findings(pair_df)
    if findings:
        st.markdown("#### Key findings")
        for line in findings:
            st.write(f"- {line}")

    pair_specs = [
        ("AUROC x CS accuracy", "auroc", "cs_accuracy"),
        ("AUROC x OS accuracy", "auroc", "os_accuracy"),
    ]
    st.markdown("#### Pair summaries")
    for pair_label, left_metric, right_metric in pair_specs:
        if left_metric not in df_wide.columns or right_metric not in df_wide.columns:
            continue

        sub = df_wide[[left_metric, right_metric]].dropna()
        if len(sub) < 4:
            continue

        global_rho, global_p = _safe_pair_corr(sub[left_metric], sub[right_metric], "spearman")
        by_method = _target_group_breakdown(df_wide, "method", left_metric, right_metric)
        by_dataset = _target_group_breakdown(df_wide, "dataset", left_metric, right_metric)

        st.write(
            "- "
            + _target_pair_statement_from_tables(
                pair_label=pair_label,
                global_rho=global_rho,
                global_p=global_p,
                method_breakdown=by_method,
                dataset_breakdown=by_dataset,
            )
        )


def _compute_target_relationships(df_s: pd.DataFrame):
    df_wide = _build_target_relationship_wide_df(df_s)
    metric_keys = [m for m in INSIGHTS_METRIC_LABELS if m in df_wide.columns]
    if len(metric_keys) < 2:
        return pd.DataFrame(), df_wide

    rows = []
    for i, left_metric in enumerate(metric_keys):
        for right_metric in metric_keys[i + 1:]:
            sub = df_wide[[c for c in [left_metric, right_metric, "method", "dataset"] if c in df_wide.columns]].dropna()
            if len(sub) < 4:
                continue
            pearson_r, pearson_p = _safe_pair_corr(sub[left_metric], sub[right_metric], "pearson")
            spearman_rho, spearman_p = _safe_pair_corr(sub[left_metric], sub[right_metric], "spearman")
            if not np.isfinite(pearson_r) and not np.isfinite(spearman_rho):
                continue

            overlap_rate, overlap_count, jaccard = _pair_top_overlap(sub, left_metric, right_metric)

            method_rhos = []
            for _, grp in sub.groupby("method", dropna=False):
                rho, _ = _safe_pair_corr(grp[left_metric], grp[right_metric], "spearman")
                if np.isfinite(rho):
                    method_rhos.append(float(rho))
            dataset_rhos = []
            for _, grp in sub.groupby("dataset", dropna=False):
                rho, _ = _safe_pair_corr(grp[left_metric], grp[right_metric], "spearman")
                if np.isfinite(rho):
                    dataset_rhos.append(float(rho))

            rows.append(
                {
                    "left_metric": left_metric,
                    "right_metric": right_metric,
                    "Target A": INSIGHTS_METRIC_LABELS[left_metric],
                    "Target B": INSIGHTS_METRIC_LABELS[right_metric],
                    "Paired configs": int(len(sub)),
                    "Pearson r": float(pearson_r) if np.isfinite(pearson_r) else np.nan,
                    "Pearson p": float(pearson_p) if np.isfinite(pearson_p) else np.nan,
                    "Spearman rho": float(spearman_rho) if np.isfinite(spearman_rho) else np.nan,
                    "Spearman p": float(spearman_p) if np.isfinite(spearman_p) else np.nan,
                    "Relationship": f"{_relationship_strength_label(spearman_rho)} {_relationship_direction_label(spearman_rho)}",
                    "Top overlap": float(overlap_rate) if np.isfinite(overlap_rate) else np.nan,
                    "Top overlap count": int(overlap_count),
                    "Top-set Jaccard": float(jaccard) if np.isfinite(jaccard) else np.nan,
                    "Method alignment": _summarize_group_alignment(method_rhos),
                    "Dataset alignment": _summarize_group_alignment(dataset_rhos),
                }
            )

    if not rows:
        return pd.DataFrame(), df_wide

    pair_df = pd.DataFrame(rows).sort_values(
        by=["Spearman rho", "Top overlap", "Paired configs"],
        ascending=[False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    return pair_df, df_wide


def _generate_target_relationship_findings(pair_df: pd.DataFrame) -> list[str]:
    if pair_df.empty:
        return []

    ranked = pair_df.dropna(subset=["Spearman rho"]).copy()
    if ranked.empty:
        return []

    findings = []
    strongest_pos = ranked.sort_values(
        by=["Spearman rho", "Top overlap", "Paired configs"],
        ascending=[False, False, False],
        kind="mergesort",
    )
    strongest_neg = ranked.sort_values(
        by=["Spearman rho", "Top overlap", "Paired configs"],
        ascending=[True, False, False],
        kind="mergesort",
    )
    best_overlap = ranked.sort_values(
        by=["Top overlap", "Spearman rho", "Paired configs"],
        ascending=[False, False, False],
        kind="mergesort",
    )

    pos_row = strongest_pos.iloc[0]
    if np.isfinite(pos_row["Spearman rho"]) and pos_row["Spearman rho"] >= 0.20:
        findings.append(
            f"{pos_row['Target A']} and {pos_row['Target B']} show the strongest positive association overall "
            f"(Spearman {pos_row['Spearman rho']:.2f}; {pos_row['Method alignment']}; {pos_row['Dataset alignment']})."
        )

    neg_row = strongest_neg.iloc[0]
    if np.isfinite(neg_row["Spearman rho"]) and neg_row["Spearman rho"] <= -0.20:
        expectation = ""
        if neg_row["left_metric"] == "fpr95" or neg_row["right_metric"] == "fpr95":
            expectation = " This inverse pattern is expected because lower FPR95 is better."
        findings.append(
            f"{neg_row['Target A']} and {neg_row['Target B']} move most strongly in opposite directions "
            f"(Spearman {neg_row['Spearman rho']:.2f}; {neg_row['Method alignment']}; {neg_row['Dataset alignment']})."
            f"{expectation}"
        )

    overlap_row = best_overlap.iloc[0]
    if np.isfinite(overlap_row["Top overlap"]) and overlap_row["Top overlap"] >= 0.40:
        findings.append(
            f"Top configurations overlap most between {overlap_row['Target A']} and {overlap_row['Target B']} "
            f"(top-set overlap {overlap_row['Top overlap']:.0%}, Jaccard {overlap_row['Top-set Jaccard']:.2f}), "
            "so these targets often reward similar settings."
        )

    disagreement_rows = ranked[
        ranked["Method alignment"].str.contains("mixed", na=False)
        | ranked["Dataset alignment"].str.contains("mixed", na=False)
    ]
    if not disagreement_rows.empty:
        mixed_row = disagreement_rows.sort_values(
            by=["Paired configs", "Top overlap"],
            ascending=[False, False],
            kind="mergesort",
        ).iloc[0]
        findings.append(
            f"{mixed_row['Target A']} versus {mixed_row['Target B']} is not stable across the full experimental space "
            f"({mixed_row['Method alignment']}; {mixed_row['Dataset alignment']}), so the relationship depends on context."
        )

    return findings[:4]


def render_target_relationships(df_s: pd.DataFrame):
    """Target-relationship statements for fixed AUROC pairs."""
    st.caption("Statement-style target relationships under current filters.")
    if df_s.empty:
        st.caption("No aggregated rows available under current filters.")
        return

    df_wide = _build_target_relationship_wide_df(df_s)
    if df_wide.empty:
        st.caption("No matched configuration rows available.")
        return

    pair_options = {
        "AUROC x CS acc": ("auroc", "cs_accuracy"),
        "AUROC x OSCR": ("auroc", "oscr"),
        "AUROC x OS acc": ("auroc", "os_accuracy"),
    }
    pair_label = st.radio(
        "Target pair",
        options=list(pair_options.keys()),
        horizontal=True,
        key="insights_target_pair_selector",
    )
    left_metric, right_metric = pair_options[pair_label]
    if left_metric not in df_wide.columns or right_metric not in df_wide.columns:
        st.caption("Selected target pair is unavailable under current filters.")
        return

    work = df_wide.copy()
    if "known_variant" not in work.columns and "known" in work.columns:
        work["known_variant"] = (
            work["known"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[1].fillna("default")
        )

    dims = [
        ("method", "Method"),
        ("dataset", "Dataset"),
        ("known_count", "Known classes"),
        ("known_variant", "Known variant"),
        ("model", "Model"),
        ("optimizer", "Optimizer"),
        ("epochs", "Epochs"),
        ("batch_size", "BS"),
        ("cd_lr", "LR"),
        ("weight_decay", "WD"),
    ]
    dims = [(d, l) for d, l in dims if d in work.columns]
    if len(dims) < 2:
        st.caption("Not enough factors available for layout.")
        return

    paired = work[[left_metric, right_metric, "method", "dataset"]].dropna()
    if len(paired) < 2:
        st.caption("Not enough paired points to estimate relationship.")
        return

    rho, p = _safe_pair_corr(paired[left_metric], paired[right_metric], "spearman")
    method_rhos = []
    for _, grp in paired.groupby("method", dropna=False):
        r, _ = _safe_pair_corr(grp[left_metric], grp[right_metric], "spearman")
        if np.isfinite(r):
            method_rhos.append(float(r))
    dataset_rhos = []
    for _, grp in paired.groupby("dataset", dropna=False):
        r, _ = _safe_pair_corr(grp[left_metric], grp[right_metric], "spearman")
        if np.isfinite(r):
            dataset_rhos.append(float(r))

    lines = [
        f"{pair_label}: paired configurations = {int(len(paired))}.",
        (
            f"Global Spearman rho = {rho:.3f}"
            + (f" (p={p:.3g})." if np.isfinite(p) else ".")
            if np.isfinite(rho)
            else "Global Spearman rho is unavailable (insufficient variation)."
        ),
        f"Method-wise alignment: {_summarize_group_alignment(method_rhos)}.",
        f"Dataset-wise alignment: {_summarize_group_alignment(dataset_rhos)}.",
    ]
    st.markdown("#### Generated findings")
    for ln in lines:
        st.write(f"- {ln}")


def _geometry_metric_display_name(metric_name: str) -> str:
    space_name, raw_name = metric_name.split("__", 1)
    label = GEOMETRY_METRIC_LABELS.get(raw_name, raw_name.replace("_", " "))
    return f"{space_name.capitalize()} {label}"


def _geometry_safe_corr(series_x: pd.Series, series_y: pd.Series, method: str):
    if len(series_x) < 3 or series_x.nunique() < 2 or series_y.nunique() < 2:
        return np.nan
    try:
        return float(series_x.corr(series_y, method=method))
    except Exception:
        return np.nan


def _geometry_relationship_band(value: float) -> str:
    if not np.isfinite(value):
        return "insufficient"
    av = abs(value)
    if av >= 0.60:
        return "strong"
    if av >= 0.35:
        return "moderate"
    if av >= 0.15:
        return "weak"
    return "little"


def _geometry_quality_effect_label(effect_score: float) -> str:
    if not np.isfinite(effect_score):
        return "insufficient"
    if effect_score >= 0.15:
        return "supports better target values"
    if effect_score <= -0.15:
        return "tracks worse target values"
    return "little directional effect"


def _geometry_target_relationship_table(
    df_geo: pd.DataFrame,
    target_key: str,
    metric_prefixes: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    rows = []
    lower_better = metric_is_lower_better(target_key)
    geometry_cols = [c for c in df_geo.columns if "__" in c]
    if metric_prefixes:
        geometry_cols = [c for c in geometry_cols if any(c.startswith(prefix) for prefix in metric_prefixes)]
    for metric_name in geometry_cols:
        sub = df_geo[[metric_name, target_key]].dropna()
        if len(sub) < 4:
            continue
        pearson_r = _geometry_safe_corr(sub[metric_name], sub[target_key], "pearson")
        spearman_rho = _geometry_safe_corr(sub[metric_name], sub[target_key], "spearman")
        if not np.isfinite(pearson_r) and not np.isfinite(spearman_rho):
            continue
        effect_score = -spearman_rho if lower_better else spearman_rho
        rows.append(
            {
                "metric_name": metric_name,
                "Geometry metric": _geometry_metric_display_name(metric_name),
                "Runs": int(len(sub)),
                "Pearson r": pearson_r,
                "Spearman rho": spearman_rho,
                "Effect on target quality": effect_score,
                "Interpretation": (
                    f"{_geometry_relationship_band(spearman_rho)} relationship; "
                    f"{_geometry_quality_effect_label(effect_score)}"
                ),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        by=["Effect on target quality", "Spearman rho", "Runs"],
        ascending=[False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)


def _generate_geometric_target_findings(target_label: str, rel_df: pd.DataFrame) -> list[str]:
    if rel_df.empty:
        return []
    findings = []
    best_row = rel_df.iloc[0]
    if np.isfinite(best_row["Effect on target quality"]) and best_row["Effect on target quality"] >= 0.15:
        findings.append(
            f"Higher {_geometry_metric_display_name(best_row['metric_name'])} is most associated with better {target_label} "
            f"(Spearman {best_row['Spearman rho']:.2f}, n={int(best_row['Runs'])})."
        )
    worst_row = rel_df.sort_values(
        by=["Effect on target quality", "Spearman rho", "Runs"],
        ascending=[True, True, False],
        kind="mergesort",
    ).iloc[0]
    if np.isfinite(worst_row["Effect on target quality"]) and worst_row["Effect on target quality"] <= -0.15:
        findings.append(
            f"Higher {_geometry_metric_display_name(worst_row['metric_name'])} tends to coincide with worse {target_label} "
            f"(Spearman {worst_row['Spearman rho']:.2f}, n={int(worst_row['Runs'])})."
        )
    spread_rows = rel_df[rel_df["metric_name"].str.contains("within_class_spread", na=False)]
    if not spread_rows.empty:
        spread_row = spread_rows.sort_values(
            by=["Effect on target quality", "Runs"],
            ascending=[False, False],
            kind="mergesort",
        ).iloc[0]
        findings.append(
            f"{_geometry_metric_display_name(spread_row['metric_name'])} shows a "
            f"{_geometry_relationship_band(spread_row['Spearman rho'])} relationship with {target_label} "
            f"(Spearman {spread_row['Spearman rho']:.2f})."
        )
    sep_rows = rel_df[rel_df["metric_name"].str.contains("separation_ratio", na=False)]
    if not sep_rows.empty:
        sep_row = sep_rows.sort_values(
            by=["Effect on target quality", "Runs"],
            ascending=[False, False],
            kind="mergesort",
        ).iloc[0]
        findings.append(
            f"{_geometry_metric_display_name(sep_row['metric_name'])} is a useful compact summary here "
            f"(effect score {sep_row['Effect on target quality']:.2f}, Spearman {sep_row['Spearman rho']:.2f})."
        )
    return findings[:4]


def render_geometric_relationships(df_geo: pd.DataFrame):
    """Geometry-to-target relationship analysis for latent metrics paired with saved result targets."""
    st.caption(
        "Geometric relationships link saved latent-space metrics to saved result targets under the current sidebar filters. "
        "Recompute geometric runs if saved geometric JSON files are missing the newer centroid metrics."
    )
    if df_geo.empty:
        st.caption("No latent runs with paired geometry metrics and result targets were found under current filters.")
        return

    st.caption(
        f"Found {len(df_geo)} latent runs with paired geometry and target values. "
        "Select one target metric to compute only that relationship table."
    )
    df_geo_work, target_keys = _prepare_target_metric_frame(df_geo)
    if not target_keys:
        st.caption("No target metrics are available in the current geometric table.")
        return
    target_key = st.radio(
        "Target metric",
        options=target_keys,
        format_func=lambda k: INSIGHTS_METRIC_LABELS[k],
        horizontal=True,
        key="insights_geo_target_metric",
    )
    rel_df = _geometry_target_relationship_table(
        df_geo_work,
        target_key,
        metric_prefixes=("penultimate__", "logits__", "classifier__"),
    )
    if rel_df.empty:
        st.caption("Not enough shared runs to estimate geometry-target relationships for this target.")
        return
    findings = _generate_geometric_target_findings(INSIGHTS_METRIC_LABELS[target_key], rel_df)
    if findings:
        st.markdown("#### Generated findings")
        for line in findings:
            st.write(f"- {line}")
    st.markdown("#### Geometry vs target")
    st.dataframe(
        rel_df[
            [
                "Geometry metric",
                "Runs",
                "Pearson r",
                "Spearman rho",
                "Effect on target quality",
                "Interpretation",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def render_circuit_relationships(df_geo: pd.DataFrame):
    """Circuit-to-target relationship analysis separated from geometric metrics."""
    st.caption(
        "Circuit relationships link saved circuit metrics to saved result targets under the current sidebar filters."
    )
    if df_geo.empty:
        st.caption("No rows were found under current filters.")
        return
    df_geo_work, target_keys = _prepare_target_metric_frame(df_geo)
    if not target_keys:
        st.caption("No target metrics are available in the current table.")
        return
    target_key = st.radio(
        "Target metric",
        options=target_keys,
        format_func=lambda k: INSIGHTS_METRIC_LABELS[k],
        horizontal=True,
        key="insights_circuit_target_metric",
    )
    rel_df = _geometry_target_relationship_table(
        df_geo_work,
        target_key,
        metric_prefixes=("circuit__",),
    )
    if rel_df.empty:
        st.caption(
            "No circuit metric relationships are available for this target under current filters. "
            "This is expected when circuit fields are missing or still stubbed."
        )
        return
    findings = _generate_geometric_target_findings(INSIGHTS_METRIC_LABELS[target_key], rel_df)
    if findings:
        st.markdown("#### Generated findings")
        for line in findings:
            st.write(f"- {line}")
    st.markdown("#### Circuit vs target")
    st.dataframe(
        rel_df[
            [
                "Geometry metric",
                "Runs",
                "Pearson r",
                "Spearman rho",
                "Effect on target quality",
                "Interpretation",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def render_hp_ablation_workspace(runs_df: pd.DataFrame):
    """HP ablation workspace: rankings + dominance tables under Insight."""
    metric_labels = INSIGHTS_METRIC_LABELS
    sub_insights, sub_sig = st.tabs(["Rankings", "Dominance"])
    with sub_insights:
        st.caption("Rankings are generated deterministically from the currently loaded run-level results and sidebar filters.")
        metric_options = _available_metric_selection_keys(runs_df, metric_col="metric")
        metric_key_insights = st.selectbox(
            "Metric for insights",
            options=metric_options,
            format_func=lambda m: metric_labels[m],
            key="stats_hp_insights_metric",
        )
        if runs_df.empty:
            st.caption("No run-level rows available under current filters.")
        else:
            dfm = _subset_for_metric_selection(runs_df, metric_key_insights, metric_col="metric")
            if dfm.empty:
                st.caption("No rows for the selected metric.")
            else:
                insight_lines, best_lr_df, _ = _build_hp_insights(dfm, metric_key_insights)
                if insight_lines:
                    st.markdown("#### Generated findings")
                    for line in insight_lines:
                        st.write(f"- {line}")
                else:
                    st.caption("No stable findings could be generated from the current filtered rows.")

                if not best_lr_df.empty:
                    st.markdown("#### Best learning rate by method and dataset")
                    best_lr_view = best_lr_df.rename(
                        columns={
                            "method_display": "Method",
                            "dataset": "Dataset",
                            "cd_lr": "Best LR",
                            "mean_score": metric_labels[metric_key_insights],
                            "runs": "Runs",
                        }
                    )[["Method", "Dataset", "Best LR", metric_labels[metric_key_insights], "Runs"]].copy()
                    best_lr_view["Best LR"] = best_lr_view["Best LR"].map(format_lr_value)
                    if metric_key_insights == "auroc":
                        col_score = metric_labels[metric_key_insights]
                        best_lr_view[col_score] = pd.to_numeric(best_lr_view[col_score], errors="coerce") * 100.0
                    st.dataframe(best_lr_view, width="stretch", hide_index=True)

    with sub_sig:
        st.caption("Dominance tables for HP factors under current filters.")
        if runs_df.empty:
            st.caption("No run-level rows available under current filters.")
        else:
            rows = []
            for metric_key_loop, metric_label_loop in metric_labels.items():
                dfm = runs_df[runs_df["metric"] == metric_key_loop].copy()
                if dfm.empty:
                    continue
                for factor in ["optimizer", "cd_lr", "batch_size", "model"]:
                    ctx = [c for c in ["dataset", "method", "known_count", "epochs", "seed"] if c in dfm.columns]
                    dom_df, ctx_count = _compute_factor_dominance(dfm.rename(columns={"score": "mean"}), factor, metric_key_loop, context_cols=ctx, score_col="mean")
                    if dom_df.empty:
                        continue
                    top = dom_df.iloc[0]
                    rows.append(
                        {
                            "Metric": metric_label_loop,
                            "Factor": factor,
                            "Leader": _safe_value_label(factor, top["value"]),
                            "Wins": f"{int(top['wins'])}/{int(ctx_count)}",
                            "Win rate": float(top["win_rate"]),
                            "Frequency band": _frequency_band(float(top["win_rate"])),
                            "Avg margin %": 100.0 * float(top["avg_margin"]),
                            "Avg margin band": _margin_band(float(top["avg_margin"])),
                            "Peak margin %": 100.0 * float(top["peak_margin"]),
                            "Peak margin band": _margin_band(float(top["peak_margin"])),
                            "Dominance": _dominance_phrase(top["dominance_level"]),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.caption("Not enough variation to compute dominance tables.")


def render_main_rankings_content(df_s: pd.DataFrame, runs_df_all: pd.DataFrame):
    """Experimental relationships sub-tab: Dataset / Method / Model / Known / Opt / BS / LR / Target."""
    metric_labels = INSIGHTS_METRIC_LABELS
    metric_options = _available_metric_selection_keys(df_s, metric_col="metric")
    metric_key_insights = st.radio(
        "Metric",
        options=metric_options,
        format_func=lambda m: metric_labels[m],
        horizontal=True,
        key="insights_metric_radio",
    )
    df_metric = _subset_for_metric_selection(df_s, metric_key_insights, metric_col="metric")
    if df_metric.empty:
        st.caption("No rows for this metric under current filters.")
        return
    runs_metric = _subset_for_metric_selection(runs_df_all, metric_key_insights, metric_col="metric") if not runs_df_all.empty else pd.DataFrame()
    hp_rank_df = (
        df_metric.groupby(
            [
                "dataset",
                "method",
                "model",
                "known_count",
                "optimizer",
                "batch_size",
                "cd_lr",
                "weight_decay",
                "epochs",
            ],
            dropna=False,
        )["mean"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_score", "count": "n_rows"})
    )
    sub_dataset, sub_method, sub_model, sub_known, sub_hp_opt, sub_hp_bs, sub_hp_lr, sub_target = st.tabs(
        ["Dataset", "Method", "Model", "Known", "Opt", "BS", "LR", "Target"]
    )
    with sub_dataset:
        st.caption(
            "Per dataset: opening factor-importance ranking (same matched-configuration logic as Tables → Factor variation), "
            "then method/model/optimizer/HP leaders with dominance frequency and average/peak margins."
        )
        render_dataset_insight_tab(runs_metric, df_metric, metric_key_insights)
    with sub_method:
        st.caption(
            "Per method: best dataset/model/optimizer/HP settings plus how strongly each method dominates across contexts."
        )
        render_method_analysis(runs_metric, df_metric, metric_key_insights)
    with sub_model:
        st.caption(
            "Per model: best dataset/method/optimizer/HP settings plus dominance profile."
        )
        render_model_analysis(runs_metric, df_metric, metric_key_insights)
    with sub_known:
        st.caption(
            "Per known-count setting: best dataset/method/model/optimizer/HP settings plus dominance profile."
        )
        render_known_analysis(runs_metric, df_metric, metric_key_insights)
    with sub_hp_opt:
        st.caption(
            "Optimizer aggregates and slice-level wins; full best config per method–model slice is listed here once."
        )
        render_hyperparameter_factor_stats(
            runs_metric,
            df_metric,
            metric_key_insights,
            factor_specs=[("optimizer", "Optimizer")],
            dataset_heading_suffix="Optimizer aggregates",
        )
        st.markdown("---")
        render_hyperparameter_slice_analysis(
            df_metric,
            hp_rank_df,
            metric_key_insights,
            factor_specs=[("optimizer", "Optimizer")],
            dataset_heading_suffix="Optimizer slice analysis",
            show_slice_best_config=True,
        )
    with sub_hp_bs:
        st.caption("Batch size aggregates and slice-level win analysis (method–model slices).")
        render_hyperparameter_factor_stats(
            runs_metric,
            df_metric,
            metric_key_insights,
            factor_specs=[("batch_size", "Batch size")],
            dataset_heading_suffix="Batch size aggregates",
        )
        st.markdown("---")
        render_hyperparameter_slice_analysis(
            df_metric,
            hp_rank_df,
            metric_key_insights,
            factor_specs=[("batch_size", "Batch size")],
            dataset_heading_suffix="Batch size slice analysis",
            show_slice_best_config=False,
        )
    with sub_hp_lr:
        st.caption("Learning rate aggregates and slice-level win analysis (method–model slices).")
        render_hyperparameter_factor_stats(
            runs_metric,
            df_metric,
            metric_key_insights,
            factor_specs=[("cd_lr", "Learning rate")],
            dataset_heading_suffix="Learning rate aggregates",
        )
        st.markdown("---")
        render_hyperparameter_slice_analysis(
            df_metric,
            hp_rank_df,
            metric_key_insights,
            factor_specs=[("cd_lr", "Learning rate")],
            dataset_heading_suffix="Learning rate slice analysis",
            show_slice_best_config=False,
        )
    with sub_target:
        render_experimental_target_relationships(df_s)


def render_main_factorial_anova(runs_df: pd.DataFrame):
    """Dominance overview (replaces previous ANOVA table)."""
    st.caption("Dominance overview under current sidebar filters (frequency + average/peak margins).")
    st.markdown("#### Dominance overview")
    if runs_df.empty:
        st.caption("No run-level rows available under current filters.")
        return

    metric_labels = INSIGHTS_METRIC_LABELS
    metric_options = _available_metric_selection_keys(runs_df, metric_col="metric")
    metric_key = st.selectbox(
        "Metric for dominance",
        options=metric_options,
        format_func=lambda m: metric_labels[m],
        key="stats_dominance_metric",
    )
    dfm = _subset_for_metric_selection(runs_df, metric_key, metric_col="metric")
    if dfm.empty:
        st.caption("No rows for selected metric under current filters.")
        return
    source = dfm.rename(columns={"score": "mean"})
    method_col = "method_display" if "method_display" in source.columns else "method"
    specs = [
        (method_col, "Method", ["dataset", "model", "optimizer", "batch_size", "cd_lr", "epochs", "known_count", "seed"]),
        ("model", "Model", ["dataset", method_col, "optimizer", "batch_size", "cd_lr", "epochs", "known_count", "seed"]),
        ("optimizer", "Optimizer", ["dataset", method_col, "model", "batch_size", "cd_lr", "epochs", "known_count", "seed"]),
        ("batch_size", "Batch size", ["dataset", method_col, "model", "optimizer", "cd_lr", "epochs", "known_count", "seed"]),
        ("cd_lr", "Learning rate", ["dataset", method_col, "model", "optimizer", "batch_size", "epochs", "known_count", "seed"]),
    ]
    rows = []
    for factor_col, label, context_cols in specs:
        if factor_col not in source.columns:
            continue
        dom_df, ctx = _compute_factor_dominance(
            source,
            factor_col=factor_col,
            metric_key=metric_key,
            context_cols=[c for c in context_cols if c in source.columns],
            score_col="mean",
        )
        if dom_df.empty:
            continue
        top = dom_df.iloc[0]
        rows.append(
            {
                "Factor": label,
                "Leader": _safe_value_label(factor_col, top["value"]),
                "Wins": f"{int(top['wins'])}/{ctx}",
                "Win rate": float(top["win_rate"]),
                "Frequency band": _frequency_band(float(top["win_rate"])),
                "Avg margin %": 100.0 * float(top["avg_margin"]),
                "Avg margin band": _margin_band(float(top["avg_margin"])),
                "Peak margin %": 100.0 * float(top["peak_margin"]),
                "Peak margin band": _margin_band(float(top["peak_margin"])),
                "Dominance": _dominance_phrase(top["dominance_level"]),
            }
        )
    if not rows:
        st.caption("Not enough variation to compute dominance.")
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
