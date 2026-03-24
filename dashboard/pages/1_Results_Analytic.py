"""
Results analytic page: tables from result_dir with a dedicated sidebar (filters only on this page).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import result_reader as rr
except ImportError:
    rr = None
try:
    import plotly.graph_objects as go
except ImportError:
    go = None
try:
    from dashboard import report_utils
except ImportError:
    report_utils = None
try:
    from experiments.workspaces import WORKSPACE_CONFIGS, normalize_result_dir, workspace_for_result_dir
except ImportError:
    WORKSPACE_CONFIGS = {
        "main_experiments": {"label": "Main", "result_dir": "results/main_experiments"},
        "hp_ablation": {"label": "HP Ablation", "result_dir": "results/hp_ablation"},
        "negative_ablation": {"label": "Neg Ablation", "result_dir": "results/negative_ablation"},
        "ssl_ablation": {"label": "SSL Ablation", "result_dir": "results/ssl_ablation"},
    }

    def normalize_result_dir(path):
        if path == "results":
            return "results/main_experiments"
        if path == "ablation_results":
            return "results/negative_ablation"
        return path

    def workspace_for_result_dir(path):
        for key, cfg in WORKSPACE_CONFIGS.items():
            if cfg["result_dir"] == path:
                return key
        return "main_experiments"

import streamlit as st
import pandas as pd
import numpy as np
try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
except Exception:
    smf = None
    anova_lm = None
    pairwise_tukeyhsd = None
try:
    from scipy.stats import shapiro, levene
except Exception:
    shapiro = None
    levene = None

st.set_page_config(page_title="Results Analytic — OSR Dashboard", layout="wide", initial_sidebar_state="expanded")

# Result directory + data (session state shared with main app)
if "res_result_dir" not in st.session_state:
    st.session_state["res_result_dir"] = "results/main_experiments"
st.session_state["res_result_dir"] = normalize_result_dir(st.session_state["res_result_dir"])
result_dir = st.session_state["res_result_dir"]
result_path = PROJECT_ROOT / result_dir
data_raw = {}
configs = {}
if result_path.is_dir() and rr is not None:
    data_raw = rr.load_all_results(str(result_path.resolve()))
    configs = rr.discover_configs(data_raw) if data_raw else {}

ALL_DATASETS_FIXED = ["mnist", "fashion-mnist", "cifar10", "cifar100", "svhn", "tiny-imagenet"]
DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "fashion-mnist": "FMNIST",
    "cifar10": "CIF10",
    "cifar100": "CIF100",
    "svhn": "SVHN",
    "tiny-imagenet": "TinyIm",
}
ALL_MODELS_FIXED = [
    "SimpleCNN", "SimpleCNN2", "SimpleCNN3", "SimpleCNN4", "SimpleCNN5",
    "LeNet5", "AlexNetStyleCNN", "LargeCNN", "VGG16BN", "ResNet18Custom",
]
MODEL_DISPLAY_NAMES = {
    "SimpleCNN": "SCNN",
    "SimpleCNN2": "SCNN2",
    "SimpleCNN3": "SCNN3",
    "SimpleCNN4": "SCNN4",
    "SimpleCNN5": "SCNN5",
    "LeNet5": "LeNet5",
    "AlexNetStyleCNN": "AlexNet",
    "LargeCNN": "LCNN",
    "VGG16BN": "VGG16",
    "ResNet18Custom": "RNet18",
}
ALL_OPTS_FIXED = ["adam", "adamw", "sgd"]
ALL_KNOWN_FIXED = [f"{k}_known/variant1" for k in range(1, 10)] + [f"{k}_known/variant2" for k in range(1, 10)]


def _workspace_method_options(workspace_key, discovered_methods):
    ws_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    configured = list(ws_cfg.get("available_methods", []))
    _, _, train_to_alias = _workspace_method_maps(workspace_key)
    discovered_display = [train_to_alias.get(m, m) for m in discovered_methods]
    merged = configured + [m for m in discovered_display if m not in configured]
    return merged


def _workspace_method_maps(workspace_key):
    ws_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    alias_to_ablation = ws_cfg.get("method_alias_to_ablation", {}) or {}
    ablation_to_train = ws_cfg.get("ablation_to_train_method", {}) or {}
    train_to_alias = {}
    for alias, ablation in alias_to_ablation.items():
        train = ablation_to_train.get(ablation, ablation)
        train_to_alias[train] = alias
    return alias_to_ablation, ablation_to_train, train_to_alias


def _method_matches_selection(method_raw, selected_method_filters, workspace_key):
    if not selected_method_filters:
        return False
    alias_to_ablation, ablation_to_train, _ = _workspace_method_maps(workspace_key)
    allowed = set()
    for m in selected_method_filters:
        allowed.add(m)
        ab = alias_to_ablation.get(m, m)
        allowed.add(ab)
        allowed.add(ablation_to_train.get(ab, ab))
    return method_raw in allowed


def _display_method(method_raw, workspace_key):
    _, _, train_to_alias = _workspace_method_maps(workspace_key)
    return train_to_alias.get(method_raw, method_raw)


def _toggle_pills(options, key_prefix, labels=None, cols=4):
    """Render Home-like pill toggles backed by session_state booleans."""
    labels = labels or {}
    if not options:
        return
    ncols = max(1, int(cols))
    rows = [options[i:i + ncols] for i in range(0, len(options), ncols)]
    for row in rows:
        c = st.columns(ncols)
        for i, opt in enumerate(row):
            key = f"{key_prefix}{opt}"
            if key not in st.session_state:
                st.session_state[key] = True
            selected = bool(st.session_state.get(key, True))
            label = labels.get(opt, str(opt))
            if c[i].button(label, key=f"{key}_pill", type="primary" if selected else "secondary"):
                st.session_state[key] = not selected


def _known_preset_label(token):
    """Display token like 5_known/variant1 as 5K-V1."""
    try:
        cf, var = str(token).split("/", 1)
        n = cf.replace("_known", "")
        vv = var.replace("variant", "V")
        return f"{n}K-{vv}"
    except Exception:
        return str(token)


def _unpack_result_cfg_key(cfg_key):
    """
    Backward-compatible unpack for result_reader keys:
      old: (model, optimizer, epochs)
      new: (model, optimizer, epochs, batch_size, cd_lr)
    """
    if len(cfg_key) >= 5:
        model, optimizer, epochs, batch_size, cd_lr = cfg_key[:5]
    elif len(cfg_key) >= 3:
        model, optimizer, epochs = cfg_key[:3]
        batch_size, cd_lr = None, None
    else:
        return None, None, None, None, None
    return model, optimizer, epochs, batch_size, cd_lr

# Sidebar: filters only on this page (collapsible with arrow)
with st.sidebar:
    st.markdown("### Filters")
    st.caption("Use the arrow above to collapse this panel.")
    ws_keys = list(WORKSPACE_CONFIGS.keys())
    current_ws = workspace_for_result_dir(result_dir)
    current_ws = current_ws if current_ws in ws_keys else ws_keys[0]
    st.caption("Results workspace")
    ws_cols = st.columns(len(ws_keys))
    for i, ws_key in enumerate(ws_keys):
        label = WORKSPACE_CONFIGS[ws_key]["label"]
        btn_label = f"✓ {label}" if ws_key == current_ws else label
        if ws_cols[i].button(btn_label, key=f"res_ws_btn_{ws_key}", type="primary" if ws_key == current_ws else "secondary"):
            if ws_key != current_ws:
                st.session_state["res_result_dir"] = WORKSPACE_CONFIGS[ws_key]["result_dir"]
                st.rerun()
    st.divider()
    all_datasets_disc = sorted(set(d for (_, _), cfg in configs.items() for kf, cols in cfg["by_known"].items() for d, _ in cols)) if configs else []
    all_known_disc = sorted(set(kf for (_, _), cfg in configs.items() for kf in cfg["by_known"].keys())) if configs else []
    all_methods_disc = sorted(set(m for (_, _), cfg in configs.items() for m in cfg["methods"])) if configs else []
    all_methods_sb = _workspace_method_options(current_ws, all_methods_disc)
    model_opt_list = sorted(configs.keys()) if configs else []
    all_models_disc = sorted(set(m for (m, _) in model_opt_list))
    all_opts_disc = sorted(set(o for (_, o) in model_opt_list))
    all_datasets = sorted(set(ALL_DATASETS_FIXED) | set(all_datasets_disc))
    all_known = sorted(set(ALL_KNOWN_FIXED) | set(all_known_disc))
    all_models_sb = sorted(set(ALL_MODELS_FIXED) | set(all_models_disc))
    all_opts_sb = sorted(set(ALL_OPTS_FIXED) | set(all_opts_disc))
    all_epochs_sb = sorted(set(_unpack_result_cfg_key(k)[2] for k in data_raw.keys() if _unpack_result_cfg_key(k)[2] is not None)) if data_raw else []
    all_bs_sb = sorted(set(_unpack_result_cfg_key(k)[3] for k in data_raw.keys() if _unpack_result_cfg_key(k)[3] is not None))
    all_lr_sb = sorted(set(_unpack_result_cfg_key(k)[4] for k in data_raw.keys() if _unpack_result_cfg_key(k)[4] is not None))

    if "res_epochs" not in st.session_state:
        st.session_state["res_epochs"] = all_epochs_sb

    st.write("**Method**")
    _toggle_pills(all_methods_sb, "res_method_", cols=4)
    _meth_sel = [m for m in all_methods_sb if st.session_state.get(f"res_method_{m}", True)]
    st.caption(f"Selected: {', '.join(_meth_sel) or 'none'}")

    st.write("**Dataset**")
    ds_labels = {d: DATASET_DISPLAY_NAMES.get(d, d) for d in all_datasets}
    _toggle_pills(all_datasets, "res_dataset_", labels=ds_labels, cols=max(1, len(all_datasets)))
    _ds_sel = [d for d in all_datasets if st.session_state.get(f"res_dataset_{d}", True)]
    st.caption(f"Selected: {', '.join(DATASET_DISPLAY_NAMES.get(d, d) for d in _ds_sel) or 'none'}")

    st.write("**Known classes**")
    st.caption("Select preset(s).")
    v1_tokens = [t for t in all_known if str(t).endswith("/variant1")]
    v2_tokens = [t for t in all_known if str(t).endswith("/variant2")]
    for tokens_in_row in (v1_tokens, v2_tokens):
        if not tokens_in_row:
            continue
        labels = {t: _known_preset_label(t) for t in tokens_in_row}
        _toggle_pills(tokens_in_row, "res_known_", labels=labels, cols=len(tokens_in_row))
    _k_sel = [k for k in all_known if st.session_state.get(f"res_known_{k}", True)]
    st.caption(f"Selected: {', '.join(_known_preset_label(k) for k in _k_sel) or 'none'}")

    st.write("**Model**")
    model_labels = {m: MODEL_DISPLAY_NAMES.get(m, m) for m in all_models_sb}
    _toggle_pills(all_models_sb, "res_model_", labels=model_labels, cols=4)
    _m_sel = [m for m in all_models_sb if st.session_state.get(f"res_model_{m}", True)]
    st.caption(f"Selected: {', '.join(MODEL_DISPLAY_NAMES.get(m, m) for m in _m_sel) or 'none'}")

    st.write("**Optimizer**")
    _toggle_pills(all_opts_sb, "res_opt_", cols=3)
    _o_sel = [o for o in all_opts_sb if st.session_state.get(f"res_opt_{o}", True)]
    st.caption(f"Selected: {', '.join(_o_sel) or 'none'}")

    st.write("**Batch size**")
    bs_labels = {b: str(int(b)) for b in all_bs_sb}
    _toggle_pills(all_bs_sb, "res_bs_", labels=bs_labels, cols=min(6, max(1, len(all_bs_sb)))) if all_bs_sb else st.caption("No batch-size metadata yet.")
    _bs_sel = [b for b in all_bs_sb if st.session_state.get(f"res_bs_{b}", True)]
    if all_bs_sb:
        st.caption(f"Selected: {', '.join(str(int(x)) for x in _bs_sel) or 'none'}")

    st.write("**Learning rate**")
    lr_labels = {lr: f"{float(lr):.2e}" for lr in all_lr_sb}
    _toggle_pills(all_lr_sb, "res_lr_", labels=lr_labels, cols=min(6, max(1, len(all_lr_sb)))) if all_lr_sb else st.caption("No learning-rate metadata yet.")
    _lr_sel = [lr for lr in all_lr_sb if st.session_state.get(f"res_lr_{lr}", True)]
    if all_lr_sb:
        st.caption(f"Selected: {', '.join(f'{float(x):.2e}' for x in _lr_sel) or 'none'}")

    st.caption("Epochs (for Loss, Confusion matrix, Results trend)")
    st.multiselect(
        "Epochs",
        options=all_epochs_sb,
        default=st.session_state.get("res_epochs") or all_epochs_sb,
        key="res_epochs",
        label_visibility="collapsed",
    )
    if not configs:
        st.info("No results discovered for this workspace yet. Filters still available.")

def _discover_analytics_paths(result_path):
    """Discover paths to graphs/ and confusion_matrix/. Prefers JSON over PNG when both exist."""
    result_path = Path(result_path).resolve()
    if not result_path.is_dir():
        return [], []
    graph_entries = []
    cm_entries = []
    for epochs_dir in result_path.rglob("epochs_*"):
        if not epochs_dir.is_dir():
            continue
        rel = epochs_dir.relative_to(result_path).parts
        parsed = rr._parse_result_rel_parts(rel) if rr is not None and hasattr(rr, "_parse_result_rel_parts") else None
        if parsed is None:
            continue
        method, dataset, known, model, optimizer, epochs_folder = parsed
        try:
            epochs = int(str(epochs_folder).replace("epochs_", ""))
        except ValueError:
            continue
        graphs_dir = epochs_dir / "graphs"
        cm_dir = epochs_dir / "confusion_matrix"
        if graphs_dir.is_dir():
            graph_seeds = set()
            for p in graphs_dir.glob("loss_and_scores_seed_*"):
                try:
                    s = int(Path(p).stem.replace("loss_and_scores_seed_", ""))
                except ValueError:
                    s = 0
                graph_seeds.add(s)
            for seed in sorted(graph_seeds):
                json_p = graphs_dir / f"loss_and_scores_seed_{seed}.json"
                png_p = graphs_dir / f"loss_and_scores_seed_{seed}.png"
                json_path = str(json_p) if json_p.exists() else None
                png_path = str(png_p) if png_p.exists() else None
                if json_path or png_path:
                    graph_entries.append((method, dataset, known, model, optimizer, epochs, seed, json_path, png_path))
        if cm_dir.is_dir():
            cm_seeds = set()
            for p in cm_dir.glob("confusion_matrix_seed_*"):
                try:
                    s = int(Path(p).stem.replace("confusion_matrix_seed_", ""))
                except ValueError:
                    s = 0
                cm_seeds.add(s)
            for seed in sorted(cm_seeds):
                json_p = cm_dir / f"confusion_matrix_seed_{seed}.json"
                png_p = cm_dir / f"confusion_matrix_seed_{seed}.png"
                json_path = str(json_p) if json_p.exists() else None
                png_path = str(png_p) if png_p.exists() else None
                if json_path or png_path:
                    cm_entries.append((method, dataset, known, model, optimizer, epochs, seed, json_path, png_path))
    return graph_entries, cm_entries


def _plot_loss_and_scores_from_json(json_path):
    """Load loss_and_scores JSON and return list of Plotly figures (loss + validation)."""
    if go is None:
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    figs = []
    epochs = data.get("epoch", [])
    train_loss = data.get("train_loss", [])
    if epochs and train_loss:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs, y=train_loss, mode="lines", name="Train loss (total)", line=dict(color="#4a9eff")))
        train_loss_neg = data.get("train_loss_negative", [])
        if train_loss_neg:
            fig_loss.add_trace(go.Scatter(x=epochs, y=train_loss_neg, mode="lines", name="Train loss (negative)", line=dict(color="#e74c3c")))
        fig_loss.update_layout(title="Train loss vs epoch", xaxis_title="Epoch", yaxis_title="Loss", template="plotly_dark", height=320, margin=dict(t=40, b=40))
        figs.append(fig_loss)
    val_epoch = data.get("val_epoch", [])
    if val_epoch:
        fig_val = go.Figure()
        if "val_known_accuracy" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=data["val_known_accuracy"], mode="lines+markers", name="Known acc (%)", line=dict(color="#2ecc71")))
        if "val_unknown_accuracy" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=data["val_unknown_accuracy"], mode="lines+markers", name="Unknown acc (0.5)", line=dict(color="#00bcd4")))
        if "val_unknown_accuracy_bls" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=data["val_unknown_accuracy_bls"], mode="lines+markers", name="Unknown acc (BLS)", line=dict(color="#2196f3")))
        if "val_unknown_accuracy_evt" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=data["val_unknown_accuracy_evt"], mode="lines+markers", name="Unknown acc (EVT)", line=dict(color="#f44336")))
        if "val_auroc" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=[x * 100 for x in data["val_auroc"]], mode="lines+markers", name="AUROC (×100)", line=dict(color="#9b59b6")))
        if "val_aupr_in" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=[x * 100 for x in data["val_aupr_in"]], mode="lines+markers", name="AUPR-in (×100)", line=dict(color="#f39c12")))
        if "val_aupr_out" in data:
            fig_val.add_trace(go.Scatter(x=val_epoch, y=[x * 100 for x in data["val_aupr_out"]], mode="lines+markers", name="AUPR-out (×100)", line=dict(color="#1abc9c")))
        if fig_val.data:
            fig_val.update_layout(title="Validation: known/unknown acc, AUROC, AUPR-in/out", xaxis_title="Epoch", yaxis_title="Score", template="plotly_dark", height=320, margin=dict(t=40, b=40))
            figs.append(fig_val)
    return figs


def _plot_confusion_matrix_from_json(json_path):
    """Load confusion_matrix JSON and return a Plotly heatmap figure, or None."""
    if go is None:
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    cm = data.get("confusion_matrix", [])
    row_labels = data.get("confusion_matrix_row_labels", [])
    col_labels = data.get("confusion_matrix_col_labels", [])
    if not cm:
        return None
    n_rows, n_cols = len(cm), len(cm[0]) if cm else 0
    x_vals = col_labels or list(range(n_cols))
    y_vals = row_labels or list(range(n_rows))
    z_flat = [v for row in cm for v in row]
    z_min, z_max = min(z_flat), max(z_flat)
    z_range = z_max - z_min if z_max > z_min else 1.0
    annotations = []
    for i in range(n_rows):
        for j in range(n_cols):
            val = cm[i][j]
            norm = (val - z_min) / z_range if z_range else 0.5
            font_color = "white" if norm > 0.5 else "black"
            annotations.append(dict(
                x=x_vals[j], y=y_vals[i],
                text=str(int(round(val))),
                showarrow=False,
                font=dict(size=12, color=font_color),
                xref="x", yref="y",
            ))
    fig = go.Figure(data=go.Heatmap(z=cm, x=x_vals, y=y_vals, colorscale="Blues", hoverongaps=False))
    fig.update_layout(
        annotations=annotations,
        title="Confusion matrix (True vs Predicted)",
        xaxis_title="Predicted",
        yaxis_title="True",
        template="plotly_dark",
        height=400 + max(0, len(cm) * 24),
        margin=dict(t=50, b=50),
    )
    return fig


def _n_known_from_folder(known_folder):
    """Return number of known classes from known_folder e.g. Known_0_1_2 -> 3."""
    leaf = rr._known_folder_leaf(known_folder) if rr is not None and hasattr(rr, "_known_folder_leaf") else str(known_folder).replace("\\", "/").split("/")[-1]
    if not leaf or not leaf.startswith("Known_"):
        return 0
    rest = leaf.replace("Known_", "", 1).strip()
    return len([x for x in rest.split("_") if x.strip()]) if rest else 0


def _style_bold_max(df):
    """Return a Styler that bolds the largest value in each column (numeric or parseable as number)."""
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("—", ""):
            return None
        try:
            return float(s.split()[0].replace(",", ""))
        except Exception:
            return None

    def bold_max(s):
        if s.name == "Method":
            return [""] * len(s)
        vals = s.apply(_to_float)
        if vals.isna().all():
            return [""] * len(s)
        vals = vals.fillna(float("-inf"))
        m = vals.max()
        if m == float("-inf"):
            return [""] * len(s)
        return ["font-weight: bold" if v == m else "" for v in vals]

    return df.style.apply(bold_max)


def _style_bold_min(df):
    """Bold the smallest value in each column (for lower-is-better metrics e.g. FPR95)."""
    def _to_float(x):
        if pd.isna(x):
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if s in ("—", ""):
            return None
        try:
            return float(s.split()[0].replace(",", ""))
        except Exception:
            return None

    def bold_min(s):
        if s.name == "Method":
            return [""] * len(s)
        vals = s.apply(_to_float)
        if vals.isna().all():
            return [""] * len(s)
        vals = vals.fillna(float("inf"))
        m = vals.min()
        if m == float("inf"):
            return [""] * len(s)
        return ["font-weight: bold" if v == m else "" for v in vals]

    return df.style.apply(bold_min)


def _style_pvals(df, p_col="PR(>F)"):
    def _color(v):
        try:
            x = float(v)
        except Exception:
            return ""
        return "color: #16a34a; font-weight: 600;" if x < 0.05 else "color: #dc2626; font-weight: 600;"
    if p_col in df.columns:
        return df.style.map(_color, subset=[p_col])
    return df.style


def _known_context(known_folder):
    parts = str(known_folder).replace("\\", "/").split("/")
    prefix_parts = parts[:-1]
    known_preset = "/".join(prefix_parts) if prefix_parts else str(known_folder)
    known_split = next((p for p in prefix_parts if str(p).startswith("variant")), None)
    if known_split is None and prefix_parts:
        known_split = prefix_parts[-1]
    return {
        "known_preset": known_preset,
        "known_split": known_split or "default",
        "known_count": int(_n_known_from_folder(known_folder)),
    }


def _build_long_runs_df(result_path, method_sel, dataset_sel, known_sel, model_opt_sel, epoch_sel, batch_sel=None, lr_sel=None, workspace_key="main_experiments"):
    rows = []
    for json_path in result_path.rglob("result_json/results_seed_*.json"):
        try:
            rel = json_path.relative_to(result_path).parts
            parsed = rr._parse_result_rel_parts(rel) if rr is not None and hasattr(rr, "_parse_result_rel_parts") else None
            if parsed is None:
                continue
            method, dataset, known_folder, model, optimizer, epochs_folder = parsed
            if (not _method_matches_selection(method, method_sel, workspace_key)) or dataset not in dataset_sel or known_folder not in known_sel:
                continue
            if (model, optimizer) not in model_opt_sel:
                continue
            epochs = int(epochs_folder.replace("epochs_", ""))
            if epoch_sel and epochs not in epoch_sel:
                continue
            stem = json_path.stem
            seed = int(stem.replace("results_seed_", ""))
            with open(json_path, "r", encoding="utf-8") as f:
                js = json.load(f)
            batch_size = js.get("batch_size")
            cd_lr = js.get("cd_lr")
            if batch_sel and batch_size not in batch_sel:
                continue
            if lr_sel and cd_lr not in lr_sel:
                continue
            known_ctx = _known_context(known_folder)
            method_display = _display_method(method, workspace_key)
            for metric in ["known_accuracy", "auroc", "aupr_in", "aupr_out", "unknown_accuracy", "oscr", "fpr95"]:
                val = js.get(metric)
                if isinstance(val, (int, float)):
                    rows.append(
                        {
                            "score": float(val),
                            "metric": metric,
                            "method": method,
                            "method_display": method_display,
                            "dataset": dataset,
                            "model": model,
                            "optimizer": optimizer,
                            "seed": str(seed),
                            "known": known_folder,
                            "known_preset": known_ctx["known_preset"],
                            "known_split": known_ctx["known_split"],
                            "known_count": known_ctx["known_count"],
                            "epochs": int(epochs),
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
                        }
                    )
        except Exception:
            continue
    return pd.DataFrame(rows)


def _valid_factor_interaction(df, left_factor, right_factor):
    if left_factor not in df.columns or right_factor not in df.columns:
        return False
    if df[left_factor].nunique() < 2 or df[right_factor].nunique() < 2:
        return False
    ct = pd.crosstab(df[left_factor], df[right_factor])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return False
    # Require each level of either factor to appear with >=2 levels of the other.
    if ((ct > 0).sum(axis=1) >= 2).all() and ((ct > 0).sum(axis=0) >= 2).all():
        return True
    return False


def _valid_method_interaction(df, factor):
    return _valid_factor_interaction(df, "method", factor)


def _metric_is_lower_better(metric_key):
    return metric_key in {"fpr95"}


def _metric_direction_word(metric_key):
    return "lowest" if _metric_is_lower_better(metric_key) else "highest"


def _sort_metric_df(df, metric_key, score_col="mean_score"):
    ascending = _metric_is_lower_better(metric_key)
    return df.sort_values(by=[score_col], ascending=ascending, kind="mergesort")


def _anova_term_label(term):
    label = str(term)
    label = label.replace("C(", "").replace(")", "")
    label = label.replace("cd_lr", "lr")
    label = label.replace(":", " × ")
    return label


def _format_metric_value(metric_key, value):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.4f}" if metric_key in {"auroc", "aupr_in", "aupr_out", "oscr", "fpr95"} else f"{value:.2f}"


def _format_lr_value(value):
    if value is None:
        return "—"
    try:
        return f"{float(value):.2e}"
    except Exception:
        return str(value)


def _extract_hp_anova_table(dfm, focus_factors, fixed_factors):
    if smf is None or anova_lm is None or dfm.empty:
        return None, None, False, "statsmodels is unavailable."

    candidate_focus = [f for f in focus_factors if f in dfm.columns and dfm[f].nunique(dropna=True) > 1]
    if not candidate_focus:
        return None, None, False, "No varying HP factors under the current filters."

    candidate_fixed = [f for f in fixed_factors if f in dfm.columns and dfm[f].nunique(dropna=True) > 1]
    main_terms = [f"C({f})" for f in candidate_focus + candidate_fixed]
    interaction_terms = []
    focus_term_labels = {f"C({f})" for f in candidate_focus}
    for focus in candidate_focus:
        for fixed in candidate_fixed:
            if _valid_factor_interaction(dfm, focus, fixed):
                interaction_terms.append(f"C({focus}):C({fixed})")

    formula_terms = main_terms + interaction_terms
    if not formula_terms:
        return None, None, False, "Not enough factor variation for ANOVA."

    formula = "score ~ " + " + ".join(formula_terms)
    model_ols = smf.ols(formula, data=dfm).fit()
    try:
        anova_df = anova_lm(model_ols, typ=2)
        robust_used = False
    except Exception:
        anova_df = anova_lm(model_ols, typ=2, robust="hc3")
        robust_used = True

    anova_df = anova_df.reset_index().rename(columns={"index": "factor"})
    if anova_df.empty:
        return None, formula, robust_used, "ANOVA returned no rows."

    anova_df["factor"] = anova_df["factor"].astype(str)
    resid_row = anova_df[anova_df["factor"].str.lower() == "residual"]
    residual_ss = float(resid_row["sum_sq"].iloc[0]) if len(resid_row) and "sum_sq" in resid_row.columns else np.nan
    residual_df = float(resid_row["df"].iloc[0]) if len(resid_row) and "df" in resid_row.columns else np.nan
    total_ss = float(anova_df["sum_sq"].sum()) if "sum_sq" in anova_df.columns else np.nan
    ms_error = (residual_ss / residual_df) if np.isfinite(residual_ss) and np.isfinite(residual_df) and residual_df > 0 else np.nan

    focus_rows = []
    for _, row in anova_df.iterrows():
        factor = str(row.get("factor", ""))
        if factor.lower() == "residual":
            continue
        if factor in focus_term_labels or any(factor.startswith(f"C({focus}):") or factor.endswith(f":C({focus})") for focus in candidate_focus):
            focus_rows.append(row)
    if not focus_rows:
        return None, formula, robust_used, "No HP-factor rows were estimable."

    focus_df = pd.DataFrame(focus_rows).copy()
    focus_df["factor_label"] = focus_df["factor"].map(_anova_term_label)
    focus_df["p_value"] = pd.to_numeric(focus_df.get("PR(>F)"), errors="coerce")
    focus_df["F_stat"] = pd.to_numeric(focus_df.get("F"), errors="coerce")
    focus_df["df_num"] = pd.to_numeric(focus_df.get("df"), errors="coerce")
    focus_df["df_den"] = residual_df if np.isfinite(residual_df) else np.nan
    if np.isfinite(total_ss) and total_ss > 0:
        focus_df["eta_sq"] = pd.to_numeric(focus_df.get("sum_sq"), errors="coerce") / total_ss
    else:
        focus_df["eta_sq"] = np.nan
    if np.isfinite(total_ss) and total_ss > 0 and np.isfinite(ms_error):
        focus_df["omega_sq"] = (
            pd.to_numeric(focus_df.get("sum_sq"), errors="coerce") - focus_df["df_num"] * ms_error
        ) / (total_ss + ms_error)
    else:
        focus_df["omega_sq"] = np.nan
    for col in ["eta_sq", "omega_sq"]:
        focus_df[col] = pd.to_numeric(focus_df[col], errors="coerce").round(4)
    return focus_df, formula, robust_used, None


def _build_hp_insights(dfm, metric_key, anova_focus_df=None):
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
                ordered = _sort_metric_df(g, metric_key, score_col="mean_score")
                best_lr_rows.append(ordered.iloc[0])
        best_lr_df = pd.DataFrame(best_lr_rows)
        if not best_lr_df.empty:
            best_lr_df = best_lr_df.sort_values(by=["method_display", "dataset"], kind="mergesort").reset_index(drop=True)
            for _, row in best_lr_df.head(6).iterrows():
                insight_lines.append(
                    f"{row['method_display']} on {row['dataset']}: {_metric_direction_word(metric_key)} mean {metric_key} occurs at lr {_format_lr_value(row['cd_lr'])} "
                    f"({_format_metric_value(metric_key, row['mean_score'])}, n={int(row['runs'])} runs)."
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
        top_cfg = _sort_metric_df(top_cfg, metric_key, score_col="mean_score").reset_index(drop=True)
        top_row = top_cfg.iloc[0]
        insight_lines.append(
            f"Best observed configuration for {metric_key}: method={top_row['method_display']}, dataset={top_row['dataset']}, "
            f"model={top_row['model']}, optimizer={top_row['optimizer']}, batch_size={top_row['batch_size']}, "
            f"lr={_format_lr_value(top_row['cd_lr'])}, known={top_row['known_preset']}, epochs={int(top_row['epochs'])} "
            f"with mean score {_format_metric_value(metric_key, top_row['mean_score'])} across {int(top_row['runs'])} run(s)."
        )

    if anova_focus_df is not None and not anova_focus_df.empty:
        ranked_sig = anova_focus_df.sort_values(
            by=["p_value", "omega_sq", "eta_sq", "factor_label"],
            ascending=[True, False, False, True],
            kind="mergesort",
        )
        significant = ranked_sig[ranked_sig["p_value"] < 0.05]
        if not significant.empty:
            top_sig = significant.iloc[0]
            insight_lines.append(
                f"Most significant HP term: {top_sig['factor_label']} (p={top_sig['p_value']:.4g}, F={top_sig['F_stat']:.3f}, "
                f"eta^2={top_sig['eta_sq']:.4f}, omega^2={top_sig['omega_sq']:.4f})."
            )
        effectful = ranked_sig.dropna(subset=["omega_sq"]).sort_values(
            by=["omega_sq", "eta_sq", "p_value", "factor_label"],
            ascending=[False, False, True, True],
            kind="mergesort",
        )
        if not effectful.empty:
            top_eff = effectful.iloc[0]
            insight_lines.append(
                f"Largest estimated HP effect: {top_eff['factor_label']} (omega^2={top_eff['omega_sq']:.4f}, eta^2={top_eff['eta_sq']:.4f}, p={top_eff['p_value']:.4g})."
            )
        anova_summary_df = ranked_sig[["factor_label", "p_value", "F_stat", "df_num", "df_den", "eta_sq", "omega_sq"]].reset_index(drop=True)
    else:
        anova_summary_df = pd.DataFrame()

    return insight_lines, best_lr_df, anova_summary_df


# Report metric keys and titles (same as Result metrics tabs)
REPORT_METRICS = [
    ("known_accuracy", "Known accuracy (%)"),
    ("auroc", "AUROC"),
    ("aupr_in", "AUPR-in"),
    ("aupr_out", "AUPR-out"),
    ("fpr95", "FPR95 (lower is better)"),
    ("oscr", "OSCR"),
    ("unknown_accuracy", "Unknown accuracy (%)"),
]


def _build_report_data(data_raw, configs, result_dir, rr):
    """Build filter_summary, table_sections, and stats_df from current sidebar filters (same logic as page)."""
    if not data_raw or not configs or not rr:
        return None, [], None
    current_ws = workspace_for_result_dir(result_dir)
    all_datasets_disc = sorted(set(d for (_, _), cfg in configs.items() for kf, cols in cfg["by_known"].items() for d, _ in cols))
    all_known = sorted(set(kf for (_, _), cfg in configs.items() for kf in cfg["by_known"].keys()))
    all_methods_disc = sorted(set(m for (_, _), cfg in configs.items() for m in cfg["methods"]))
    all_methods = _workspace_method_options(current_ws, all_methods_disc)
    model_opt_list = sorted(configs.keys())
    all_models_disc = sorted(set(m for (m, _) in model_opt_list))
    all_opts_disc = sorted(set(o for (_, o) in model_opt_list))
    all_datasets = sorted(set(ALL_DATASETS_FIXED) | set(all_datasets_disc))
    all_models = sorted(set(ALL_MODELS_FIXED) | set(all_models_disc))
    all_opts = sorted(set(ALL_OPTS_FIXED) | set(all_opts_disc))
    all_epochs = sorted(set(_unpack_result_cfg_key(k)[2] for k in data_raw.keys() if _unpack_result_cfg_key(k)[2] is not None))
    all_bs = sorted(set(_unpack_result_cfg_key(k)[3] for k in data_raw.keys() if _unpack_result_cfg_key(k)[3] is not None))
    all_lr = sorted(set(_unpack_result_cfg_key(k)[4] for k in data_raw.keys() if _unpack_result_cfg_key(k)[4] is not None))
    method_sel = [m for m in all_methods if st.session_state.get(f"res_method_{m}", True)]
    dataset_sel = [d for d in all_datasets if st.session_state.get(f"res_dataset_{d}", True)]
    known_sel = [k for k in all_known if st.session_state.get(f"res_known_{k}", True)]
    model_sel = [m for m in all_models if st.session_state.get(f"res_model_{m}", True)]
    opt_sel = [o for o in all_opts if st.session_state.get(f"res_opt_{o}", True)]
    bs_sel = [b for b in all_bs if st.session_state.get(f"res_bs_{b}", True)] if all_bs else []
    lr_sel = [lr for lr in all_lr if st.session_state.get(f"res_lr_{lr}", True)] if all_lr else []
    model_opt_sel = [(m, o) for (m, o) in model_opt_list if m in model_sel and o in opt_sel]
    epoch_sel = st.session_state.get("res_epochs") or all_epochs
    filter_summary = f"Result dir: {result_dir} | Methods: {', '.join(method_sel[:6])}{'...' if len(method_sel) > 6 else ''} | Datasets: {', '.join(dataset_sel)} | Known: {len(known_sel)} sets"
    table_sections = []
    for (model, optimizer) in model_opt_sel:
        if (model, optimizer) not in configs:
            continue
        methods = [m for m in configs[(model, optimizer)]["methods"] if _method_matches_selection(m, method_sel, current_ws)]
        by_known = configs[(model, optimizer)]["by_known"]
        for metric_key, metric_title in REPORT_METRICS:
            for known_folder in known_sel:
                if known_folder not in by_known:
                    continue
                columns_order = [(d, e) for d, e in by_known[known_folder] if d in dataset_sel and e in epoch_sel]
                if not columns_order:
                    continue
                data_config_per_known = {}
                for cfg_key, key_metrics in data_raw.items():
                    m, o, epochs, batch_size, cd_lr = _unpack_result_cfg_key(cfg_key)
                    if (m, o) != (model, optimizer):
                        continue
                    if bs_sel and batch_size not in bs_sel:
                        continue
                    if lr_sel and cd_lr not in lr_sel:
                        continue
                    for (method, dataset, kf), metrics in key_metrics.items():
                        if kf != known_folder or not _method_matches_selection(method, method_sel, current_ws) or (dataset, epochs) not in columns_order:
                            continue
                        key = (method, dataset, epochs)
                        if key not in data_config_per_known:
                            data_config_per_known[key] = {}
                        data_config_per_known[key].update(metrics)
                methods_order = sorted(methods, key=rr._method_sort_key)
                rows = []
                for method in methods_order:
                    row = {"Method": _display_method(method, current_ws)}
                    for (d, e) in columns_order:
                        vals = data_config_per_known.get((method, d, e), {}).get(metric_key, [])
                        mean, std = rr.aggregate_seeds(vals)
                        row[f"{d} ({e})"] = f"{mean:.2f} ± {std:.2f}" if (mean is not None and std and std > 0) else (f"{mean:.2f}" if mean is not None else "—")
                    rows.append(row)
                if rows:
                    table_sections.append({"title": f"{model} / {optimizer} — {metric_title} — {rr._known_folder_to_title(known_folder)}", "df": pd.DataFrame(rows)})
    # Stats table: same as Statistics > Relative ranking (all 5 metrics, fpr95 lower is better)
    stats_df = None
    if method_sel and model_opt_sel:
        rows_flat = []
        for cfg_key, key_metrics in data_raw.items():
            model, optimizer, epochs, batch_size, cd_lr = _unpack_result_cfg_key(cfg_key)
            if (model, optimizer) not in model_opt_sel:
                continue
            if bs_sel and batch_size not in bs_sel:
                continue
            if lr_sel and cd_lr not in lr_sel:
                continue
            for (method, dataset, kf), metrics in key_metrics.items():
                if (not _method_matches_selection(method, method_sel, current_ws)) or dataset not in dataset_sel or kf not in known_sel:
                    continue
                for metric in ["known_accuracy", "auroc", "aupr_in", "aupr_out", "unknown_accuracy", "oscr", "fpr95"]:
                    vals = metrics.get(metric, [])
                    if not vals:
                        continue
                    mean, std = rr.aggregate_seeds(vals)
                    if mean is None:
                        continue
                    rows_flat.append({"method": _display_method(method, current_ws), "dataset": dataset, "known": kf, "model": model, "optimizer": optimizer, "epochs": epochs, "metric": metric, "mean": mean, "std": std})
        if rows_flat:
            df_s = pd.DataFrame(rows_flat)
            group_cols = ["dataset", "known", "metric", "model", "optimizer", "epochs"]
            grp_no_metric = [c for c in group_cols if c != "metric"]
            lower_better_metrics = {"fpr95"}
            best_parts = []
            for metric in df_s["metric"].unique():
                df_m = df_s[df_s["metric"] == metric]
                if len(df_m) == 0:
                    continue
                if metric in lower_better_metrics:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmin()]
                else:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmax()]
                best_parts.append(best_m)
            best_per_group = pd.concat(best_parts, ignore_index=False) if best_parts else pd.DataFrame()
            wins_total = best_per_group["method"].value_counts() if len(best_per_group) else pd.Series(dtype=int)
            n_comparisons = len(best_per_group)
            methods_in_comparison = sorted(set(df_s["method"].unique()), key=rr._method_sort_key if hasattr(rr, "_method_sort_key") else str)

            def _wins_for_metric(metric_name, lower_is_better=False):
                df_m = df_s[df_s["metric"] == metric_name]
                if len(df_m) == 0:
                    return pd.Series(dtype=int)
                if lower_is_better:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmin()]
                else:
                    best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmax()]
                return best_m["method"].value_counts()

            stats_df = pd.DataFrame({
                "Method": methods_in_comparison,
                "Total wins": [int(wins_total.get(m, 0)) for m in methods_in_comparison],
                "Wins (known acc)": [int(_wins_for_metric("known_accuracy").get(m, 0)) for m in methods_in_comparison],
                "Wins (AUROC)": [int(_wins_for_metric("auroc").get(m, 0)) for m in methods_in_comparison],
                "Wins (AUPR-in)": [int(_wins_for_metric("aupr_in").get(m, 0)) for m in methods_in_comparison],
                "Wins (AUPR-out)": [int(_wins_for_metric("aupr_out").get(m, 0)) for m in methods_in_comparison],
                "Wins (unknown acc)": [int(_wins_for_metric("unknown_accuracy").get(m, 0)) for m in methods_in_comparison],
                "Wins (OSCR)": [int(_wins_for_metric("oscr").get(m, 0)) for m in methods_in_comparison],
                "Wins (FPR95)": [int(_wins_for_metric("fpr95", lower_is_better=True).get(m, 0)) for m in methods_in_comparison],
            })
            stats_df["Win rate (%)"] = (100.0 * stats_df["Total wins"] / n_comparisons).round(1)
    return filter_summary, table_sections, stats_df


# Main: Tables + Analytics tabs
st.title("Results Analytic")
cap_col, btn_col = st.columns([4, 1])
with cap_col:
    st.caption("Use the **sidebar** to select configuration. **Result metrics**: AUROC, AUPR-in, AUPR-out, FPR95, closed-set acc, OSCR, unknown acc. **Graphs**: loss, validation, result trend, confusion matrix. **Statistics**: insights, factorial ANOVA.")
with btn_col:
    if report_utils is not None and report_utils.REPORTLAB_AVAILABLE and st.button("Email report", key="results_email_report"):
        st.session_state["results_email_report_show_dialog"] = True
        st.rerun()

# Email dialog: enter recipient (default from config), then Send or Cancel
if st.session_state.get("results_email_report_show_dialog") and report_utils is not None:
    default_email = getattr(report_utils, "REPORT_EMAIL_TO", "sidd.mustafa4@gmail.com")
    with st.container(border=True):
        st.markdown("**Send report by email**")
        email_recipient = st.text_input("Recipient email", value=default_email, key="results_email_recipient", placeholder="email@example.com")
        if not email_recipient:
            email_recipient = default_email
        send_col, cancel_col = st.columns(2)
        with send_col:
            if st.button("Send report", key="results_email_send"):
                st.session_state["results_email_to"] = st.session_state.get("results_email_recipient", default_email) or default_email
                st.session_state["results_email_report_requested"] = True
                st.session_state["results_email_report_show_dialog"] = False
                st.rerun()
        with cancel_col:
            if st.button("Cancel", key="results_email_cancel"):
                st.session_state["results_email_report_show_dialog"] = False
                st.rerun()

# Build and send report using same data logic as page (_build_report_data)
if st.session_state.get("results_email_report_requested") and report_utils is not None and report_utils.REPORTLAB_AVAILABLE and result_path.is_dir() and data_raw and configs and rr:
    default_email = getattr(report_utils, "REPORT_EMAIL_TO", "sidd.mustafa4@gmail.com")
    email_to = st.session_state.get("results_email_to", default_email) or default_email
    filter_summary, table_sections, stats_df = _build_report_data(data_raw, configs, result_dir, rr)
    st.session_state["results_email_report_requested"] = False
    st.session_state.pop("results_email_to", None)
    if filter_summary is not None:
        pdf_bytes = report_utils.build_pdf(filter_summary, table_sections, [], stats_df)
        if pdf_bytes:
            ok, msg = report_utils.send_report_email(pdf_bytes, to_email=email_to)
            if ok:
                st.success(f"Report sent to {email_to}.")
            else:
                st.error("Email failed: " + msg)
        else:
            st.error("Could not build PDF.")
    else:
        st.warning("No report data for current filters.")

if not result_path.is_dir():
    st.warning("Result directory not found. Use the **sidebar** to pick a workspace under results/.")
elif rr is None:
    st.error("Could not import result_reader.")
else:
    ana_data = data_raw
    ana_configs = configs
    graph_entries, cm_entries = _discover_analytics_paths(result_path)
    # Level 1: Result metrics | Graphs | Statistics
    tab_metrics, tab_graphs, tab_stats = st.tabs(["Result metrics", "Graphs", "Statistics"])

    current_ws_ana = workspace_for_result_dir(result_dir)
    all_methods_ana_disc = sorted(set(e[0] for e in graph_entries + cm_entries) | (set(m for (_, _), cfg in ana_configs.items() for m in cfg["methods"]) if ana_configs else set()))
    all_methods_ana = _workspace_method_options(current_ws_ana, all_methods_ana_disc)
    all_datasets_ana_disc = sorted(set(e[1] for e in graph_entries + cm_entries) | (set(d for (_, _), cfg in ana_configs.items() for kf, cols in cfg["by_known"].items() for d, _ in cols) if ana_configs else set()))
    all_datasets_ana = sorted(set(ALL_DATASETS_FIXED) | set(all_datasets_ana_disc))
    all_known_ana = sorted(set(e[2] for e in graph_entries + cm_entries) | (set(kf for (_, _), cfg in ana_configs.items() for kf in cfg["by_known"].keys()) if ana_configs else set()))
    model_opt_ana = sorted(set((e[3], e[4]) for e in graph_entries + cm_entries) | (set(ana_configs.keys()) if ana_configs else set()))
    if not model_opt_ana:
        model_opt_ana = [("—", "—")]
    all_models_ana = sorted(set(ALL_MODELS_FIXED) | set(m for (m, _) in model_opt_ana if m != "—"))
    all_opts_ana = sorted(set(ALL_OPTS_FIXED) | set(o for (_, o) in model_opt_ana if o != "—"))
    all_epochs_ana = sorted(
        set(e[5] for e in graph_entries + cm_entries)
        | (set(_unpack_result_cfg_key(k)[2] for k in ana_data.keys() if _unpack_result_cfg_key(k)[2] is not None) if ana_data else set())
    )
    all_bs_ana = sorted(set(_unpack_result_cfg_key(k)[3] for k in ana_data.keys() if _unpack_result_cfg_key(k)[3] is not None))
    all_lr_ana = sorted(set(_unpack_result_cfg_key(k)[4] for k in ana_data.keys() if _unpack_result_cfg_key(k)[4] is not None))

    # Selections from sidebar (config only; no metric selection)
    _method_sel = [m for m in all_methods_ana if st.session_state.get(f"res_method_{m}", True)]
    _dataset_sel = [d for d in all_datasets_ana if st.session_state.get(f"res_dataset_{d}", True)]
    _known_sel = [k for k in all_known_ana if st.session_state.get(f"res_known_{k}", True)]
    _model_sel = [m for m in all_models_ana if st.session_state.get(f"res_model_{m}", True)]
    _opt_sel = [o for o in all_opts_ana if st.session_state.get(f"res_opt_{o}", True)]
    _bs_sel = [b for b in all_bs_ana if st.session_state.get(f"res_bs_{b}", True)] if all_bs_ana else []
    _lr_sel = [lr for lr in all_lr_ana if st.session_state.get(f"res_lr_{lr}", True)] if all_lr_ana else []
    _model_opt_sel = [(m, o) for (m, o) in model_opt_ana if (m, o) != ("—", "—") and m in _model_sel and o in _opt_sel]
    _epoch_sel = st.session_state.get("res_epochs") or all_epochs_ana

    def _render_metric_tables(metric_key, metric_title, lower_is_better=False):
        """Render tables for a single metric. If lower_is_better (e.g. FPR95), bold minimum per column."""
        st.caption("Use the **sidebar** to pick Method, Dataset, Known set, Model, Optimizer, Epochs.")
        if not ana_data or not ana_configs or not _model_opt_sel:
            st.caption("No data or select at least one Model and Optimizer in the **sidebar**.")
            return
        style_fn = _style_bold_min if lower_is_better else _style_bold_max
        for (model_ana, optimizer_ana) in _model_opt_sel:
            if (model_ana, optimizer_ana) not in ana_configs:
                continue
            methods_list = [m for m in ana_configs[(model_ana, optimizer_ana)]["methods"] if _method_matches_selection(m, _method_sel, current_ws_ana)]
            by_known = ana_configs[(model_ana, optimizer_ana)]["by_known"]
            st.markdown(f"### {metric_title}")
            for known_folder in _known_sel:
                if known_folder not in by_known:
                    continue
                columns_order = [(d, e) for d, e in by_known[known_folder] if d in _dataset_sel and e in _epoch_sel]
                if not columns_order:
                    continue
                data_config_per_known = {}
                for cfg_key, key_metrics in ana_data.items():
                    m, o, epochs, batch_size, cd_lr = _unpack_result_cfg_key(cfg_key)
                    if (m, o) != (model_ana, optimizer_ana):
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    for (method, dataset, kf), metrics in key_metrics.items():
                        if kf != known_folder or (not _method_matches_selection(method, _method_sel, current_ws_ana)) or (dataset, epochs) not in columns_order:
                            continue
                        key = (method, dataset, epochs)
                        if key not in data_config_per_known:
                            data_config_per_known[key] = {}
                        data_config_per_known[key].update(metrics)
                methods_order = sorted(methods_list, key=rr._method_sort_key)
                rows = []
                for method in methods_order:
                    row = {"Method": _display_method(method, current_ws_ana)}
                    for (d, e) in columns_order:
                        vals = data_config_per_known.get((method, d, e), {}).get(metric_key, [])
                        mean, std = rr.aggregate_seeds(vals)
                        row[f"{d} ({e})"] = f"{mean:.2f} ± {std:.2f}" if (mean is not None and std and std > 0) else (f"{mean:.2f}" if mean is not None else "—")
                    rows.append(row)
                if rows:
                    df_ana = pd.DataFrame(rows)
                    st.caption(f"Known: {rr._known_folder_to_title(known_folder)}")
                    st.dataframe(style_fn(df_ana), use_container_width=True, hide_index=True)

    with tab_metrics:
        sub_auroc, sub_aupr_in, sub_aupr_out, sub_fpr95, sub_closed, sub_oscr, sub_unk = st.tabs(["AUROC", "AUPR-in", "AUPR-out", "FPR95", "Closed-set acc", "OSCR", "Unknown acc"])
        with sub_auroc:
            _render_metric_tables("auroc", "AUROC")
        with sub_aupr_in:
            _render_metric_tables("aupr_in", "AUPR-in (known as positive, [0,1])")
        with sub_aupr_out:
            _render_metric_tables("aupr_out", "AUPR-out (unknown as positive, [0,1])")
        with sub_fpr95:
            _render_metric_tables("fpr95", "FPR95 (lower is better, [0,1])", lower_is_better=True)
        with sub_closed:
            _render_metric_tables("known_accuracy", "Known accuracy (%)")
        with sub_oscr:
            _render_metric_tables("oscr", "OSCR")
        with sub_unk:
            st.caption("Unknown accuracy (rejection rate). Sub-tabs: BLS / EVT (all types) and Unknown head (k+1/kk).")
            if not ana_data or not ana_configs or not _model_opt_sel:
                st.caption("No data or select at least one Model and Optimizer in the **sidebar**.")
            else:
                sub_bls, sub_evt, sub_head = st.tabs(["BLS", "EVT", "Unknown head"])
                # Helper to render tables for one unknown metric. method_filter(m) = True to include method (e.g. only k+1/kk for Unknown head).
                def _render_unknown_metric_tables(metric_key, caption_suffix, method_filter=None):
                    for (model_ana, optimizer_ana) in _model_opt_sel:
                        if (model_ana, optimizer_ana) not in ana_configs:
                            continue
                        st.markdown(f"#### {model_ana} / {optimizer_ana}")
                        methods_list = [m for m in ana_configs[(model_ana, optimizer_ana)]["methods"] if _method_matches_selection(m, _method_sel, current_ws_ana)]
                        if method_filter is not None:
                            methods_list = [m for m in methods_list if method_filter(m)]
                        if not methods_list:
                            continue
                        by_known = ana_configs[(model_ana, optimizer_ana)]["by_known"]
                        for known_folder in _known_sel:
                            if known_folder not in by_known:
                                continue
                            columns_order = [(d, e) for d, e in by_known[known_folder] if d in _dataset_sel and e in _epoch_sel]
                            if not columns_order:
                                continue
                            data_config_per_known = {}
                            for cfg_key, key_metrics in ana_data.items():
                                m, o, epochs, batch_size, cd_lr = _unpack_result_cfg_key(cfg_key)
                                if (m, o) != (model_ana, optimizer_ana):
                                    continue
                                if _bs_sel and batch_size not in _bs_sel:
                                    continue
                                if _lr_sel and cd_lr not in _lr_sel:
                                    continue
                                for (method, dataset, kf), metrics in key_metrics.items():
                                    if kf != known_folder or method not in _method_sel or (dataset, epochs) not in columns_order:
                                        continue
                                    key = (method, dataset, epochs)
                                    if key not in data_config_per_known:
                                        data_config_per_known[key] = {}
                                    data_config_per_known[key].update(metrics)
                            methods_order = sorted(methods_list, key=rr._method_sort_key)
                            rows = []
                            for method in methods_order:
                                row = {"Method": method}
                                for (d, e) in columns_order:
                                    vals = data_config_per_known.get((method, d, e), {}).get(metric_key, [])
                                    mean, std = rr.aggregate_seeds(vals)
                                    row[f"{d} ({e})"] = f"{mean:.2f} ± {std:.2f}" if (mean is not None and std and std > 0) else (f"{mean:.2f}" if mean is not None else "—")
                                rows.append(row)
                            if rows:
                                df_ana = pd.DataFrame(rows)
                                st.caption(f"Known: {rr._known_folder_to_title(known_folder)} {caption_suffix}")
                                st.dataframe(_style_bold_max(df_ana), use_container_width=True, hide_index=True)

                with sub_bls:
                    st.caption("BLS (Boundary Logit Score) — computed for all integration types.")
                    _render_unknown_metric_tables("unknown_accuracy_bls", "(BLS)")
                with sub_evt:
                    st.caption("EVT (Extreme Value Theory) — computed for all integration types.")
                    _render_unknown_metric_tables("unknown_accuracy_evt", "(EVT)")
                with sub_head:
                    st.caption("Unknown head — from model (k+1/kk only). k/contrastive are not shown in this tab.")
                    _render_unknown_metric_tables("unknown_accuracy", "(unknown head)", method_filter=lambda m: m.endswith("_kplus1") or m.endswith("_kk"))

    with tab_graphs:
        sub_loss, sub_val, sub_trend, sub_cm = st.tabs(["Loss", "Validation", "Result trend", "Confusion matrix"])
        loss_display = st.radio("Display", options=["Custom graphs (JSON)", "PNG image"], key="ana_loss_display", horizontal=True)
        use_loss_json = loss_display == "Custom graphs (JSON)"
        filtered = [e for e in graph_entries if e[0] in _method_sel and e[1] in _dataset_sel and e[2] in _known_sel and (e[3], e[4]) in _model_opt_sel and e[5] in _epoch_sel]
        filtered = [e for e in filtered if (e[7] if use_loss_json else e[8]) is not None]
        with sub_loss:
            st.caption("Train loss. Use **sidebar** filters. Toggle display above.")
            if not filtered:
                st.info("No loss graphs found for the selected filters and display type.")
            else:
                for entry in sorted(filtered, key=lambda x: (x[0], x[1], x[2], x[5], x[6])):
                    method, dataset, known, model, optimizer, epochs, seed, json_path, png_path = entry
                    path = json_path if use_loss_json else png_path
                    st.markdown(f"**{method}** | {dataset} | {known} | {model}/{optimizer} | epochs_{epochs} | seed {seed}")
                    if use_loss_json:
                        figs = _plot_loss_and_scores_from_json(path)
                        if figs and len(figs) >= 1:
                            st.plotly_chart(figs[0], use_container_width=True)
                        elif figs:
                            st.caption("No loss figure in JSON.")
                        else:
                            st.caption("Could not load or parse JSON.")
                    else:
                        try:
                            st.image(path, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")
        with sub_val:
            st.caption("Validation curves (known/unknown acc, BLS, EVT, AUROC). Use **sidebar** filters. Toggle display above.")
            if not filtered:
                st.info("No validation graph data for the selected filters and display type.")
            else:
                for entry in sorted(filtered, key=lambda x: (x[0], x[1], x[2], x[5], x[6])):
                    method, dataset, known, model, optimizer, epochs, seed, json_path, png_path = entry
                    path = json_path if use_loss_json else png_path
                    st.markdown(f"**{method}** | {dataset} | {known} | {model}/{optimizer} | epochs_{epochs} | seed {seed}")
                    if use_loss_json:
                        figs = _plot_loss_and_scores_from_json(path)
                        if figs and len(figs) >= 2:
                            st.plotly_chart(figs[1], use_container_width=True)
                        elif figs and len(figs) == 1:
                            st.caption("No validation figure in JSON.")
                        else:
                            st.caption("Could not load or parse JSON.")
                    else:
                        try:
                            st.image(path, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")
        with sub_trend:
            st.caption("Results trend uses **sidebar** filters. One curve per (method, dataset). X = number of known classes, Y = metric.")
            if not ana_data or not ana_configs or go is None:
                st.caption("No data or Plotly not available.")
            elif not _model_opt_sel or not _epoch_sel:
                st.caption("Select at least one Model, Optimizer, and Epochs in the **sidebar**.")
            else:
                model_trend, opt_trend = _model_opt_sel[0]
                ep_trend = _epoch_sel[0] if _epoch_sel else None
                key_trend = (model_trend, opt_trend, ep_trend) if ep_trend is not None else None
                if key_trend and key_trend in ana_data:
                    key_metrics = ana_data[key_trend]
                    acc_points = defaultdict(list)
                    auroc_points = defaultdict(list)
                    for (method, dataset, known_folder), metrics in key_metrics.items():
                        if method not in _method_sel or dataset not in _dataset_sel or known_folder not in _known_sel:
                            continue
                        n_known = _n_known_from_folder(known_folder)
                        vals_acc = metrics.get("known_accuracy", [])
                        vals_auroc = metrics.get("auroc", [])
                        mean_acc, _ = rr.aggregate_seeds(vals_acc) if rr else (None, None)
                        mean_auroc, _ = rr.aggregate_seeds(vals_auroc) if rr else (None, None)
                        if mean_acc is not None:
                            acc_points[(method, dataset)].append((n_known, mean_acc))
                        if mean_auroc is not None:
                            auroc_points[(method, dataset)].append((n_known, mean_auroc))
                    colors = ["#4a9eff", "#2ecc71", "#e74c3c", "#9b59b6", "#1abc9c", "#f39c12", "#e91e63", "#00bcd4"]
                    fig_acc = go.Figure()
                    fig_auroc = go.Figure()
                    for idx, (method, dataset) in enumerate(sorted(acc_points.keys(), key=lambda x: (x[0], x[1]))):
                        pts = sorted(acc_points[(method, dataset)], key=lambda p: p[0])
                        if pts:
                            fig_acc.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=f"{method} | {dataset}", line=dict(color=colors[idx % len(colors)])))
                        pts_auroc = sorted(auroc_points.get((method, dataset), []), key=lambda p: p[0])
                        if pts_auroc:
                            fig_auroc.add_trace(go.Scatter(x=[p[0] for p in pts_auroc], y=[p[1] for p in pts_auroc], mode="lines+markers", name=f"{method} | {dataset}", line=dict(color=colors[idx % len(colors)])))
                    fig_acc.update_layout(title="Known accuracy (%) vs number of known classes", xaxis_title="Number of known classes", yaxis_title="Known accuracy (%)", template="plotly_dark", height=420, margin=dict(t=50, b=50))
                    fig_auroc.update_layout(title="AUROC vs number of known classes", xaxis_title="Number of known classes", yaxis_title="AUROC", template="plotly_dark", height=420, margin=dict(t=50, b=50))
                    if fig_acc.data:
                        st.plotly_chart(fig_acc, use_container_width=True)
                    else:
                        st.caption("No known-accuracy points for selected sidebar filters.")
                    if fig_auroc.data:
                        st.plotly_chart(fig_auroc, use_container_width=True)
                    else:
                        st.caption("No AUROC points for selected sidebar filters.")
                    st.caption(f"Trend for **{model_trend} / {opt_trend}** at **epochs_{ep_trend}**. Change Model, Optimizer, or Epochs in the sidebar to see others.")
                else:
                    st.caption("No data for the first selected Model, Optimizer, and Epoch. Adjust **sidebar** selection.")
        with sub_cm:
            st.caption("Confusion matrices use **sidebar** filters. Toggle display format below.")
            cm_display = st.radio("Display", options=["Custom heatmap (JSON)", "PNG image"], key="ana_cm_display", horizontal=True)
            use_cm_json = cm_display == "Custom heatmap (JSON)"
            filtered_cm = [e for e in cm_entries if e[0] in _method_sel and e[1] in _dataset_sel and e[2] in _known_sel and (e[3], e[4]) in _model_opt_sel and e[5] in _epoch_sel]
            filtered_cm = [e for e in filtered_cm if (e[7] if use_cm_json else e[8]) is not None]
            if not filtered_cm:
                st.info("No confusion matrices found for the selected filters and display type.")
            else:
                for entry in sorted(filtered_cm, key=lambda x: (x[0], x[1], x[2], x[5], x[6])):
                    method, dataset, known, model, optimizer, epochs, seed, json_path, png_path = entry
                    path = json_path if use_cm_json else png_path
                    st.markdown(f"**{method}** | {dataset} | {known} | {model}/{optimizer} | epochs_{epochs} | seed {seed}")
                    if use_cm_json:
                        fig = _plot_confusion_matrix_from_json(path)
                        if fig is not None:
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.caption("Could not load or parse confusion matrix JSON.")
                    else:
                        try:
                            st.image(path, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")

    with tab_stats:
        if current_ws_ana == "hp_ablation":
            metric_labels = {
                "known_accuracy": "Known accuracy",
                "auroc": "AUROC",
                "aupr_in": "AUPR-in",
                "aupr_out": "AUPR-out",
                "unknown_accuracy": "Unknown accuracy",
                "oscr": "OSCR",
                "fpr95": "FPR95",
            }
            runs_df = _build_long_runs_df(
                result_path=result_path,
                method_sel=_method_sel,
                dataset_sel=_dataset_sel,
                known_sel=_known_sel,
                model_opt_sel=_model_opt_sel,
                epoch_sel=_epoch_sel,
                batch_sel=_bs_sel,
                lr_sel=_lr_sel,
                workspace_key=current_ws_ana,
            )
            sub_insights, sub_sig = st.tabs(["Insights", "Factorial ANOVA"])
            with sub_insights:
                st.caption("Insights are generated deterministically from the currently loaded run-level results and sidebar filters.")
                metric_key_insights = st.selectbox(
                    "Metric for insights",
                    options=list(metric_labels.keys()),
                    format_func=lambda m: metric_labels[m],
                    key="stats_hp_insights_metric",
                )
                if runs_df.empty:
                    st.caption("No run-level rows available under current filters.")
                else:
                    dfm = runs_df[runs_df["metric"] == metric_key_insights].copy()
                    if dfm.empty:
                        st.caption("No rows for the selected metric.")
                    else:
                        fixed_factors = ["dataset", "method", "known_split", "known_count"]
                        if "seed" in dfm.columns and dfm["seed"].nunique() > 1:
                            fixed_factors.append("seed")
                        anova_focus_df, _, _, _ = _extract_hp_anova_table(
                            dfm,
                            focus_factors=["cd_lr", "model", "optimizer", "batch_size"],
                            fixed_factors=fixed_factors,
                        )
                        insight_lines, best_lr_df, anova_summary_df = _build_hp_insights(
                            dfm,
                            metric_key_insights,
                            anova_focus_df=anova_focus_df,
                        )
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
                            best_lr_view["Best LR"] = best_lr_view["Best LR"].map(_format_lr_value)
                            st.dataframe(best_lr_view, width="stretch", hide_index=True)

                        if not anova_summary_df.empty:
                            st.markdown("#### Most influential HP terms")
                            st.dataframe(
                                _style_pvals(
                                    anova_summary_df.rename(
                                        columns={
                                            "factor_label": "Factor",
                                            "p_value": "p-value",
                                            "F_stat": "F-statistic",
                                            "df_num": "df_num",
                                            "df_den": "df_den",
                                            "eta_sq": "eta_sq",
                                            "omega_sq": "omega_sq",
                                        }
                                    ),
                                    p_col="p-value",
                                ),
                                width="stretch",
                                hide_index=True,
                            )
            with sub_sig:
                st.caption("Factorial ANOVA for HP ablation. Rows shown are the HP factors and their interactions with fixed variables under the current filters.")
                if runs_df.empty:
                    st.caption("No run-level rows available for ANOVA under current filters.")
                else:
                    metric_key = st.selectbox(
                        "Metric for HP ANOVA",
                        options=list(metric_labels.keys()),
                        format_func=lambda m: metric_labels[m],
                        key="stats_hp_anova_metric",
                    )
                    dfm = runs_df[runs_df["metric"] == metric_key].copy()
                    fixed_factors = ["dataset", "method", "known_split", "known_count"]
                    if "seed" in dfm.columns and dfm["seed"].nunique() > 1:
                        fixed_factors.append("seed")
                    anova_focus_df, formula, robust_used, err = _extract_hp_anova_table(
                        dfm,
                        focus_factors=["cd_lr", "model", "optimizer", "batch_size"],
                        fixed_factors=fixed_factors,
                    )
                    if err:
                        st.caption(err)
                    else:
                        st.code(formula, language="text")
                        st.caption(
                            "ANOVA computed with HC3 robust covariance fallback."
                            if robust_used else
                            "ANOVA computed with Type-II sums of squares."
                        )
                        anova_view = anova_focus_df[["factor_label", "p_value", "F_stat", "df_num", "df_den", "eta_sq", "omega_sq"]].rename(
                            columns={
                                "factor_label": "Factor",
                                "p_value": "p-value",
                                "F_stat": "F-statistic",
                                "df_num": "df_num",
                                "df_den": "df_den",
                                "eta_sq": "eta_sq",
                                "omega_sq": "omega_sq",
                            }
                        )
                        st.dataframe(_style_pvals(anova_view, p_col="p-value"), width="stretch", hide_index=True)
            st.stop()

        sub_insights, sub_sig = st.tabs(["Insights", "Factorial ANOVA"])
        with sub_insights:
            st.caption("Statistics use **sidebar** filters (Method, Dataset, Known set, Model, Optimizer).")
            if not ana_data or not ana_configs:
                st.caption("No data.")
            else:
                rows_flat = []
                for cfg_key, key_metrics in ana_data.items():
                    model, optimizer, epochs, batch_size, cd_lr = _unpack_result_cfg_key(cfg_key)
                    if (model, optimizer) not in _model_opt_sel:
                        continue
                    if _bs_sel and batch_size not in _bs_sel:
                        continue
                    if _lr_sel and cd_lr not in _lr_sel:
                        continue
                    for (method, dataset, known_folder), metrics in key_metrics.items():
                        if method not in _method_sel or dataset not in _dataset_sel or known_folder not in _known_sel:
                            continue
                        for metric in ["known_accuracy", "auroc", "aupr_in", "aupr_out", "unknown_accuracy", "oscr", "fpr95"]:
                            vals = metrics.get(metric, [])
                            if not vals:
                                continue
                            mean, std = rr.aggregate_seeds(vals)
                            if mean is None:
                                continue
                            rows_flat.append({"method": method, "dataset": dataset, "known": known_folder, "model": model, "optimizer": optimizer, "epochs": epochs, "metric": metric, "mean": mean, "std": std})
                if not rows_flat:
                    st.caption("No metric values for selected filters.")
                else:
                    df_s = pd.DataFrame(rows_flat)
                    group_cols = ["dataset", "known", "metric", "model", "optimizer", "epochs"]
                    grp_no_metric = [c for c in group_cols if c != "metric"]
                    # For most metrics higher is better; for fpr95 lower is better
                    lower_better_metrics = {"fpr95"}
                    best_parts = []
                    for metric in df_s["metric"].unique():
                        df_m = df_s[df_s["metric"] == metric]
                        if len(df_m) == 0:
                            continue
                        if metric in lower_better_metrics:
                            best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmin()]
                        else:
                            best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmax()]
                        best_parts.append(best_m)
                    best_per_group = pd.concat(best_parts, ignore_index=False) if best_parts else pd.DataFrame()
                    wins_total = best_per_group["method"].value_counts() if len(best_per_group) else pd.Series(dtype=int)
                    n_comparisons = len(best_per_group)
                    methods_in_comparison = sorted(_method_sel, key=rr._method_sort_key if rr and hasattr(rr, "_method_sort_key") else str)
                    def _wins_for_metric(metric_name, lower_is_better=False):
                        df_m = df_s[df_s["metric"] == metric_name]
                        if len(df_m) == 0:
                            return pd.Series(dtype=int)
                        if lower_is_better:
                            best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmin()]
                        else:
                            best_m = df_m.loc[df_m.groupby(grp_no_metric)["mean"].idxmax()]
                        return best_m["method"].value_counts()
                    wins_acc = _wins_for_metric("known_accuracy")
                    wins_auroc = _wins_for_metric("auroc")
                    wins_aupr_in = _wins_for_metric("aupr_in")
                    wins_aupr_out = _wins_for_metric("aupr_out")
                    wins_unknown = _wins_for_metric("unknown_accuracy")
                    wins_oscr = _wins_for_metric("oscr")
                    wins_fpr95 = _wins_for_metric("fpr95", lower_is_better=True)
                    st.caption("Compared over: " + ", ".join(_method_sel) + " | Datasets: " + ", ".join(_dataset_sel) + f" — {n_comparisons} comparisons (sidebar filters).")
                    if not methods_in_comparison:
                        st.caption("Select at least one method to compare.")
                    else:
                        stats_table = pd.DataFrame({
                            "Method": methods_in_comparison,
                            "Total wins": [int(wins_total.get(m, 0)) for m in methods_in_comparison],
                            "Wins (known acc)": [int(wins_acc.get(m, 0)) for m in methods_in_comparison],
                            "Wins (AUROC)": [int(wins_auroc.get(m, 0)) for m in methods_in_comparison],
                            "Wins (AUPR-in)": [int(wins_aupr_in.get(m, 0)) for m in methods_in_comparison],
                            "Wins (AUPR-out)": [int(wins_aupr_out.get(m, 0)) for m in methods_in_comparison],
                            "Wins (unknown acc)": [int(wins_unknown.get(m, 0)) for m in methods_in_comparison],
                            "Wins (OSCR)": [int(wins_oscr.get(m, 0)) for m in methods_in_comparison],
                            "Wins (FPR95)": [int(wins_fpr95.get(m, 0)) for m in methods_in_comparison],
                        })
                        stats_table["Win rate (%)"] = (100.0 * stats_table["Total wins"] / n_comparisons).round(1)
                        st.dataframe(_style_bold_max(stats_table), width="stretch", hide_index=True)

        with sub_sig:
            st.caption("Factorial ANOVA (statsmodels). Use **sidebar** filters.")
            st.markdown("#### Factorial ANOVA (statsmodels)")
            if smf is None or anova_lm is None:
                st.caption("statsmodels is not installed in this environment, so ANOVA significance is unavailable.")
            else:
                runs_df = _build_long_runs_df(
                    result_path=result_path,
                    method_sel=_method_sel,
                    dataset_sel=_dataset_sel,
                    known_sel=_known_sel,
                    model_opt_sel=_model_opt_sel,
                    epoch_sel=_epoch_sel,
                )
                if runs_df.empty:
                    st.caption("No run-level rows available for ANOVA under current filters.")
                else:
                    metric_labels = {
                        "known_accuracy": "Known accuracy",
                        "auroc": "AUROC",
                        "aupr_in": "AUPR-in",
                        "aupr_out": "AUPR-out",
                        "unknown_accuracy": "Unknown accuracy",
                        "oscr": "OSCR",
                        "fpr95": "FPR95",
                    }
                    metric_key = st.selectbox(
                        "Metric for ANOVA",
                        options=list(metric_labels.keys()),
                        format_func=lambda m: metric_labels[m],
                        key="stats_anova_metric",
                    )
                    dfm = runs_df[runs_df["metric"] == metric_key].copy()
                    if dfm["method"].nunique() < 2 or len(dfm) < 8:
                        st.caption("Need at least 2 methods and enough runs for ANOVA.")
                    else:
                        base_factors = ["method", "dataset", "model", "optimizer", "seed", "known", "epochs"]
                        main_terms = [f"C({f})" for f in base_factors if f in dfm.columns and dfm[f].nunique() > 1]
                        if "C(method)" not in main_terms:
                            st.caption("Method has only one level under current filters; significance test for method is not possible.")
                        else:
                            interaction_terms = []
                            for f in ["dataset", "model", "optimizer", "seed", "known", "epochs"]:
                                if _valid_method_interaction(dfm, f):
                                    interaction_terms.append(f"C(method):C({f})")
                            formula_terms = main_terms + interaction_terms
                            formula = "score ~ " + " + ".join(formula_terms)
                            st.code(formula, language="text")
                            model_ols = smf.ols(formula, data=dfm).fit()
                            try:
                                anova_df = anova_lm(model_ols, typ=2)
                                robust_used = False
                            except Exception:
                                anova_df = anova_lm(model_ols, typ=2, robust="hc3")
                                robust_used = True

                            anova_df = anova_df.reset_index().rename(columns={"index": "factor"})
                            # Partial eta squared for effect size.
                            if "sum_sq" in anova_df.columns:
                                resid_row = anova_df[anova_df["factor"].str.lower() == "residual"]
                                resid_ss = float(resid_row["sum_sq"].iloc[0]) if len(resid_row) else np.nan
                                if np.isfinite(resid_ss):
                                    anova_df["partial_eta_sq"] = anova_df["sum_sq"] / (anova_df["sum_sq"] + resid_ss)
                                    anova_df["partial_eta_sq"] = anova_df["partial_eta_sq"].round(4)

                            if robust_used:
                                st.caption("ANOVA computed with HC3 robust covariance fallback.")
                            else:
                                st.caption("ANOVA computed with Type-II sums of squares.")

                            show_cols = [c for c in ["factor", "sum_sq", "df", "F", "PR(>F)", "partial_eta_sq"] if c in anova_df.columns]
                            st.dataframe(_style_pvals(anova_df[show_cols], p_col="PR(>F)"), width="stretch", hide_index=True)

                            # Assumptions diagnostics (informative).
                            st.markdown("**Assumption checks**")
                            resid = model_ols.resid
                            c1, c2 = st.columns(2)
                            with c1:
                                if shapiro is not None and len(resid) >= 3:
                                    sample = resid
                                    if len(sample) > 5000:
                                        sample = sample.sample(5000, random_state=42)
                                    try:
                                        w, p_sh = shapiro(sample)
                                        st.write(f"Shapiro-Wilk p-value: `{p_sh:.4g}`")
                                    except Exception:
                                        st.write("Shapiro-Wilk: unavailable.")
                                else:
                                    st.write("Shapiro-Wilk: scipy unavailable.")
                            with c2:
                                if levene is not None and dfm["method"].nunique() > 1:
                                    groups = [g["score"].values for _, g in dfm.groupby("method") if len(g) >= 2]
                                    if len(groups) >= 2:
                                        try:
                                            _, p_lv = levene(*groups)
                                            st.write(f"Levene p-value: `{p_lv:.4g}`")
                                        except Exception:
                                            st.write("Levene: unavailable.")
                                    else:
                                        st.write("Levene: insufficient group sizes.")
                                else:
                                    st.write("Levene: scipy unavailable.")

                            # Tukey post-hoc when method is significant.
                            method_row = anova_df[anova_df["factor"] == "C(method)"]
                            p_method = float(method_row["PR(>F)"].iloc[0]) if len(method_row) and "PR(>F)" in method_row.columns else np.nan
                            if np.isfinite(p_method) and p_method < 0.05 and pairwise_tukeyhsd is not None:
                                st.markdown("**Post-hoc (Tukey HSD) for method**")
                                try:
                                    tuk = pairwise_tukeyhsd(endog=dfm["score"].values, groups=dfm["method"].values, alpha=0.05)
                                    tuk_rows = tuk.summary().data
                                    tuk_df = pd.DataFrame(tuk_rows[1:], columns=tuk_rows[0])
                                    if "p-adj" in tuk_df.columns:
                                        tuk_df["p-adj"] = pd.to_numeric(tuk_df["p-adj"], errors="coerce")
                                        st.dataframe(_style_pvals(tuk_df, p_col="p-adj"), width="stretch", hide_index=True)
                                    else:
                                        st.dataframe(tuk_df, width="stretch", hide_index=True)
                                except Exception as e:
                                    st.caption(f"Tukey post-hoc failed: {e}")
