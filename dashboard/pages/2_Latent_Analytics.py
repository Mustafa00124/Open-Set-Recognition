"""
Latent analytics page: interactively generate and view t-SNE, PCA, or UMAP plots
for a chosen configuration using latent_visualization.py.
"""
import json
import os
import sys
import uuid
import subprocess
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
LATENT_JOBS_DIR = DASHBOARD_DIR / "latent_jobs"
LATENT_ACTIVE_JOB_PATH = LATENT_JOBS_DIR / "active_job.json"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from latent_visualization import list_saved_runs  # reuse discovery logic from latent_visualization.py
except ImportError:
    list_saved_runs = None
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


st.set_page_config(
    page_title="Latent Analytics — OSR Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _parse_known_from_folder(known_folder: str) -> str:
    """
    Known_0_1_2_3_4 -> '0,1,2,3,4'
    """
    leaf = str(known_folder).replace("\\", "/").split("/")[-1]
    if not leaf.startswith("Known_"):
        return leaf
    parts = leaf[len("Known_") :].split("_")
    return ",".join(p for p in parts if p != "")


def _known_folder_label(known_folder: str) -> str:
    parts = str(known_folder).replace("\\", "/").split("/")
    leaf = parts[-1]
    if leaf.startswith("Known_"):
        leaf = leaf[len("Known_") :].replace("_", ",")
    prefix = " / ".join(p.replace("_", " ") for p in parts[:-1])
    return f"{prefix} / {leaf}" if prefix else leaf


def _load_runs(result_dir: str):
    if list_saved_runs is None:
        return []
    runs = list_saved_runs(result_dir) or []
    return runs


# --- Sidebar: configuration + reduction args ---
with st.sidebar:
    st.markdown("### Latent analytics")
    st.caption("Filters here control which run and reduction settings are used.")

    reduction = st.selectbox(
        "Reduction method",
        ["tsne", "pca", "umap"],
        index=0,
        help="t-SNE: non-linear, slower. PCA: fast linear. UMAP: non-linear, requires umap-learn.",
    )

    # Result root (share state with Results Analytic page for consistency)
    if "res_result_dir" not in st.session_state:
        st.session_state["res_result_dir"] = "results/main_experiments"
    st.session_state["res_result_dir"] = normalize_result_dir(st.session_state["res_result_dir"])
    result_dir = st.session_state["res_result_dir"]

    ws_keys = list(WORKSPACE_CONFIGS.keys())
    current_ws = workspace_for_result_dir(result_dir)
    current_ws = current_ws if current_ws in ws_keys else ws_keys[0]
    st.caption("Results workspace")
    ws_cols = st.columns(len(ws_keys))
    for i, ws_key in enumerate(ws_keys):
        label = WORKSPACE_CONFIGS[ws_key]["label"]
        btn_label = f"✓ {label}" if ws_key == current_ws else label
        if ws_cols[i].button(btn_label, key=f"tsne_ws_btn_{ws_key}", type="primary" if ws_key == current_ws else "secondary"):
            if ws_key != current_ws:
                st.session_state["res_result_dir"] = WORKSPACE_CONFIGS[ws_key]["result_dir"]
                st.rerun()

    runs = _load_runs(result_dir)
    if not runs:
        st.caption("No saved model_weights found in this result directory.")
        st.stop()

    # runs: (path_method, dataset, known_folder, model, optimizer, epochs, seeds)
    methods = sorted(set(r[0] for r in runs))
    method = st.selectbox("Method (folder)", methods, index=0)

    runs_m = [r for r in runs if r[0] == method]
    datasets = sorted(set(r[1] for r in runs_m))
    dataset = st.selectbox("Dataset", datasets, index=0)

    runs_md = [r for r in runs_m if r[1] == dataset]
    known_folders = sorted(set(r[2] for r in runs_md))
    known_folder = st.selectbox(
        "Known set",
        known_folders,
        index=0,
        format_func=_known_folder_label,
    )

    runs_mdk = [r for r in runs_md if r[2] == known_folder]
    models = sorted(set(r[3] for r in runs_mdk))
    model = st.selectbox("Model", models, index=0)

    runs_mdkm = [r for r in runs_mdk if r[3] == model]
    opts = sorted(set(r[4] for r in runs_mdkm))
    optimizer = st.selectbox("Optimizer", opts, index=0)

    runs_all = [r for r in runs_mdkm if r[4] == optimizer]
    epochs_list = sorted(set(r[5] for r in runs_all))
    epochs = st.selectbox("Epochs", epochs_list, index=0)

    # Seeds for this exact configuration
    seeds = []
    for r in runs_all:
        if r[5] == epochs:
            seeds.extend(r[6])
    seeds = sorted(set(seeds)) or [0]
    init_seed = st.selectbox("Seed", seeds, index=0)

    st.divider()
    st.markdown("**Samples per class**")
    mode = st.radio(
        "Limit type",
        ["Exact number", "Percentage"],
        horizontal=True,
        key="tsne_limit_mode",
    )
    max_per_class = None
    max_per_class_pct = None
    if mode == "Exact number":
        max_per_class = st.slider("Max samples per (type, class)", 1, 100, 10, 1)
    else:
        max_per_class_pct = st.slider(
            "Fraction per (type, class)", 0.05, 1.0, 0.2, 0.05
        )

    st.divider()
    st.markdown("**Synthetic negatives**")
    st.caption("Synthetic negatives are always included in embeddings JSON; visibility is controlled in Display filters.")
    synth_method = st.selectbox(
        "Synthetic neg method",
        [
            "n_cp",
            "n_sh_2",
            "n_ra_2",
            "n_f",
            "n_fup",
            "n_cp_f",
            "n_sh_fup_2",
        ],
        index=2,
        help="Short negative method string, same style as training.",
    )
    include_batches = st.slider(
        "Train batches used to generate synthetic negatives",
        1,
        10,
        3,
    )
    grid_size = 2
    grid_size = st.slider("Grid size (for shuffle-based methods)", 2, 8, 2, 1)
    st.caption("Changing synthetic settings requires recompute.")

    st.divider()
    st.markdown("**t-SNE settings** (only when reduction = tsne)")
    perplexity = st.slider("Perplexity", 5.0, 50.0, 30.0, 1.0)
    n_iter = st.slider("Iterations", 250, 2000, 1000, 250)
    force_recompute_embeddings = st.checkbox(
        "Force recompute embeddings JSON",
        value=False,
        help="If off, existing embeddings_<reduction>.json is reused and only PNGs are remade for the current sample limit.",
    )


st.title("Latent analytics (t-SNE / PCA / UMAP)")
st.caption(
    "Select a configuration and reduction method in the sidebar. Cached plots are loaded from the latent_visualization/ folder "
    "(e.g. penultimate_tsne.png, logits_pca.png); you can recompute with the current settings."
)


def _utc_now():
    return datetime.utcnow().isoformat() + "Z"


def _write_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _load_active_job():
    if not LATENT_ACTIVE_JOB_PATH.is_file():
        return None
    try:
        with open(LATENT_ACTIVE_JOB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return None
    except Exception:
        return None


def _set_active_job(job: dict):
    _write_json_atomic(LATENT_ACTIVE_JOB_PATH, job)


def _clear_active_job(job_id: str):
    current = _load_active_job()
    if not isinstance(current, dict):
        return
    if current.get("job_id") == job_id:
        try:
            LATENT_ACTIVE_JOB_PATH.unlink(missing_ok=True)
        except Exception:
            pass


def _pid_alive(pid):
    try:
        pid = int(pid)
    except Exception:
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _read_text(path_str):
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_file():
        return ""
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _stop_process_tree(pid):
    try:
        pid = int(pid)
    except Exception:
        return False
    if pid <= 0:
        return False
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                check=False,
                capture_output=True,
                text=True,
            )
        else:
            os.kill(pid, 15)
        return True
    except Exception:
        return False


def _resolve_job_pid(job):
    if not isinstance(job, dict):
        return None
    pid = job.get("runner_pid")
    if pid:
        return pid
    status_path = Path(job.get("status_path", ""))
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            pid = status.get("runner_pid")
            if pid:
                job["runner_pid"] = pid
                st.session_state["latent_job"] = job
                _set_active_job(job)
                return pid
        except Exception:
            return None
    return None


def _build_latent_cmd():
    """Build latent_visualization.py command from current sidebar selection."""
    known_classes_str = _parse_known_from_folder(known_folder)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "latent_visualization.py"),
        "--reduction",
        reduction,
        "--result_dir",
        result_dir,
        "--method",
        method,
        "--dataset",
        dataset,
        "--known_classes",
        known_classes_str,
        "--model",
        model,
        "--optimizer",
        optimizer,
        "--epochs_classifier",
        str(epochs),
        "--init_seed",
        str(init_seed),
        "--tsne_perplexity",
        str(perplexity),
        "--tsne_n_iter",
        str(n_iter),
    ]
    if max_per_class is not None:
        cmd.extend(["--max_per_class", str(max_per_class)])
    if max_per_class_pct is not None:
        cmd.extend(["--max_per_class_pct", str(max_per_class_pct)])
    cmd.extend(
        [
            "--include_synthetic",
            str(include_batches),
            "--synthetic_neg_method",
            synth_method,
            "--grid_size",
            str(grid_size),
        ]
    )
    if force_recompute_embeddings:
        cmd.append("--force_recompute_embeddings")
    return cmd


def _poll_latent_job():
    """Update session state from background job status/log files."""
    job = st.session_state.get("latent_job")
    if not isinstance(job, dict):
        job = _load_active_job()
        if isinstance(job, dict):
            st.session_state["latent_job"] = job
        else:
            return None

    status_path = Path(job.get("status_path", ""))
    log_text = _read_text(job.get("log_path"))
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            status = {}
        status_pid = status.get("runner_pid")
        if status_pid and str(status_pid) != str(job.get("runner_pid")):
            job["runner_pid"] = status_pid
        state = status.get("state", "")
        if state in {"succeeded", "failed", "stopped"}:
            st.session_state["latent_cli_ok"] = state == "succeeded"
            if state == "stopped":
                st.session_state["latent_cli_output"] = (log_text + "\nStopped by user.").strip()
            else:
                st.session_state["latent_cli_output"] = log_text.strip()
            job["state"] = state
            job["running"] = False
            job["returncode"] = status.get("returncode")
            st.session_state["latent_job"] = job
            _clear_active_job(job.get("job_id", ""))
            return job

    pid = job.get("runner_pid")
    if not _pid_alive(pid):
        st.session_state["latent_cli_ok"] = False
        st.session_state["latent_cli_output"] = (log_text + "\nBackground job ended unexpectedly.").strip()
        job["state"] = "failed"
        job["running"] = False
        st.session_state["latent_job"] = job
        _clear_active_job(job.get("job_id", ""))
        return job

    job["running"] = True
    job["state"] = "running"
    st.session_state["latent_job"] = job
    _set_active_job(job)
    return job


def _start_latent_background_job():
    """Launch latent_visualization.py in the background via dashboard/latent_runner.py."""
    LATENT_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = _build_latent_cmd()
    job_id = f"latent_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    spec_path = LATENT_JOBS_DIR / f"{job_id}.spec.json"
    status_path = LATENT_JOBS_DIR / f"{job_id}.status.json"
    log_path = LATENT_JOBS_DIR / f"{job_id}.log"

    spec = {
        "job_id": job_id,
        "started_at": _utc_now(),
        "cmd": cmd,
        "cwd": str(PROJECT_ROOT),
    }
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    runner_cmd = [
        sys.executable,
        str(DASHBOARD_DIR / "latent_runner.py"),
        "--spec",
        str(spec_path),
        "--status",
        str(status_path),
        "--log",
        str(log_path),
    ]

    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    if sys.platform == "win32":
        # Match queue behavior: detached console so Streamlit terminal lifecycle does not kill the job.
        title = f"OSR Latent {job_id[-8:]}"
        subprocess.Popen(
            ["cmd", "/c", "start", title] + runner_cmd,
            cwd=str(DASHBOARD_DIR),
            env=env,
        )
        runner_pid = None
    else:
        proc = subprocess.Popen(
            runner_cmd,
            cwd=str(DASHBOARD_DIR),
            env=env,
            start_new_session=True,
        )
        runner_pid = proc.pid

    job = {
        "job_id": job_id,
        "runner_pid": runner_pid,
        "state": "running",
        "running": True,
        "spec_path": str(spec_path),
        "status_path": str(status_path),
        "log_path": str(log_path),
        "created_at": _utc_now(),
        "selection": {
            "result_dir": result_dir,
            "reduction": reduction,
            "method": method,
            "dataset": dataset,
            "known_folder": known_folder,
            "model": model,
            "optimizer": optimizer,
            "epochs": epochs,
            "seed": init_seed,
        },
    }
    st.session_state["latent_job"] = job
    _set_active_job(job)
    st.session_state["latent_cli_ok"] = None
    st.session_state["latent_cli_output"] = "Background job started in a separate process."
    return True


# Output may live under method or method_kplus1; check both so we show cached plots when script saved under _kplus1
_run_id = f"{model}_{optimizer}_epochs_{epochs}_seed_{init_seed}"
_candidate_bases = [
    PROJECT_ROOT / "latent_visualization" / method / dataset / known_folder / _run_id,
    PROJECT_ROOT / "latent_visualization" / (method + "_kplus1") / dataset / known_folder / _run_id,
]


def _resolved_out_dir():
    for base in _candidate_bases:
        if (
            (base / f"penultimate_{reduction}.png").is_file()
            or (base / f"logits_{reduction}.png").is_file()
            or (base / f"embeddings_{reduction}.json").is_file()
        ):
            return base
    return _candidate_bases[0]


_resolved = _resolved_out_dir()
_pen_path = _resolved / f"penultimate_{reduction}.png"
_logit_path = _resolved / f"logits_{reduction}.png"

st.markdown("### Current selection")
st.code(
    f"result_dir={result_dir}, reduction={reduction}, method={method}, dataset={dataset}, known={known_folder},\\n"
    f"model={model}, optimizer={optimizer}, epochs={epochs}, seed={init_seed}",
    language="text",
)

with st.sidebar:
    st.divider()
    _job = _poll_latent_job()
    _running = isinstance(_job, dict) and _job.get("running", False)
    if _running:
        if st_autorefresh is not None:
            st_autorefresh(interval=2 * 1000, key="latent_job_autorefresh")
        _pid_txt = _job.get("runner_pid")
        if _pid_txt:
            st.caption(f"Background compute running (PID {_pid_txt}). You can navigate other pages.")
        else:
            st.caption("Background compute running in a separate terminal. You can navigate other pages.")
        if st.button("Stop current compute", type="secondary"):
            stopped = _stop_process_tree(_resolve_job_pid(_job))
            _clear_active_job(_job.get("job_id", ""))
            st.session_state["latent_cli_ok"] = False
            if stopped:
                st.session_state["latent_cli_output"] = (
                    _read_text(_job.get("log_path")) + "\nStop requested by user."
                ).strip()
            else:
                st.session_state["latent_cli_output"] = (
                    _read_text(_job.get("log_path")) + "\nFailed to stop process."
                ).strip()
            st.rerun()
    else:
        if st.button("Recompute in background", type="primary"):
            _start_latent_background_job()
            st.rerun()

_cli_ok = st.session_state.get("latent_cli_ok")
_cli_out = st.session_state.get("latent_cli_output", "")
if _cli_ok is True:
    st.success(f"{reduction.upper()} plots saved. Existing embeddings JSON was reused unless force recompute was enabled.")
elif _cli_ok is False:
    st.error("Latent analytics background run failed or was stopped. See output below.")
if _cli_out:
    with st.expander("latent_visualization.py output", expanded=False):
        st.code(_cli_out, language="text")

st.markdown("---")
st.markdown("### Latent metrics")
_metrics_path = _resolved / "metrics.json"
if _metrics_path.is_file():
    try:
        with open(_metrics_path, "r", encoding="utf-8") as f:
            _metrics = json.load(f)
        rows = []
        for name, key in [
            ("Global participation ratio", "global_participation_ratio"),
            ("Global isotropy", "global_isotropy"),
            ("Local participation ratio (k=20)", "local_participation_ratio"),
        ]:
            row = {"Metric": name}
            if "penultimate" in _metrics:
                row["Penultimate"] = _metrics["penultimate"].get(key, "—")
            if "logits" in _metrics:
                row["Logits"] = _metrics["logits"].get(key, "—")
            rows.append(row)
        _metrics_df = pd.DataFrame(rows)
        st.dataframe(_metrics_df, width="stretch", hide_index=True)
    except Exception as e:
        st.caption(f"Could not load metrics: {e}")
else:
    st.caption("No metrics.json yet. Run **Recompute with current settings** to compute and save metrics.")

st.markdown("---")
_emb_path = _resolved / f"embeddings_{reduction}.json"
_emb_data = None
_load_error = None
if _emb_path.is_file():
    try:
        with open(_emb_path, "r", encoding="utf-8") as f:
            _emb_data = json.load(f)
    except Exception as e:
        _load_error = str(e)

with st.sidebar:
    st.divider()
    st.markdown("**Display**")
    plot_mode = st.radio("Plot type", options=["PNG", "Interactive"], key="latent_plot_mode")
    plot_space = st.radio("Space", options=["penultimate", "logits", "both"], horizontal=True, key="latent_space_choice")

    sel_types = []
    sel_known_labels = []
    sel_unknown_labels = []
    max_per = 0
    if plot_mode == "Interactive":
        if _emb_data is None:
            st.caption("Interactive controls will appear after embeddings JSON is available.")
        else:
            points = _emb_data.get("points") or {}
            filter_space = "penultimate" if plot_space == "both" else plot_space
            pts = points.get(filter_space) or []
            if pts:
                df_pts_sidebar = pd.DataFrame(pts)
                all_types = sorted(df_pts_sidebar["type"].unique().tolist())
                if "known" in all_types:
                    sel_types.append("known")
                if "real_neg" in all_types:
                    sel_types.append("real_neg")
                include_synth_vis = "synthetic_neg" in all_types and st.checkbox(
                    "Include synthetic negatives in visualization",
                    value=True,
                    key="latent_include_synth_vis",
                )
                if include_synth_vis:
                    sel_types.append("synthetic_neg")

                col_known, col_unknown = st.columns(2)
                with col_known:
                    known_from_folder = _parse_known_from_folder(known_folder)
                    known_ids = [int(x) for x in known_from_folder.split(",") if x.strip() != ""]
                    known_available = sorted(
                        set(df_pts_sidebar.loc[df_pts_sidebar["type"] == "known", "label"].astype(int).tolist())
                    )
                    known_labels = [lbl for lbl in known_ids if lbl in known_available] or known_available
                    if known_labels:
                        st.markdown("**Known classes**")
                        for lbl in known_labels:
                            if st.checkbox(f"Known {lbl}", value=True, key=f"latent_known_class_{lbl}"):
                                sel_known_labels.append(lbl)
                with col_unknown:
                    unknown_labels = sorted(
                        set(df_pts_sidebar.loc[df_pts_sidebar["type"] == "real_neg", "label"].astype(int).tolist())
                    )
                    if unknown_labels:
                        st.markdown("**Unknown classes**")
                        for lbl in unknown_labels:
                            if st.checkbox(f"Unknown {lbl}", value=True, key=f"latent_unknown_class_{lbl}"):
                                sel_unknown_labels.append(lbl)

                max_per = st.number_input(
                    "Max points per (type, class) shown (0 = no limit)",
                    min_value=0,
                    value=0,
                    step=100,
                    key="latent_max_per_class",
                )

if plot_mode == "PNG":
    st.markdown("### Plot")
    if plot_space == "both":
        cols = st.columns(2)
        with cols[0]:
            st.markdown(f"#### Penultimate ({reduction})")
            if _pen_path.is_file():
                st.image(str(_pen_path), width="stretch")
            else:
                st.info(f"No cached penultimate_{reduction}.png for this configuration yet.")
        with cols[1]:
            st.markdown(f"#### Logits ({reduction})")
            if _logit_path.is_file():
                st.image(str(_logit_path), width="stretch")
            else:
                st.info(f"No cached logits_{reduction}.png for this configuration yet.")
    else:
        png_path = _pen_path if plot_space == "penultimate" else _logit_path
        if png_path.is_file():
            st.image(str(png_path), width="stretch")
        else:
            st.info(f"No cached {plot_space}_{reduction}.png for this configuration yet.")
else:
    st.markdown("### Plot")
    if _emb_data is None:
        if _load_error:
            st.caption(f"Could not load embeddings: {_load_error}")
        else:
            st.caption("No embeddings JSON yet. Run **Recompute with current settings** to generate interactive data.")
    else:
        points = _emb_data.get("points") or {}
        spaces_to_show = ["penultimate", "logits"] if plot_space == "both" else [plot_space]
        if any(not (points.get(sp) or []) for sp in spaces_to_show):
            st.caption("No embedding points found in JSON.")
        else:
            def _build_fig(space_name: str):
                df_pts = pd.DataFrame(points.get(space_name) or [])
                if not sel_types:
                    return None
                df_filt = df_pts[df_pts["type"].isin(sel_types)].copy()
                if "known" in sel_types:
                    df_filt = df_filt[
                        (df_filt["type"] != "known") | (df_filt["label"].isin(sel_known_labels))
                    ]
                if "real_neg" in sel_types:
                    df_filt = df_filt[
                        (df_filt["type"] != "real_neg") | (df_filt["label"].isin(sel_unknown_labels))
                    ]
                if max_per > 0:
                    rows = []
                    for (_, _), g in df_filt.groupby(["type", "label"]):
                        rows.append(g.head(max_per))
                    df_filt = pd.concat(rows, ignore_index=True) if rows else df_filt.iloc[0:0]
                if df_filt.empty:
                    return None
                fig = px.scatter(
                    df_filt,
                    x="x",
                    y="y",
                    color="type",
                    text=df_filt["label"].astype(str),
                    hover_data={"label": True, "type": True, "x": False, "y": False},
                    height=600,
                )
                fig.update_traces(textposition="top center")
                fig.update_layout(
                    title=space_name.capitalize(),
                    xaxis_title="Dim 1",
                    yaxis_title="Dim 2",
                    legend_title="Type",
                )
                return fig

            if plot_space == "both":
                fig_pen = _build_fig("penultimate")
                fig_log = _build_fig("logits")
                cols = st.columns(2)
                with cols[0]:
                    if fig_pen is None:
                        st.caption("No penultimate points after filtering.")
                    else:
                        st.plotly_chart(fig_pen, width="stretch")
                with cols[1]:
                    if fig_log is None:
                        st.caption("No logits points after filtering.")
                    else:
                        st.plotly_chart(fig_log, width="stretch")
            else:
                fig = _build_fig(plot_space)
                if fig is None:
                    st.caption("No points after filtering.")
                else:
                    st.plotly_chart(fig, width="stretch")
