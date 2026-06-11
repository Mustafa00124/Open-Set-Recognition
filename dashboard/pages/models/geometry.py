"""Workspace-wide learned-representation geometry runner for the Models page."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import streamlit as st

from dashboard.model_bank import (
    GEO_JOBS_DIR,
    MB_FIXED_DATADIR,
    MB_FIXED_DEVICE,
    MB_GEOMETRY_SPACE_LABELS,
    MB_MODEL_GEOMETRY_SPACES,
    WORKSPACE_CONFIGS,
    _geometry_metric_options_for_spaces,
    _pid_alive,
    _read_log_tail,
    discover_model_runs,
    format_hparams_line,
    format_known_label,
    latent_metrics_json_path,
    normalize_result_dir,
)


def _run_label(run: Any) -> str:
    known = format_known_label(run.known_folder)
    hp = format_hparams_line(run.hparams_ordered)
    return (
        f"{run.dataset} | {run.path_method} | {run.model} | {run.optimizer} | "
        f"epochs {run.epochs} | known {known} | {hp}"
    )


def _metric_cmd(project_root: Path, run: Any, spaces: Iterable[str], metric_keys: Iterable[str]) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "geometric.rerun",
        "--run_dir",
        str(run.base_dir),
        "--datadir",
        MB_FIXED_DATADIR,
        "--device",
        MB_FIXED_DEVICE,
        "--spaces",
        *[str(s) for s in spaces],
    ]
    for key in metric_keys:
        key = str(key).strip()
        if key:
            cmd.extend(["--metric", key])
    return cmd


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _read_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _sidebar_single_pill(label: str, options: list[str], key: str, *, format_func=None) -> str:
    if not options:
        return ""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    if hasattr(st, "pills"):
        selected = st.pills(
            label,
            options=options,
            selection_mode="single",
            key=key,
            format_func=format_func,
        )
        if selected in options:
            return str(selected)
        return str(st.session_state.get(key) or options[0])
    return str(
        st.selectbox(
            label,
            options=options,
            index=options.index(st.session_state[key]),
            key=key,
            format_func=format_func,
        )
    )


def _sidebar_multi_pills(
    label: str,
    options: list[str],
    key: str,
    *,
    default: list[str] | None = None,
    format_func=None,
    allow_empty: bool = False,
) -> list[str]:
    if not options:
        st.caption(f"{label}: no options available.")
        st.session_state[key] = []
        return []
    fallback_source = default if default is not None else options
    fallback = [opt for opt in fallback_source if opt in options]
    if not fallback and not allow_empty:
        fallback = list(options)
    current = st.session_state.get(key)
    if not isinstance(current, list) or any(item not in options for item in current):
        st.session_state[key] = list(fallback)
    if hasattr(st, "pills"):
        selected = st.pills(
            label,
            options=options,
            selection_mode="multi",
            key=key,
            format_func=format_func,
        )
        if isinstance(selected, list):
            if selected or allow_empty:
                return [str(item) for item in selected]
        if allow_empty:
            return []
        if isinstance(selected, list) and selected:
            return [str(item) for item in selected]
        return [str(item) for item in (st.session_state.get(key) or fallback)]
    selected = st.multiselect(
        label,
        options=options,
        default=st.session_state.get(key) or fallback,
        key=key,
        format_func=format_func,
    )
    if allow_empty:
        return [str(item) for item in selected]
    return [str(item) for item in (selected or fallback)]


def _start_batch_job(project_root: Path, runs: list[Any], spaces: list[str], metric_keys: list[str]) -> dict[str, Any]:
    GEO_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    digest = hashlib.md5(("|".join(r.card_id for r in runs) + "|" + stamp).encode("utf-8")).hexdigest()[:8]
    job_id = f"model_geom_batch_{stamp}_{digest}"
    manifest_path = GEO_JOBS_DIR / f"{job_id}.manifest.json"
    progress_path = GEO_JOBS_DIR / f"{job_id}.progress.json"
    log_path = GEO_JOBS_DIR / f"{job_id}.log"
    manifest = {
        "job_id": job_id,
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "datadir": MB_FIXED_DATADIR,
        "device": MB_FIXED_DEVICE,
        "spaces": spaces,
        "metrics": metric_keys,
        "items": [
            {
                "label": _run_label(run),
                "run_dir": str(run.base_dir),
                "cmd": _metric_cmd(project_root, run, spaces, metric_keys),
            }
            for run in runs
        ],
    }
    _write_json(manifest_path, manifest)

    cmd = [
        sys.executable,
        "-u",
        str(project_root / "dashboard" / "run_model_geometry_batch.py"),
        "--manifest",
        str(manifest_path),
        "--progress",
        str(progress_path),
    ]
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logf = open(log_path, "w", encoding="utf-8")
    pid = None
    try:
        logf.write(" ".join(cmd) + "\n\n")
        logf.flush()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        pid = proc.pid
    except Exception as exc:
        logf.write(f"Failed to start: {exc}\n")
        logf.flush()
    return {
        "job_id": job_id,
        "pid": pid,
        "manifest_path": str(manifest_path),
        "progress_path": str(progress_path),
        "log_path": str(log_path),
        "spaces": spaces,
        "metrics": metric_keys,
        "total": len(runs),
    }


def _cache_rows(project_root: Path, runs: list[Any]) -> list[dict[str, Any]]:
    rows = []
    for run in sorted(runs, key=_run_label):
        cached = sum(1 for seed in run.seeds if latent_metrics_json_path(project_root, run, seed))
        total = len(run.seeds or ())
        rows.append(
            {
                "Dataset": run.dataset,
                "Method": run.path_method,
                "Model": run.model,
                "Known": format_known_label(run.known_folder),
                "Hyperparameters": format_hparams_line(run.hparams_ordered),
                "Seeds cached": f"{cached}/{total}",
                "Run dir": str(run.base_dir),
            }
        )
    return rows


def _metric_label_map() -> dict[str, dict[str, str]]:
    try:
        from geometric import analysis as ga
    except Exception:
        return {}
    return {
        "penultimate": {k: v for k, v in getattr(ga, "LATENT_SPACE_METRIC_ROWS", ())},
        "logits": {k: v for k, v in getattr(ga, "LATENT_SPACE_METRIC_ROWS", ())},
        "classifier": {k: v for k, v in getattr(ga, "CLASSIFIER_SCALAR_ROWS", ())},
        "circuit": {
            "gated_pattern_count": "Gated pattern count",
            "weight_entropy": "Weight entropy",
        },
        "dino": {k: v for k, v in getattr(ga, "DINO_METRIC_ROWS", ())},
        "dino_penultimate": {k: v for k, v in getattr(ga, "DINO_PENULTIMATE_RATIO_ROWS", ())},
    }


def _has_computed_value(section_payload: Any, metric_key: str) -> bool:
    if not isinstance(section_payload, dict) or metric_key not in section_payload:
        return False
    value = section_payload.get(metric_key)
    if value is None:
        return False
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list):
        return bool(value)
    return True


def _metric_coverage_rows(project_root: Path, runs: list[Any], spaces: list[str], selected_metrics: list[str]) -> list[dict[str, Any]]:
    try:
        from geometric import rerun as geometric_rerun

        section_metrics = getattr(geometric_rerun, "SECTION_METRICS", {})
    except Exception:
        section_metrics = {}
    label_map = _metric_label_map()
    selected_set = {str(m) for m in selected_metrics if str(m).strip()}
    total_runs = len(runs)
    total_seeds = sum(len(run.seeds or ()) for run in runs)
    model_hits_by_metric: dict[tuple[str, str], int] = {}
    seed_hits_by_metric: dict[tuple[str, str], int] = {}
    for run in runs:
        run_metric_hits: set[tuple[str, str]] = set()
        for seed in run.seeds or ():
            payload = _read_json(latent_metrics_json_path(project_root, run, seed))
            if not isinstance(payload, dict):
                continue
            for space in spaces:
                section_payload = payload.get(str(space))
                if not isinstance(section_payload, dict):
                    continue
                for metric_key, value in section_payload.items():
                    metric_key = str(metric_key)
                    if _has_computed_value(section_payload, metric_key):
                        key = (str(space), metric_key)
                        seed_hits_by_metric[key] = seed_hits_by_metric.get(key, 0) + 1
                        run_metric_hits.add(key)
        for key in run_metric_hits:
            model_hits_by_metric[key] = model_hits_by_metric.get(key, 0) + 1

    rows: list[dict[str, Any]] = []
    for space in spaces:
        metric_keys = [str(k) for k in section_metrics.get(str(space), [])]
        for metric_key in metric_keys:
            hit_key = (str(space), metric_key)
            model_hits = model_hits_by_metric.get(hit_key, 0)
            seed_hits = seed_hits_by_metric.get(hit_key, 0)
            pct = (100.0 * model_hits / total_runs) if total_runs else 0.0
            rows.append(
                {
                    "Space": MB_GEOMETRY_SPACE_LABELS.get(str(space), str(space)),
                    "Metric": label_map.get(str(space), {}).get(metric_key, metric_key),
                    "Metric key": metric_key,
                    "Models with metric": f"{model_hits}/{total_runs}",
                    "Model coverage": f"{pct:.1f}%",
                    "Seeds with metric": f"{seed_hits}/{total_seeds}",
                    "Selected for next run": "Yes" if not selected_set or metric_key in selected_set else "No",
                }
            )
    return rows


def _dataset_tab_label(dataset: str) -> str:
    ds = str(dataset or "").strip()
    low = ds.lower()
    if "cifar" in low:
        return "CIFAR"
    if "mnist" in low:
        return "MNIST"
    return ds or "Dataset"


def _render_progress_card(job: dict[str, Any] | None) -> None:
    try:
        from streamlit_autorefresh import st_autorefresh
    except ImportError:
        st_autorefresh = None

    if not job:
        st.info("No learned-representation geometry batch has been launched from this page yet.")
        return

    alive = _pid_alive(job.get("pid"))
    if alive and st_autorefresh is not None:
        st_autorefresh(interval=2500, key="models_geom_batch_autorefresh")

    progress = _read_json(job.get("progress_path")) or {}
    total = int(progress.get("total") or job.get("total") or 0)
    completed = int(progress.get("completed") or 0)
    failed = int(progress.get("failed") or 0)
    done = min(total, completed + failed)
    pct = (done / total) if total else 0.0
    status = str(progress.get("status") or ("running" if alive else "starting"))
    current = progress.get("current_label")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", status.replace("_", " ").title())
    c2.metric("Progress", f"{done}/{total}")
    c3.metric("Succeeded", completed)
    c4.metric("Failed", failed)
    st.progress(pct, text=f"{pct * 100:.0f}% complete")
    if current:
        st.caption(f"Current run: {current}")
    st.caption(f"Job: `{job.get('job_id')}` | Log: `{job.get('log_path')}`")

    items = progress.get("items")
    if isinstance(items, list) and items:
        rows = [
            {
                "#": item.get("index"),
                "Status": item.get("status"),
                "Run": item.get("label"),
                "Return": item.get("returncode"),
                "Seconds": item.get("duration_seconds"),
            }
            for item in items
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    tail = _read_log_tail(str(job.get("log_path") or ""), max_chars=5000)
    with st.expander("Batch log tail", expanded=failed > 0):
        st.code(tail or "(log is empty so far)", language="text")


def render(project_root: Path) -> None:
    """Render a workspace-level runner for learned geometry and circuit metrics."""
    st.subheader("Representation Geometry")
    st.caption(
        "Launch learned-representation geometry for every saved model run in the selected workspace. "
        "Metric selection is in the sidebar; this page shows batch progress and cache coverage."
    )

    bank_keys = [
        k for k in ("main_experiments", "hp_ablation", "negative_ablation", "positive_ablation") if k in WORKSPACE_CONFIGS
    ] or list(WORKSPACE_CONFIGS.keys())
    if not bank_keys:
        st.warning("No experiment workspaces are configured.")
        return

    with st.sidebar:
        st.markdown("### Representation geometry")
        workspace_key = _sidebar_single_pill(
            "Workspace",
            bank_keys,
            "models_geom_workspace",
            format_func=lambda k: WORKSPACE_CONFIGS.get(k, {}).get("label", k),
        )
        active_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
        active_result_dir = normalize_result_dir(active_cfg.get("result_dir", ""))

        scoped_runs = [r for r in discover_model_runs(project_root) if normalize_result_dir(r.result_dir) == active_result_dir]

        spaces = _sidebar_multi_pills(
            "Representation spaces",
            list(MB_MODEL_GEOMETRY_SPACES),
            "models_geom_spaces",
            default=list(MB_MODEL_GEOMETRY_SPACES),
            format_func=lambda x: MB_GEOMETRY_SPACE_LABELS.get(str(x), str(x)),
        )
        if not spaces:
            spaces = list(MB_MODEL_GEOMETRY_SPACES)
        metric_options = _geometry_metric_options_for_spaces(spaces)
        metric_keys = _sidebar_multi_pills(
            "Metric keys",
            metric_options,
            "models_geom_metric_keys",
            default=[],
            allow_empty=True,
        )
        st.caption("Leave Metric keys empty to compute every metric for the selected spaces.")
        st.caption(f"Will run for **{len(scoped_runs)}** saved model run(s) in this workspace. Each run processes all saved seeds.")
        launch_clicked = st.button(
            "Queue geometry for all selected models",
            type="primary",
            use_container_width=True,
            disabled=not bool(scoped_runs),
            key="models_geom_batch_launch",
        )

    active_cfg = WORKSPACE_CONFIGS.get(st.session_state.get("models_geom_workspace", bank_keys[0]), {})
    active_result_dir = normalize_result_dir(active_cfg.get("result_dir", ""))
    scoped_runs = [r for r in discover_model_runs(project_root) if normalize_result_dir(r.result_dir) == active_result_dir]
    spaces = st.session_state.get("models_geom_spaces") or list(MB_MODEL_GEOMETRY_SPACES)
    metric_keys = st.session_state.get("models_geom_metric_keys") or []

    if launch_clicked:
        running = st.session_state.get("models_geom_batch_job")
        if running and _pid_alive(running.get("pid")):
            st.error("A representation-geometry batch is already running. Wait for it to finish before starting another.")
        else:
            job = _start_batch_job(project_root, list(scoped_runs), list(spaces), list(metric_keys))
            st.session_state["models_geom_batch_job"] = job
            st.success(f"Started `{job['job_id']}` for {len(scoped_runs)} saved model run(s).")
            st.rerun()

    st.markdown("### Batch Progress")
    _render_progress_card(st.session_state.get("models_geom_batch_job"))

    st.markdown("### Metric Coverage")
    if scoped_runs:
        dataset_groups: dict[str, list[Any]] = {}
        for run in scoped_runs:
            dataset_groups.setdefault(str(run.dataset), []).append(run)
        dataset_keys = sorted(dataset_groups.keys())
        dataset_tabs = st.tabs([_dataset_tab_label(ds) for ds in dataset_keys])
        for idx, ds in enumerate(dataset_keys):
            with dataset_tabs[idx]:
                coverage_rows = _metric_coverage_rows(project_root, list(dataset_groups[ds]), list(spaces), list(metric_keys))
                if coverage_rows:
                    st.caption(
                        f"Counts are scanned from actual cached `geometric_seed_*.json` files for **{ds}**. "
                        "A model is counted when at least one saved seed has a non-empty value for that metric."
                    )
                    st.dataframe(coverage_rows, use_container_width=True, hide_index=True)
                else:
                    st.info("No metric definitions are available for the selected representation spaces.")
    else:
        st.info("No saved model checkpoints match the current workspace scope.")
