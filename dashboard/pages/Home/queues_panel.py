"""Home page queue, progress, GPU, and cloud monitor panel."""

import runpy
from pathlib import Path


PANEL_DIR = Path(__file__).resolve().parent


def _load_panel_render(filename):
    namespace = runpy.run_path(str(PANEL_DIR / filename))
    return namespace["render"]


def render(ctx):
    if ctx.get("_home_queues_panel_rendering"):
        return
    ctx["_home_queues_panel_rendering"] = True
    globals().update(ctx)
    # ---- Monitor in main content (previously the Monitor tab) ----
    st.markdown("---")
    # Rerun ~every 60s so queue/experiment progress bars and running state stay current (runner updates DB on disk).
    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(interval=60 * 1000, key="dashboard_queues_autorefresh")
    except Exception:
        pass
    _qh, _qr = st.columns([5, 1])
    with _qh:
        st.subheader("Queues")
    with _qr:
        if st.button("Refresh", key="queues_manual_refresh", help="Reload queue progress and status from disk"):
            st.rerun()

    queues = _ensure_fixed_queues()
    queues = [q for q in queues if isinstance(q, dict)]
    sweeps_by_id = {s["id"]: s for s in data.load_sweeps()}
    try:
        queue_time_estimates = time_estimation.refresh_queue_time_estimates_json(queues=queues)
    except Exception:
        queue_time_estimates = {}
    expanded_id = st.session_state.get("monitor_expanded_queue_id")
    slots = (queues + [None] * 4)[:4]
    queue_mode_tabs = st.tabs(["Local", "Cloud"])

    panel_ctx = dict(globals())
    panel_ctx.update(locals())
    panel_ctx.pop("render", None)
    progress_render = _load_panel_render("progress_panel.py")
    cloud_render = _load_panel_render("cloud_panel.py")
    progress_render(panel_ctx)
    cloud_render(panel_ctx)
