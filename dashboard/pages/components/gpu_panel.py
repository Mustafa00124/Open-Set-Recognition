"""Reusable Streamlit GPU monitoring panel.

The panel renders GPU utilization and VRAM usage from the system GPU service.
It is page-agnostic and can be reused on Home, Data, or future job
monitor pages.
"""

from __future__ import annotations

import streamlit as st

from dashboard.services.system import gpu
from dashboard.services.system.gpu_view import build_gpu_usage_view


def _render_utilization_chart(view):
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        st.caption(f"GPU utilization chart unavailable: {exc}")
        return

    has_device_util = any(d.gpu_util_pct is not None or d.mem_util_pct is not None for d in view.devices)
    if has_device_util and view.devices:
        labels = [d.label for d in view.devices]
        gpu_utils = [d.gpu_util_pct if d.gpu_util_pct is not None else 0 for d in view.devices]
        mem_utils = [d.mem_util_pct if d.mem_util_pct is not None else 0 for d in view.devices]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="GPU compute %", x=labels, y=gpu_utils, marker_color="#4a9eff"))
        fig.add_trace(go.Bar(name="Memory bandwidth %", x=labels, y=mem_utils, marker_color="#ff9e4a"))
        fig.update_layout(
            title="GPU utilization (%)",
            barmode="group",
            yaxis=dict(title="%", range=[0, 105]),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0", size=12),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=50, b=40),
            height=220,
        )
        st.plotly_chart(fig, use_container_width=True)
        return

    if view.gpu_util_pct is not None or view.mem_util_pct is not None:
        fig = go.Figure()
        if view.gpu_util_pct is not None:
            fig.add_trace(go.Bar(name="GPU compute %", x=["GPU"], y=[view.gpu_util_pct], marker_color="#4a9eff"))
        if view.mem_util_pct is not None:
            fig.add_trace(go.Bar(name="Memory %", x=["GPU"], y=[round(view.mem_util_pct, 1)], marker_color="#ff9e4a"))
        fig.update_layout(
            title="GPU utilization (%)",
            barmode="group",
            yaxis=dict(title="%", range=[0, 105]),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0", size=12),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=50, b=40),
            height=220,
        )
        st.plotly_chart(fig, use_container_width=True)
        return

    vram_pct = view.vram_pct
    if vram_pct is None:
        st.caption("No GPU memory stats available.")
        return
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Memory usage (VRAM) %", x=["GPU"], y=[round(vram_pct, 1)], marker_color="#ff9e4a"))
    fig.update_layout(
        title="GPU memory usage (%) - compute utilization not reported by driver",
        yaxis=dict(title="%", range=[0, 105]),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0", size=12),
        margin=dict(t=50, b=40),
        height=180,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Driver does not report GPU compute utilization on this system. VRAM usage shown above.")


def _render_memory_chart(view):
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        st.caption(f"GPU memory chart unavailable: {exc}")
        return

    values = [int(view.used_mb or 0), int(view.free_mb or 0)]
    if sum(values) <= 0:
        st.caption("No GPU usage detected yet.")
        return
    labels = [f"Usage ({values[0]} MB)", f"Other ({values[1]} MB)"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                marker_colors=["#4a9eff", "#4a4a52"],
                showlegend=True,
                legendgrouptitle_text="",
                textinfo="percent",
            )
        ]
    )
    fig.update_layout(
        title="GPU memory (usage vs other)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0", size=12),
        legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
        margin=dict(t=50, b=120),
        height=470,
    )
    st.plotly_chart(fig, use_container_width=True)


def render(*, get_usage_fn=None, refresh_key="gpu_refresh_btn", title="GPU memory & utilization"):
    """Render a reusable GPU monitoring panel."""
    st.markdown("---")
    gpu_col1, gpu_col2 = st.columns([3, 1])
    with gpu_col1:
        st.subheader(title)
    with gpu_col2:
        if st.button("Refresh GPU", key=refresh_key):
            st.rerun()

    usage_fn = get_usage_fn or gpu.get_gpu_usage
    view = build_gpu_usage_view(usage_fn())
    if not view.available:
        st.info("GPU monitoring unavailable (install `nvidia-ml-py` and ensure NVIDIA drivers are available).")
        return

    _render_utilization_chart(view)
    _render_memory_chart(view)
    if view.attribution_note:
        st.warning(view.attribution_note)
    st.caption("Auto-refresh every 30 s. Use **Refresh GPU** to update now.")
