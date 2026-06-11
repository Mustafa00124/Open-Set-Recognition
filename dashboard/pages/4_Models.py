"""Models page: architecture inspection, saved checkpoints, and geometry jobs."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.model_bank import render_model_bank
from dashboard.pages.models import architectures, geometry


st.set_page_config(
    page_title="Models - OSR Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state["_dashboard_last_page_id"] = "models"

st.title("Models")
st.caption("Inspect architectures, browse checkpoints, and run learned-representation geometry jobs.")

section = st.radio(
    "Models section",
    options=["Model architectures", "Model Bank", "Representation Geometry"],
    horizontal=True,
    key="models_section",
)

if section == "Model architectures":
    architectures.render()
elif section == "Model Bank":
    render_model_bank(PROJECT_ROOT, show_title=False)
else:
    geometry.render(PROJECT_ROOT)
