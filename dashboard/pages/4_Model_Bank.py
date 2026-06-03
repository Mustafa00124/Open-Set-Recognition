"""
Model Bank: browse saved checkpoints by dataset, architecture, and method; open a run for metrics, geometry, and latent PNGs (t-SNE / PCA / UMAP tabs).
"""
import sys
from pathlib import Path

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dashboard.model_bank import render_model_bank
except ImportError:
    from model_bank import render_model_bank

st.set_page_config(
    page_title="Model Bank — OSR Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state["_dashboard_last_page_id"] = "model_bank"

render_model_bank(PROJECT_ROOT)
