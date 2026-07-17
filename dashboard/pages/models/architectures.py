"""Model architecture inspection for the Models page.

This section builds a selected model with the same `main.build_model` factory
used by experiments, then renders a parameter summary and optional architecture
graph. It is Streamlit UI code, but the model-building helper is kept local and
small so architecture definitions remain owned by the training code.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch
import streamlit as st

from dashboard.pages.Home.constants import ALL_VIZ_DATASETS, ALL_VIZ_MODELS


MODEL_TO_MAIN = {
    "VGG11BN": "vgg11",
    "VGG13BN": "vgg13",
    "VGG16BN": "vgg16",
    "ResNet18Custom": "resnet18",
    "ResNet34Custom": "resnet34",
    "ResNet50Custom": "resnet50",
}


def _build_model_for_summary(model_display_name: str, channels: int, size: int, out_dim: int = 10, dataset: str = ""):
    """Build a model instance for visualization from the project factory."""
    from main import build_model

    class _Args:
        pass

    args = _Args()
    args.model = MODEL_TO_MAIN.get(str(model_display_name), str(model_display_name))
    args.dataset = str(dataset or "")
    return build_model(args, channels, size, out_dim)


def _channels_size_for_dataset(dataset: str) -> tuple[int, int]:
    if dataset in ("svhn", "cifar10", "cifar10-100", "cifar10+cifar100", "cifar100"):
        return 3, 32
    if dataset in ("mnist", "mnist-emnist", "emnist", "fashion-mnist"):
        return 3, 28
    if dataset == "tiny-imagenet":
        return 3, 32
    if dataset == "imagenet":
        return 3, 64
    return 3, 32


def render() -> None:
    """Render the model architecture summary and optional graph."""
    st.subheader("Model Architectures")
    st.caption("Inspect architecture summaries and parameter counts for supported experiment models.")

    if "models_arch_dataset" not in st.session_state:
        st.session_state["models_arch_dataset"] = "cifar10"

    dataset_for_model = st.selectbox(
        "Dataset input shape",
        options=ALL_VIZ_DATASETS,
        key="models_arch_dataset",
    )
    model_to_show = st.selectbox("Model", options=ALL_VIZ_MODELS, key="models_arch_select")
    channels, size = _channels_size_for_dataset(dataset_for_model)

    try:
        model = _build_model_for_summary(model_to_show, channels, size, out_dim=10, dataset=dataset_for_model)
    except Exception as exc:
        st.warning(f"Could not build model: {exc}")
        return

    try:
        import torchinfo

        summary_str = str(
            torchinfo.summary(
                model,
                input_size=(1, channels, size, size),
                verbose=0,
                col_names=("input_size", "output_size", "num_params", "kernel_size", "mult_adds"),
            )
        )
        st.text(summary_str)
    except ImportError:
        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        st.markdown(f"**Parameters:** total {total_params:,}, trainable {trainable:,}. Install `torchinfo` for full summary.")

    try:
        graph_dir = Path(tempfile.gettempdir())
        graph_path = graph_dir / "osr_dashboard_model_graph.png"
        graph_rendered = False
        graph_error = None

        try:
            import torchview

            torchview.draw_graph(
                model,
                input_size=(1, channels, size, size),
                expand_nested=True,
                depth=3,
                save_graph=True,
                filename="osr_dashboard_model_graph",
                directory=str(graph_dir),
            )
            if graph_path.exists():
                with st.expander("Architecture graph", expanded=False):
                    st.image(str(graph_path), width=900)
                graph_rendered = True
        except Exception as exc:
            graph_error = exc

        if not graph_rendered:
            try:
                from torchviz import make_dot

                dummy = torch.zeros((1, channels, size, size), dtype=torch.float32)
                out = model(dummy)
                dot = make_dot(out, params=dict(model.named_parameters()))
                dot.format = "png"
                dot.render(filename="osr_dashboard_model_graph", directory=str(graph_dir), cleanup=True)
                if graph_path.exists():
                    with st.expander("Architecture graph", expanded=False):
                        st.image(str(graph_path), width=900)
                    graph_rendered = True
            except Exception as exc:
                graph_error = graph_error or exc

        if not graph_rendered:
            dot_path = shutil.which("dot")
            st.caption(
                "Graph view unavailable in this Streamlit runtime. "
                "Install `torchview` or `torchviz`, and ensure Graphviz `dot` is on PATH."
            )
            st.caption(f"Python: `{sys.executable}`")
            st.caption(f"Graphviz dot: `{dot_path or 'not found on PATH'}`")
            if graph_error is not None:
                st.caption(f"Graph error: `{type(graph_error).__name__}: {graph_error}`")
    except Exception as exc:
        st.caption(f"Graph view failed: {exc}")
