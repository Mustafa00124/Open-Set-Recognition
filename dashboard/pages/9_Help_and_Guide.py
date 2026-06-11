"""
Help and guide for experiment workspaces.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PAGES_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PAGES_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from study.workspaces import WORKSPACE_CONFIGS
except ImportError:
    from study.workspaces import WORKSPACE_CONFIGS

st.set_page_config(page_title="Help and Guide - OSR Dashboard", layout="wide", initial_sidebar_state="expanded")
st.session_state["_dashboard_last_page_id"] = "help"

st.title("Help and Guide")
st.caption("What each workspace is for, and how the preset pools are organized.")


def _render_bullets(items: list[str]) -> None:
    for item in items:
        st.markdown(f"- {item}")


def _render_workspace_tab(key: str) -> None:
    cfg = WORKSPACE_CONFIGS.get(key, {})
    label = str(cfg.get("label") or key)
    st.markdown(f"### {label}")
    if key == "main_experiments":
        _render_bullets(
            [
                "Goal: compare the main OSR strategies side by side: baseline, positive augmentation, negative augmentation, and combined runs.",
                "Typical questions: which strategy improves unknown rejection and AUROC, and do gains hold across datasets and pool presets?",
                "What belongs here: the representative runs you want to compare in the final story, not every possible knob setting.",
                "Workspace shape: this is the decision workspace, so keep it clean and centered on the headline methods.",
            ]
        )
    elif key == "hp_ablation":
        _render_bullets(
            [
                "Goal: isolate training hyperparameters while keeping the core method choice fixed.",
                "Typical questions: which learning rate, batch size, weight decay, optimizer, or integration choice is most stable across datasets and pools?",
                "What belongs here: controlled sweeps that change one hyperparameter group at a time, so the effect is attributable.",
                "Workspace shape: same core methods as the main workspace, but used to test sensitivity and robustness.",
            ]
        )
    elif key == "negative_ablation":
        _render_bullets(
            [
                "Goal: study negative-generation variants and how they are integrated into training.",
                "Typical questions: which negative types help most, and which integration mode gives the cleanest OSR behavior?",
                "Method family: `n_cutout`, `n_cutmix`, `n_mixup`, `n_shuffle`, plus pool-subset combinations of `co`, `cm`, `mu`, and `sh`.",
                "Integration modes: `kplus1` (explicit unknown head), `k` (k-head energy), and `kk` (k positive heads plus k negative heads).",
                "What belongs here: broad negative-method grids and integration comparisons, not positive-augmentation ablations.",
            ]
        )
    elif key == "positive_ablation":
        _render_bullets(
            [
                "Goal: study which positive augmentation variants help the supervised side of OSR.",
                "Typical questions: does the original view, RandAugment-style positive augmentation, duplication, rotation, or translation help most?",
                "Method family: `p_original`, `pos`, `p_duplicate`, `p_rotate`, `p_translate_x`, `p_translate_y`, `p_translate`, and `p_rotate_translate`.",
                "What belongs here: positive-only comparisons. This workspace should not be mixed with negative augmentation sweeps.",
            ]
        )
    else:
        _render_bullets(
            [
                "Goal: keep related experiments grouped so comparisons stay readable and the Results page can reuse the same workspace selection.",
                "Typical rule: if a run is meant to answer a main-method question, it belongs in Main Experiments; if it is a controlled knob sweep, it belongs in an ablation workspace.",
            ]
        )


def _render_cifar_pool_table() -> None:
    st.markdown(
        """
| Pool | Role | Included classes |
| --- | --- | --- |
| `A` | Full pool | airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck |
| `B` | Large morphology pool | bird, cat, deer, dog, frog, horse |
| `C` | Large morphology pool | airplane, automobile, ship, truck |
| `D` | Pair baseline | automobile, dog, truck |
| `E` | Add intervention | airplane, automobile, dog |
| `F` | Pair baseline | cat, dog, truck |
| `G` | Add intervention | deer, horse, truck |
| `H` | Pair baseline | cat, dog |
| `I` | Swap intervention | deer, horse |
| `J` | Pair baseline | dog, airplane |
| `K` | Pair baseline | frog, ship |
| `L` | Pair baseline | automobile, truck |
| `M` | Swap intervention | automobile, airplane |
"""
    )


def _render_mnist_pool_table() -> None:
    st.markdown(
        """
| Pool | Role | Included digit classes |
| --- | --- | --- |
| `A` | Full pool | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 |
| `B` | Large morphology pool | loop/curved digits: 0, 3, 6, 8, 9 |
| `C` | Large morphology pool | open/angular digits: 1, 2, 4, 5, 7 |
| `D` | Pair baseline | 3, 8 |
| `E` | Add intervention | 3, 8, 9 |
| `F` | Pair baseline | 1, 7 |
| `G` | Add intervention | 1, 4, 7 |
| `H` | Pair baseline | 0, 6 |
| `I` | Swap intervention | 0, 9 |
| `J` | Trio baseline | 1, 4, 7 |
| `K` | Swap intervention | 1, 2, 4 |
"""
    )


def _render_geometric_metric_table() -> None:
    data_rows = [
        {
            "Metric": "Inter-centroid Euclidean / angular",
            "Space": "Custom data-view embeddings",
            "Tells you": "How far class centroids are from one another. Larger distances usually mean cleaner class separation.",
            "Read": "Higher is more separated; used for within-known and known-unknown inter-class comparisons.",
        },
        {
            "Metric": "Intra-class diversity",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Average per-class within-class distance or spread before averaging across a pool.",
            "Read": "Use pool average, not class-score sum; higher means more intra-class variation.",
        },
        {
            "Metric": "Intrinsic dimension",
            "Space": "DINO data geometry",
            "Tells you": "How many effective DINO dimensions are occupied by the selected samples.",
            "Read": "Higher means a higher-dimensional DINO manifold; compare within the same dataset/sample setting.",
        },
        {
            "Metric": "Isotropy",
            "Space": "DINO / custom data-view embeddings",
            "Tells you": "How evenly the input data manifold view uses embedding directions.",
            "Read": "Higher means the data view is less dominated by a few directions.",
        },
        {
            "Metric": "Neighborhood density k",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Average distance to the k nearest samples around each image.",
            "Read": "Lower means local neighborhoods are denser.",
        },
        {
            "Metric": "Neighborhood purity k",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Fraction of each image's k nearest neighbors that share its class label.",
            "Read": "Higher means local neighborhoods respect class identity.",
        },
        {
            "Metric": "Mean class margin k",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Same-class k-neighbor distance minus sampled other-class distance, stored globally, by class, and by ordered class pair.",
            "Read": "Lower or more negative means same-class samples are closer than other-class samples.",
        },
    ]
    learned_rows = [
        {
            "Metric": "Latent inter-centroid distance / angle",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "How far learned class centers are from one another inside a trained OSR model.",
            "Read": "Higher usually means the model has learned more separated class representations.",
        },
        {
            "Metric": "Latent intra-class spread",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "How much same-class samples spread inside the learned representation.",
            "Read": "Lower means tighter learned class clusters; interpret with inter-class separation.",
        },
        {
            "Metric": "Separation ratio",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "Inter-class centroid distance divided by within-class spread.",
            "Read": "Higher means learned classes are far apart relative to their own spread.",
        },
        {
            "Metric": "Intrinsic dimension",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "How many effective dimensions the trained model representation occupies.",
            "Read": "Compare within the same dataset and sample policy; extreme collapse or expansion can be diagnostic.",
        },
        {
            "Metric": "Isotropy / participation",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "How evenly learned representation variance is distributed across directions.",
            "Read": "Higher usually means less directional collapse in the learned representation.",
        },
        {
            "Metric": "Classifier prototype distances / angles",
            "Space": "Classifier weights",
            "Tells you": "How far learned class weight vectors are from one another.",
            "Read": "Higher means classifier prototypes are more separated.",
        },
        {
            "Metric": "Classifier weight norm / condition number",
            "Space": "Classifier weights",
            "Tells you": "Scale balance and numerical conditioning of classifier weights.",
            "Read": "Large CV or condition number can indicate uneven class heads.",
        },
        {
            "Metric": "Circuit / classifier properties",
            "Space": "Trained OSR classifier and circuit summaries",
            "Tells you": "Whether learned heads or circuit-style summaries are balanced, separated, or dominated by a few components.",
            "Read": "Use these as model-configuration diagnostics alongside OSR accuracy, AUROC, and latent geometry.",
        },
    ]
    st.markdown("#### Data Geometry")
    st.caption(
        "Fixed views of the input data manifold. DINO and custom embeddings here are used to unfold or inspect the data; "
        "they are not embeddings from the trained OSR methods."
    )
    st.dataframe(data_rows, use_container_width=True, hide_index=True)
    st.markdown("#### Learned Representation Geometry")
    st.caption(
        "Metrics computed on trained OSR model representations, logits, classifier weights, and related model diagnostics. "
        "Launch these recomputes from the Models page learned representation geometry section."
    )
    st.dataframe(learned_rows, use_container_width=True, hide_index=True)


page_tabs = st.tabs(["Dataset Pools", "Geometric Metrics", "Workspaces"])

with page_tabs[0]:
    pool_tabs = st.tabs(["CIFAR10 -> CIFAR100", "MNIST -> EMNIST"])
    with pool_tabs[0]:
        st.markdown("### CIFAR10 -> CIFAR100 Pool Presets")
        st.caption("These pools are used by the CIFAR10+100 workspace family to control the known-class subset.")
        _render_cifar_pool_table()
    with pool_tabs[1]:
        st.markdown("### MNIST -> EMNIST Pool Presets")
        st.caption("These pools are used by the MNIST+EMNIST workspace family to control the known-class subset.")
        _render_mnist_pool_table()
        st.markdown(
            "- MNIST training uses digit classes only. Test data includes MNIST digit samples as known candidates and EMNIST letters as unknown classes."
        )
        st.markdown(
            "- Pool design starts from full coverage, then adds morphology-based and swap-style variants for confusable digit groups."
        )

with page_tabs[1]:
    st.markdown("### Geometric Metric Guide")
    st.caption("Use these tables to interpret data-geometry metrics and learned-representation geometry metrics across the app.")
    _render_geometric_metric_table()

with page_tabs[2]:
    st.markdown("### Workspace Guide")
    st.caption("Use these sections to decide where a run belongs. Keep one workspace per experiment question.")
    _render_workspace_tab("main_experiments")
    st.markdown("---")
    _render_workspace_tab("hp_ablation")
    st.markdown("---")
    _render_workspace_tab("negative_ablation")
    st.markdown("---")
    _render_workspace_tab("positive_ablation")

