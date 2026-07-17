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
                "Method family: `p_legacy`, `p_ra`, curated `p_ra2`-`p_ra5`, `p_duplicate`, isolated RandAugment primitives, and grouped transforms such as `p_translate` and `p_rotate_translate`.",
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
| `B` | Six-class preset | bird, cat, deer, dog, frog, horse |
| `C` | Four-class preset | airplane, automobile, ship, truck |
| `D` | Trio preset | automobile, dog, truck |
| `E` | Trio preset | airplane, automobile, dog |
| `F` | Trio preset | cat, dog, truck |
| `G` | Trio preset | deer, horse, truck |
| `H` | Pair preset | cat, dog |
| `I` | Pair preset | deer, horse |
| `J` | Pair preset | airplane, dog |
| `K` | Pair preset | frog, ship |
| `L` | Pair preset | automobile, truck |
| `M` | Pair preset | airplane, automobile |
| `N` | Pair preset | automobile, deer |
| `O` | Trio preset | bird, cat, dog |
| `P` | Trio preset | bird, deer, horse |
| `Q` | Trio preset | airplane, bird, dog |
| `R` | Trio preset | bird, frog, ship |
| `S` | Trio preset | automobile, cat, dog |
| `T` | Trio preset | automobile, deer, horse |
| `U` | Trio preset | automobile, frog, ship |
"""
    )


def _render_mnist_pool_table() -> None:
    st.markdown(
        """
| Pool | Role | Included digit classes |
| --- | --- | --- |
| `A` | Full pool | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 |
| `B` | Pair preset | 3, 5 |
| `C` | Pair preset | 8, 9 |
| `D` | Pair preset | 3, 9 |
| `E` | Pair preset | 1, 3 |
| `F` | Pair preset | 6, 7 |
| `G` | Pair preset | 3, 4 |
| `H` | Trio preset | 3, 5, 7 |
| `I` | Trio preset | 7, 8, 9 |
| `J` | Trio preset | 3, 7, 9 |
| `K` | Trio preset | 1, 3, 7 |
| `L` | Trio preset | 3, 4, 7 |
| `M` | Trio preset | 3, 4, 5 |
| `N` | Trio preset | 4, 8, 9 |
| `O` | Trio preset | 3, 4, 9 |
| `P` | Trio preset | 1, 3, 4 |
| `Q` | Trio preset | 4, 6, 7 |
| `R` | Trio preset | 3, 5, 8 |
| `S` | Trio preset | 3, 8, 9 |
| `T` | Trio preset | 1, 3, 8 |
| `U` | Trio preset | 6, 7, 8 |
| `V` | Trio preset | 3, 4, 8 |
"""
    )


def _render_imagenet_pool_table() -> None:
    st.markdown(
        """
| Pool | Role | Included ImageNet-64 classes |
| --- | --- | --- |
| `A` | Full known pool | Tabby Cat, Red Fox, Ambulance, Fire Truck, Hammer, Screwdriver, Hotdog, Banana, Poncho, T-Shirt |
| `B` | Close pair | Hammer, Screwdriver |
| `C` | Middle pair | Tabby Cat, T-Shirt |
| `D` | Far pair | Red Fox, Ambulance |
| `E` | Close pair + Banana | Hammer, Screwdriver, Banana |
| `F` | Middle pair + Banana | Tabby Cat, T-Shirt, Banana |
| `G` | Far pair + Banana | Red Fox, Ambulance, Banana |
| `H` | Close pair + Fire Truck | Hammer, Screwdriver, Fire Truck |
| `I` | Middle pair + Fire Truck | Tabby Cat, T-Shirt, Fire Truck |
| `J` | Far pair + Fire Truck | Red Fox, Ambulance, Fire Truck |
"""
    )


def _render_geometric_metric_table() -> None:
    data_rows = [
        {
            "Category": "Intra-class",
            "Metric": "Global intra-class spread",
            "Space": "DINO / custom data-view embeddings",
            "Tells you": "Mean sampled pairwise Euclidean distance between same-class embeddings.",
            "Read": "Higher means the class occupies a wider global region.",
        },
        {
            "Category": "Intra-class",
            "Metric": "Local intra-class spread",
            "Space": "DINO / custom data-view embeddings",
            "Tells you": "Mean Euclidean distance from each sample to its nearest same-class neighbors.",
            "Read": "Higher means local same-class neighborhoods are looser.",
        },
        {
            "Category": "Intra-class",
            "Metric": "Intrinsic dimension (TwoNN)",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Estimated dimensionality of the sampled data manifold using nearest-neighbor distance ratios.",
            "Read": "Higher means a higher-dimensional DINO manifold; compare within the same dataset/sample setting.",
        },
        {
            "Category": "Intra-class",
            "Metric": "Neighborhood density k",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Average distance to the k nearest samples around each image.",
            "Read": "Lower means local neighborhoods are denser.",
        },
        {
            "Category": "Inter-class",
            "Metric": "Inter-class centroid / pairwise distance",
            "Space": "DINO / custom data-view embeddings",
            "Tells you": "How far classes are from one another by centroid distance and sampled cross-class pairwise distance.",
            "Read": "Higher means classes are more separated.",
        },
        {
            "Category": "Inter-class",
            "Metric": "Neighborhood purity k",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Fraction of each image's k nearest neighbors that share its class label.",
            "Read": "Higher means local neighborhoods respect class identity.",
        },
        {
            "Category": "Inter-class",
            "Metric": "Mean class margin k",
            "Space": "Image space, DINO, custom data-view embeddings",
            "Tells you": "Sampled other-class distance minus same-class k-neighbor distance, stored globally, by class, and by ordered class pair.",
            "Read": "Higher means same-class samples are closer than other-class samples.",
        },
    ]
    learned_rows = [
        {
            "Category": "Intra-class",
            "Metric": "Global intra-class spread",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "Mean distance from same-class samples to their learned class centroid.",
            "Read": "Lower means tighter learned class clusters.",
        },
        {
            "Category": "Intra-class",
            "Metric": "Intrinsic dimension (TwoNN)",
            "Space": "Trained OSR penultimate / logits / input DINO",
            "Tells you": "Nearest-neighbor intrinsic dimension estimate for the learned or input representation.",
            "Read": "Compare within the same dataset and sample policy.",
        },
        {
            "Category": "Intra-class",
            "Metric": "Participation ratio / isotropy",
            "Space": "Trained OSR penultimate / logits / input DINO",
            "Tells you": "Effective dimensionality and variance balance across representation directions.",
            "Read": "Higher usually means less directional collapse.",
        },
        {
            "Category": "Intra-class",
            "Metric": "Jacobian effective rank",
            "Space": "Trained OSR penultimate",
            "Tells you": "Effective rank of local input-to-representation sensitivity.",
            "Read": "Use as a local representation complexity diagnostic.",
        },
        {
            "Category": "Inter-class",
            "Metric": "Latent inter-centroid distance / angle",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "How far learned class centers are from one another inside a trained OSR model.",
            "Read": "Higher usually means the model has learned more separated class representations.",
        },
        {
            "Category": "Inter-class",
            "Metric": "Neighborhood purity k10 / purity gain",
            "Space": "Trained OSR penultimate and input DINO",
            "Tells you": "Penultimate kNN class purity, plus penultimate purity minus input DINO purity.",
            "Read": "Higher purity and positive gain mean the learned representation improves local class organization over DINO.",
        },
        {
            "Category": "Inter-class",
            "Metric": "Separation ratio",
            "Space": "Trained OSR penultimate / logits",
            "Tells you": "Inter-class centroid distance divided by within-class spread.",
            "Read": "Higher means learned classes are far apart relative to their own spread.",
        },
        {
            "Category": "Circuit / classifier",
            "Metric": "Classifier prototype distances / angles",
            "Space": "Classifier weights",
            "Tells you": "How far learned class weight vectors are from one another.",
            "Read": "Higher means classifier prototypes are more separated.",
        },
        {
            "Category": "Circuit / classifier",
            "Metric": "Classifier weight norm / condition number",
            "Space": "Classifier weights",
            "Tells you": "Scale balance and numerical conditioning of classifier weights.",
            "Read": "Large CV or condition number can indicate uneven class heads.",
        },
        {
            "Category": "Circuit / classifier",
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
    pool_tabs = st.tabs(["CIFAR10 -> CIFAR100", "MNIST -> EMNIST", "ImageNet-64"])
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
            "- Pool design starts from full coverage, then adds pair and trio presets for confusable digit groups."
        )
    with pool_tabs[2]:
        st.markdown("### ImageNet-64 Pool Presets")
        st.caption("These pools control the known ImageNet-64 classes. Variants `v1000` and `v500` control the per-class training subset size.")
        _render_imagenet_pool_table()
        st.markdown(
            "- Pool `A` is the full 10-class known set. Pools `B`-`D` are the selected close, middle, and far pairs from SimpleCNN4 geometric similarity."
        )
        st.markdown(
            "- Pools `E`-`G` add Banana to `B`-`D`; pools `H`-`J` add Fire Truck to `B`-`D`."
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

