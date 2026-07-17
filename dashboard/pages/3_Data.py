"""Data: visualize datasets, compare class samples, and inspect diversity results."""
from __future__ import annotations

import json
import html as html_escape
import importlib
import itertools
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

try:
    import psutil
except Exception:
    psutil = None

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from geometric.data_metrics import (
        class_similarity_cache_path,
        compute_inter_class_image_diversity,
        compute_semantic_inter_class_diversity,
        compute_semantic_within_class_diversity,
        discover_runs,
        compute_within_class_image_diversity,
        discover_custom_model_runs,
        get_diversity_class_options,
        get_imagenet_compare_options,
        get_mnist_compare_options,
        get_compare_options_compare_mode,
        load_class_similarity_cache,
        load_c10_c100_rankings,
        load_comparison_images,
        load_custom_model_embedding_backend,
        load_dino_embedding_backend,
        save_class_similarity_cache,
        top5_rows_from_ranking_payload,
        SUPPORTED_DATASETS,
        SUPPORTED_MODELS,
    )
    from dashboard.lib.augmentation_preview_utils import (
        aug_to_display,
        clear_viz_bank_cache,
        discover_openmix_bank_paths,
        load_openmix_bank_tensor,
        negatives_from_openmix_bank_tensor,
        openmix_bank_dataset_stem,
        resolve_openmix_bank_path,
        white_panel_like_tensor,
    )
    from dashboard.services.results.paths import resolve_result_path
    from study.known_layouts import (
        grouped_known_tokens_for_dataset,
        resolve_grouped_known_token,
        describe_grouped_known_token,
        describe_class_name,
    )
    from dashboard.services.results.loading import load_all_results
except ImportError:
    from geometric.data_metrics import (
        class_similarity_cache_path,
        compute_inter_class_image_diversity,
        compute_semantic_inter_class_diversity,
        compute_semantic_within_class_diversity,
        discover_runs,
        compute_within_class_image_diversity,
        discover_custom_model_runs,
        get_diversity_class_options,
        get_imagenet_compare_options,
        get_mnist_compare_options,
        get_compare_options_compare_mode,
        load_class_similarity_cache,
        load_c10_c100_rankings,
        load_comparison_images,
        load_custom_model_embedding_backend,
        load_dino_embedding_backend,
        save_class_similarity_cache,
        top5_rows_from_ranking_payload,
        SUPPORTED_DATASETS,
        SUPPORTED_MODELS,
    )
    from dashboard.lib.augmentation_preview_utils import (
        aug_to_display,
        clear_viz_bank_cache,
        discover_openmix_bank_paths,
        load_openmix_bank_tensor,
        negatives_from_openmix_bank_tensor,
        openmix_bank_dataset_stem,
        resolve_openmix_bank_path,
        white_panel_like_tensor,
    )
    from dashboard.services.results.paths import resolve_result_path
    from study.known_layouts import (
        grouped_known_tokens_for_dataset,
        resolve_grouped_known_token,
        describe_grouped_known_token,
        describe_class_name,
    )
    from dashboard.services.results.loading import load_all_results

st.set_page_config(
    page_title="Data",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state["_dashboard_last_page_id"] = "data"

st.title("Data")
st.caption(
    "Inspect datasets, compare class samples, queue geometry jobs, and analyze data-geometry metrics."
)


def _imagenet_subset_counts(root: Path, pool: str) -> dict:
    out = {"train": 0, "test": 0, "train_classes": 0, "test_classes": 0}
    pool_root = root / pool
    for split in ("train", "test"):
        split_dir = pool_root / split
        if not split_dir.is_dir():
            continue
        class_dirs = [p for p in split_dir.iterdir() if p.is_dir()]
        out[f"{split}_classes"] = len(class_dirs)
        out[split] = sum(
            1
            for class_dir in class_dirs
            for img in class_dir.iterdir()
            if img.is_file() and img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
    return out


def _render_imagenet_subset_panel():
    with st.expander("ImageNet-64 subset", expanded=False):
        imagenet_root = PROJECT_ROOT / "data" / "imagenet"
        expected = {
            "v1000": {"train": 10000, "test": 33000, "train_classes": 10, "test_classes": 110},
            "v500": {"train": 55000, "test": 33000, "train_classes": 110, "test_classes": 110},
        }
        rows = []
        for pool in ("v1000", "v500"):
            counts = _imagenet_subset_counts(imagenet_root, pool)
            exp = expected[pool]
            complete = all(counts[k] == exp[k] for k in exp)
            rows.append({
                "Pool": pool,
                "Train images": counts["train"],
                "Expected train": exp["train"],
                "Test images": counts["test"],
                "Expected test": exp["test"],
                "Train classes": counts["train_classes"],
                "Test classes": counts["test_classes"],
                "Complete": complete,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        script_path = PROJECT_ROOT / "scripts" / "prepare_imagenet_subset.py"
        zip_path = Path(r"F:\imagenet-object-localization-challenge.zip")
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Verify source ZIP", key="imagenet_verify_zip"):
                cmd = [sys.executable, str(script_path), "--zip", str(zip_path), "--output", str(imagenet_root), "--verify-only"]
                proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), text=True, capture_output=True)
                if proc.returncode == 0:
                    st.code(proc.stdout[-4000:] or "Verification passed.")
                else:
                    st.error(proc.stderr[-4000:] or proc.stdout[-4000:] or f"Exit code {proc.returncode}")
        with col2:
            if st.button("Build v500", key="imagenet_build_v500"):
                cmd = [sys.executable, str(script_path), "--zip", str(zip_path), "--output", str(imagenet_root), "--pool", "v500", "--include-unknown-train"]
                subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
                st.info("Started ImageNet v500 subset build in the background.")
        with col3:
            if st.button("Build v1000", key="imagenet_build_v1000"):
                cmd = [sys.executable, str(script_path), "--zip", str(zip_path), "--output", str(imagenet_root), "--pool", "v1000"]
                subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
                st.info("Started ImageNet v1000 subset build in the background.")


_render_imagenet_subset_panel()

_DIVERSITY_TABLE_DIMS = [
    ("dataset_label", "Dataset"),
    ("split_label", "Split"),
    ("class_label", "Class"),
]
_DIVERSITY_DATASET_OPTIONS = [("cifar10-100", "CIFAR"), ("mnist-emnist", "MNIST"), ("imagenet", "ImageNet-64")]
_INTER_DATASET_TO_COMPUTE_KEY = {
    "cifar10": "cifar10",
    "cifar10-100": "cifar10-to-cifar100",
    "cifar10+cifar100": "cifar10-to-cifar100",
    "mnist": "mnist",
    "mnist-emnist": "mnist-to-emnist",
    "mnist+emnist": "mnist-to-emnist",
    "imagenet": "imagenet",
}
_INTER_ANCHOR_IDS = {
    "cifar10-to-cifar100": list(range(10)),
    "mnist-to-emnist": list(range(10)),
    "imagenet": list(range(10)),
}
_INTER_CANDIDATE_IDS = {
    "cifar10-to-cifar100": list(range(10, 110)),
    "mnist-to-emnist": list(range(10, 36)),
    "imagenet": list(range(10, 110)),
}
SEMANTIC_PAIRWISE_TARGET_SAMPLES = 250
SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES = 500
SEMANTIC_PAIRWISE_RNG_SEED = 0
SEMANTIC_INTER_CACHE_VERSION = "classifier_weight_projection_v3"
SEMANTIC_WITHIN_CACHE_VERSION = "within_pairwise_local_v2"
SEMANTIC_GEOMETRY_CACHE_VERSION = "twonn_density_purity_margin_positive_v3"
SEMANTIC_GEOMETRY_DENSITY_K = 10
SEMANTIC_GEOMETRY_PURITY_KS = (5, 10, 20)
SEMANTIC_GEOMETRY_MARGIN_K = 10
SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS = 128
SMALL_KNOWN_DATASETS = ["mnist", "fashion-mnist", "svhn", "cifar10"]
SIDEBAR_VIEW_OPTIONS = ("Task launcher", "Filter")
TASK_KIND_OPTIONS = ("custom_discriminative", "custom_ssl", "pretrained", "image")
TASK_KIND_LABELS = {
    "custom_discriminative": "Custom discriminative",
    "custom_ssl": "Custom SSL",
    "pretrained": "Pretrained emb",
    "image": "Image space",
}
CIFAR10_POOL_CLASSES = {
    "A": list(range(10)),
    "B": [2, 3, 4, 5, 6, 7],
    "C": [0, 1, 8, 9],
    "D": [1, 5, 9],
    "E": [0, 1, 5],
    "F": [3, 5, 9],
    "G": [4, 7, 9],
    "H": [3, 5],
    "I": [4, 7],
    "J": [0, 5],
    "K": [6, 8],
    "L": [1, 9],
    "M": [0, 1],
    "N": [1, 4],
    "O": [2, 3, 5],
    "P": [2, 4, 7],
    "Q": [0, 2, 5],
    "R": [2, 6, 8],
    "S": [1, 3, 5],
    "T": [1, 4, 7],
    "U": [1, 6, 8],
}
_CIFAR10_POOL_ORDER = {name: idx for idx, name in enumerate(CIFAR10_POOL_CLASSES.keys())}
IMAGENET_DUMMY_POOL_CLASSES = {
    "A": list(range(10)),
    "B": [4, 5],
    "C": [0, 9],
    "D": [1, 2],
    "E": [4, 5, 7],
    "F": [0, 9, 7],
    "G": [1, 2, 7],
    "H": [4, 5, 3],
    "I": [0, 9, 3],
    "J": [1, 2, 3],
}
_IMAGENET_POOL_ORDER = {name: idx for idx, name in enumerate(IMAGENET_DUMMY_POOL_CLASSES.keys())}
CIFAR10_CLASS_NAMES = {
    0: "airplane",
    1: "automobile",
    2: "bird",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "frog",
    7: "horse",
    8: "ship",
    9: "truck",
}
POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")
POSTHOC_SCORE_LABELS = {"mls": "MLS", "msp": "MSP", "energy": "Energy", "mds": "MDS"}
POSTHOC_SCORE_DEFAULTS = {"mls": True, "msp": True, "energy": True, "mds": False}
LARGE_VARIANT_MAX_PER_CLASS = {"1": 4800, "2": 2000, "3": 800, "4": 100}
IMAGE_TASK_METRIC_OPTIONS = [
    ("pixel_l1_to_mean", "Pixel L1 to class mean", "within"),
    ("fourier_lowfreq_l1", "Fourier low-freq L1", "within"),
    ("ssim_to_mean_diff", "SSIM difference to class mean", "within"),
    ("lab_hist_pair_distance", "LAB histogram pair distance", "within"),
    ("pixel_inter_l1", "Inter-class pixel L1", "inter"),
    ("fourier_inter_l1", "Inter-class Fourier L1", "inter"),
    ("ssim_inter_diff", "Inter-class SSIM difference", "inter"),
    ("lab_hist_inter_distance", "Inter-class LAB histogram", "inter"),
    ("neighborhood_density", "Neighborhood density", "geometry"),
    ("intrinsic_dimension_twonn", "Intrinsic dimension (TwoNN)", "geometry"),
    ("neighborhood_purity", "Neighborhood purity", "geometry"),
    ("class_margin", "Mean class margin", "geometry"),
]
SEMANTIC_TASK_METRIC_OPTIONS = [
    ("semantic_euclidean_to_centroid", "Semantic Euclidean to centroid", "within"),
    ("semantic_angular_to_centroid", "Semantic angular to centroid", "within"),
    ("semantic_pairwise_euclidean", "Global intra-class spread", "within"),
    ("semantic_local_nn_euclidean", "Local intra-class spread", "within"),
    ("semantic_pairwise_angular", "Semantic sampled pairwise angular", "within"),
    ("semantic_pairwise_projection", "Semantic sampled pairwise projection score", "within"),
    ("semantic_inter_euclidean", "Inter-class centroid Euclidean", "inter"),
    ("semantic_inter_angular", "Inter-class centroid angular", "inter"),
    ("semantic_inter_centroid_projection", "Inter-class centroid projection score", "inter"),
    ("semantic_inter_classifier_weight_projection", "Inter-class classifier weight projection score", "inter"),
    ("semantic_inter_pairwise_euclidean", "Inter-class sampled pairwise Euclidean", "inter"),
    ("semantic_inter_pairwise_angular", "Inter-class sampled pairwise angular", "inter"),
    ("semantic_inter_pairwise_projection", "Inter-class sampled pairwise projection score", "inter"),
    ("neighborhood_density", "Neighborhood density", "geometry"),
    ("intrinsic_dimension_twonn", "Intrinsic dimension (TwoNN)", "geometry"),
    ("neighborhood_purity", "Neighborhood purity", "geometry"),
    ("class_margin", "Mean class margin", "geometry"),
]


@st.cache_data(show_spinner=False)
def _cached_within_class_diversity(
    datadir_text: str,
    dataset_keys: tuple[str, ...],
    use_train: bool,
    max_images_per_class: int,
    fourier_low_freq_size: int,
    lab_bins_per_channel: int,
    lab_pair_samples: int,
    rng_seed: int,
):
    cache_key = {
        "dataset_keys": list(dataset_keys),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "fourier_low_freq_size": int(fourier_low_freq_size),
        "lab_bins_per_channel": int(lab_bins_per_channel),
        "lab_pair_samples": int(lab_pair_samples),
        "rng_seed": int(rng_seed),
    }
    cached = load_class_similarity_cache("image_within", cache_key)
    if cached is not None:
        return cached
    rows = compute_within_class_image_diversity(
        resolve_result_path(datadir_text),
        list(dataset_keys),
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        fourier_low_freq_size=fourier_low_freq_size,
        lab_bins_per_channel=lab_bins_per_channel,
        lab_pair_samples=lab_pair_samples,
        rng_seed=rng_seed,
    )
    save_class_similarity_cache("image_within", cache_key, rows)
    return rows


@st.cache_data(show_spinner=False)
def _cached_inter_class_image_diversity(
    datadir_text: str,
    dataset_key: str,
    use_train: bool,
    max_images_per_class: int,
    fourier_low_freq_size: int,
    lab_bins_per_channel: int,
):
    compute_dataset_key = _INTER_DATASET_TO_COMPUTE_KEY.get(str(dataset_key), str(dataset_key))
    cache_key = {
        "dataset_key": str(compute_dataset_key),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "fourier_low_freq_size": int(fourier_low_freq_size),
        "lab_bins_per_channel": int(lab_bins_per_channel),
    }
    cached = load_class_similarity_cache("image_inter", cache_key)
    if cached is not None:
        return cached
    rows = compute_inter_class_image_diversity(
        resolve_result_path(datadir_text),
        compute_dataset_key,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        fourier_low_freq_size=fourier_low_freq_size,
        lab_bins_per_channel=lab_bins_per_channel,
        anchor_class_ids=_INTER_ANCHOR_IDS.get(compute_dataset_key),
        candidate_class_ids=_INTER_CANDIDATE_IDS.get(compute_dataset_key),
    )
    save_class_similarity_cache("image_inter", cache_key, rows)
    return rows


def _cached_custom_model_runs(result_root_text: str):
    return discover_custom_model_runs(resolve_result_path(result_root_text))


@st.cache_resource(show_spinner=False)
def _cached_dino_backend():
    return load_dino_embedding_backend()


@st.cache_resource(show_spinner=False)
def _cached_custom_backend(run_dir_text: str, seed: int):
    return load_custom_model_embedding_backend(Path(run_dir_text), int(seed))


def _custom_run_may_have_unknown_head(run_dir_text: str) -> bool:
    parts = {p.lower() for p in Path(str(run_dir_text)).parts}
    text = str(run_dir_text).lower()
    return bool({"negative", "combined"} & parts) or "kplus1" in text


def _compute_semantic_geometric_metrics(*args, **kwargs):
    from geometric import data_metrics as diversity_metrics

    if not hasattr(diversity_metrics, "compute_semantic_geometric_metrics"):
        diversity_metrics = importlib.reload(diversity_metrics)
    return diversity_metrics.compute_semantic_geometric_metrics(*args, **kwargs)


def _compute_image_geometric_metrics(*args, **kwargs):
    from geometric import data_metrics as diversity_metrics

    if not hasattr(diversity_metrics, "compute_image_geometric_metrics"):
        diversity_metrics = importlib.reload(diversity_metrics)
    return diversity_metrics.compute_image_geometric_metrics(*args, **kwargs)


def _known_preset_label(token):
    if "/" not in str(token):
        return str(token)
    cf, variant = str(token).split("/", 1)
    n = cf.replace("_known", "")
    vd = "1" if variant == "variant1" else "2"
    return f"{n}KV{vd}"


def _known_preset_sort_key(token):
    cf = str(token).split("/", 1)[0]
    return int(cf.replace("_known", ""))


def _dd_clamp_multi_pills(state_key, options, default_if_empty):
    opts = list(options)
    if not opts:
        st.session_state[state_key] = []
        return
    opt_set = set(opts)
    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else list(opts)
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [o for o in cur if o in opt_set]
    st.session_state[state_key] = filtered if filtered else (list(default_if_empty) if default_if_empty else list(opts))


def _dd_selected_multi_values(state_key, fallback_options):
    opts = list(fallback_options)
    cur = st.session_state.get(state_key)
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    if not cur:
        return list(opts)
    cur_set = set(cur)
    return [o for o in opts if o in cur_set]


def _known_class_row_tokens(grouped_tokens):
    v1 = [t for t in grouped_tokens if str(t).endswith("/variant1")]
    v2 = [t for t in grouped_tokens if str(t).endswith("/variant2")]

    def nk(t):
        return _known_preset_sort_key(t)

    v1_19 = sorted([t for t in v1 if nk(t) <= 9], key=nk)
    v2_19 = sorted([t for t in v2 if nk(t) <= 9], key=nk)
    v1_big = sorted([t for t in v1 if nk(t) >= 50], key=nk)
    v2_big = sorted([t for t in v2 if nk(t) >= 50], key=nk)
    return v1_19, v2_19, v1_big, v2_big


def _clamp_known_row_selection(state_key, allowed_ordered):
    opts = list(allowed_ordered)
    if not opts:
        st.session_state[state_key] = []
        return
    opt_set = set(opts)
    cur = st.session_state.get(state_key)
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [x for x in cur if x in opt_set]
    st.session_state[state_key] = [x for x in opts if x in filtered]


def _sync_known_class_rows_from_main(main_list, row_defs):
    main_set = set(main_list or [])
    for key, opts in row_defs:
        if not opts:
            st.session_state[key] = []
            continue
        if st.session_state.get(key) is None:
            st.session_state[key] = [t for t in opts if t in main_set]
        _clamp_known_row_selection(key, opts)


def _merge_known_class_rows_to_main(canonical_order, grouped_tokens_set, row_keys):
    merged = []
    for key in row_keys:
        merged.extend(st.session_state.get(key) or [])
    seen = set()
    out = []
    for t in canonical_order:
        if t not in grouped_tokens_set:
            continue
        if t in merged and t not in seen:
            out.append(t)
            seen.add(t)
    st.session_state["config_known_classes_list"] = out


def _render_small_known_presets():
    st.caption("Set the small-dataset known presets here. The Home page reads the same session-state keys.")
    if "config_selected_datasets" not in st.session_state:
        st.session_state["config_selected_datasets"] = ["cifar10"]
    if "config_known_classes_list" not in st.session_state:
        st.session_state["config_known_classes_list"] = ["5_known/variant1"]

    selected_scale_datasets = [d for d in st.session_state.get("config_selected_datasets", []) if d in SMALL_KNOWN_DATASETS]
    if not selected_scale_datasets:
        selected_scale_datasets = ["cifar10"]
        st.session_state["config_selected_datasets"] = list(selected_scale_datasets)

    if _HAS_ST_PILLS:
        st.pills(
            "Small datasets",
            options=list(SMALL_KNOWN_DATASETS),
            selection_mode="multi",
            key="config_selected_datasets",
            format_func=lambda x: x.upper() if x != "fashion-mnist" else "FMNIST",
        )
    else:
        st.write("**Small datasets**")
        cols = st.columns(len(SMALL_KNOWN_DATASETS))
        current = set(st.session_state.get("config_selected_datasets", []))
        for idx, d in enumerate(SMALL_KNOWN_DATASETS):
            with cols[idx]:
                label = d.upper() if d != "fashion-mnist" else "FMNIST"
                selected = d in current
                if st.button(label, key=f"known_small_ds_{d}", type="primary" if selected else "secondary"):
                    sel = list(current)
                    if d in sel:
                        sel.remove(d)
                    else:
                        sel.append(d)
                    st.session_state["config_selected_datasets"] = [x for x in SMALL_KNOWN_DATASETS if x in sel]
                    st.rerun()

    selected_small = list(st.session_state.get("config_selected_datasets", [])) or ["cifar10"]
    st.caption(f"Selected: {', '.join(selected_small)}")

    grouped_tokens_set = set()
    for ds_name in selected_small:
        grouped_tokens_set.update(grouped_known_tokens_for_dataset(ds_name))

    canonical_order = (
        [f"{k}_known/variant1" for k in range(1, 10)]
        + ["50_known/variant1", "100_known/variant1"]
        + [f"{k}_known/variant2" for k in range(1, 10)]
        + ["50_known/variant2", "100_known/variant2"]
    )
    grouped_tokens = [t for t in canonical_order if t in grouped_tokens_set]
    if not grouped_tokens:
        st.info("No grouped presets are available for the selected datasets.")
        return

    kc_list = list(st.session_state.get("config_known_classes_list", []))
    valid = [x for x in kc_list if x in grouped_tokens_set]
    if valid != kc_list:
        st.session_state["config_known_classes_list"] = valid
        kc_list = valid

    st.caption("Use these pills to set the known preset selection used by Home sweeps.")
    v1_9, v2_9, v1_2050, v2_2050 = _known_class_row_tokens(grouped_tokens)
    row_keys = (
        "div_known_row_v1_1_9",
        "div_known_row_v2_1_9",
        "div_known_row_v1_20_50",
        "div_known_row_v2_20_50",
    )
    _sync_known_class_rows_from_main(kc_list, list(zip(row_keys, (v1_9, v2_9, v1_2050, v2_2050))))

    if _HAS_ST_PILLS:
        if v1_9:
            st.pills("Variant 1 (1-9)", options=v1_9, selection_mode="multi", key=row_keys[0], format_func=_known_preset_label)
        if v2_9:
            st.pills("Variant 2 (1-9)", options=v2_9, selection_mode="multi", key=row_keys[1], format_func=_known_preset_label)
        if v1_2050:
            st.pills("Variant 1 (20 / 50)", options=v1_2050, selection_mode="multi", key=row_keys[2], format_func=_known_preset_label)
        if v2_2050:
            st.pills("Variant 2 (20 / 50)", options=v2_2050, selection_mode="multi", key=row_keys[3], format_func=_known_preset_label)
    else:
        for key, label, tokens in (
            (row_keys[0], "Variant 1 (1-9)", v1_9),
            (row_keys[1], "Variant 2 (1-9)", v2_9),
            (row_keys[2], "Variant 1 (20 / 50)", v1_2050),
            (row_keys[3], "Variant 2 (20 / 50)", v2_2050),
        ):
            if not tokens:
                continue
            st.caption(label)
            cols = st.columns(min(4, len(tokens)))
            current = set(st.session_state.get(key, []))
            for idx, token in enumerate(tokens):
                with cols[idx % len(cols)]:
                    selected = token in current
                    if st.button(_known_preset_label(token), key=f"div_known_{key}_{token}", type="primary" if selected else "secondary"):
                        sel = list(current)
                        if token in sel:
                            sel.remove(token)
                        else:
                            sel.append(token)
                        st.session_state[key] = [x for x in tokens if x in sel]
                        st.rerun()

    _merge_known_class_rows_to_main(canonical_order, grouped_tokens_set, list(row_keys))
    st.caption(f"Selected: {', '.join(_known_preset_label(t) for t in st.session_state.get('config_known_classes_list', [])) or 'none'}")


@st.cache_data(show_spinner=False)
def _cached_semantic_within_class(
    datadir_text: str,
    dataset_key: str,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
    source_kind: str,
    run_dir_text: str,
    seed: int,
):
    backend = _cached_dino_backend() if source_kind == "dino" else _cached_custom_backend(run_dir_text, seed)
    backend_kind = str(backend.get("kind") or source_kind)
    cache_key = {
        "dataset_key": str(dataset_key),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "batch_size": int(batch_size),
        "source_kind": backend_kind,
        "pairwise_target_samples": int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES),
        "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
        "metrics_version": SEMANTIC_WITHIN_CACHE_VERSION,
    }
    if backend_kind != "dino":
        cache_key["run_dir"] = str(run_dir_text)
        cache_key["seed"] = int(seed)
    cached = load_class_similarity_cache("semantic_within", cache_key)
    if cached is not None:
        return cached
    rows = compute_semantic_within_class_diversity(
        resolve_result_path(datadir_text),
        dataset_key,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        batch_size=batch_size,
        backend=backend,
        pairwise_target_samples=int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES),
        pairwise_rng_seed=int(SEMANTIC_PAIRWISE_RNG_SEED),
    )
    save_class_similarity_cache("semantic_within", cache_key, rows)
    return rows


@st.cache_data(show_spinner=False)
def _cached_semantic_inter_class(
    datadir_text: str,
    dataset_key: str,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
    source_kind: str,
    run_dir_text: str,
    seed: int,
):
    compute_dataset_key = _INTER_DATASET_TO_COMPUTE_KEY.get(str(dataset_key), str(dataset_key))
    backend = _cached_dino_backend() if source_kind == "dino" else _cached_custom_backend(run_dir_text, seed)
    backend_kind = str(backend.get("kind") or source_kind)
    cache_key = {
        "dataset_key": str(compute_dataset_key),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "batch_size": int(batch_size),
        "source_kind": backend_kind,
        "pairwise_target_samples": int(SEMANTIC_PAIRWISE_TARGET_SAMPLES),
        "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
        "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
        "include_unknown_head": False,
    }
    if backend_kind != "dino":
        cache_key["run_dir"] = str(run_dir_text)
        cache_key["seed"] = int(seed)
    cache_key["include_unknown_head"] = False
    if source_kind == "dino":
        cached = load_class_similarity_cache("semantic_inter", cache_key)
        if cached is not None:
            return cached

    include_unknown_head = bool(source_kind != "dino" and backend.get("has_unknown_head") and compute_dataset_key == "cifar10-to-cifar100")
    cache_key["include_unknown_head"] = bool(include_unknown_head)
    cached = load_class_similarity_cache("semantic_inter", cache_key)
    if cached is not None:
        return cached
    extra_class_embeddings = None
    extra_class_names = None
    candidate_class_ids = _INTER_CANDIDATE_IDS.get(compute_dataset_key)
    if include_unknown_head and backend.get("unknown_head_vector") is not None:
        extra_class_embeddings = {110: backend["unknown_head_vector"]}
        extra_class_names = {110: "unknown head"}
        candidate_class_ids = list((candidate_class_ids or [])) + [110]
    rows = compute_semantic_inter_class_diversity(
        resolve_result_path(datadir_text),
        compute_dataset_key,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        batch_size=batch_size,
        backend=backend,
        anchor_class_ids=_INTER_ANCHOR_IDS.get(compute_dataset_key),
        candidate_class_ids=candidate_class_ids,
        pairwise_target_samples=int(SEMANTIC_PAIRWISE_TARGET_SAMPLES),
        pairwise_rng_seed=int(SEMANTIC_PAIRWISE_RNG_SEED),
        extra_class_embeddings=extra_class_embeddings,
        extra_class_names=extra_class_names,
    )
    save_class_similarity_cache("semantic_inter", cache_key, rows)
    return rows


@st.cache_data(show_spinner=False)
def _cached_semantic_geometry(
    datadir_text: str,
    dataset_key: str,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
):
    backend = _cached_dino_backend()
    cache_key = {
        "dataset_key": str(dataset_key),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "batch_size": int(batch_size),
        "source_kind": "dino",
        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        "margin_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
    }
    cached = load_class_similarity_cache("semantic_geometry", cache_key)
    if cached is not None:
        return cached
    rows = _compute_semantic_geometric_metrics(
        resolve_result_path(datadir_text),
        dataset_key,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        batch_size=batch_size,
        backend=backend,
        density_k=int(SEMANTIC_GEOMETRY_DENSITY_K),
        purity_ks=tuple(int(k) for k in SEMANTIC_GEOMETRY_PURITY_KS),
        margin_k=int(SEMANTIC_GEOMETRY_MARGIN_K),
        margin_anchor_samples_per_class=int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        margin_rng_seed=int(SEMANTIC_PAIRWISE_RNG_SEED),
    )
    save_class_similarity_cache("semantic_geometry", cache_key, rows)
    return rows


@st.cache_data(show_spinner=False)
def _cached_custom_semantic_geometry(
    datadir_text: str,
    dataset_key: str,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
    run_dir_text: str,
    seed: int,
):
    backend = _cached_custom_backend(run_dir_text, seed)
    backend_kind = str(backend.get("kind") or "custom")
    cache_key = {
        "dataset_key": str(dataset_key),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "batch_size": int(batch_size),
        "source_kind": backend_kind,
        "run_dir": str(run_dir_text),
        "seed": int(seed),
        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        "margin_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
    }
    cached = load_class_similarity_cache("semantic_geometry", cache_key)
    if cached is not None:
        return cached
    rows = _compute_semantic_geometric_metrics(
        resolve_result_path(datadir_text),
        dataset_key,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        batch_size=batch_size,
        backend=backend,
        density_k=int(SEMANTIC_GEOMETRY_DENSITY_K),
        purity_ks=tuple(int(k) for k in SEMANTIC_GEOMETRY_PURITY_KS),
        margin_k=int(SEMANTIC_GEOMETRY_MARGIN_K),
        margin_anchor_samples_per_class=int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        margin_rng_seed=int(SEMANTIC_PAIRWISE_RNG_SEED),
        include_intrinsic_dimension=True,
    )
    save_class_similarity_cache("semantic_geometry", cache_key, rows)
    return rows


@st.cache_data(show_spinner=False)
def _cached_image_geometry(
    datadir_text: str,
    dataset_key: str,
    use_train: bool,
    max_images_per_class: int,
):
    cache_key = {
        "dataset_key": str(dataset_key),
        "use_train": bool(use_train),
        "max_images_per_class": int(max_images_per_class),
        "source_kind": "image",
        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        "margin_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
    }
    cached = load_class_similarity_cache("image_geometry", cache_key)
    if cached is not None:
        return cached
    rows = _compute_image_geometric_metrics(
        resolve_result_path(datadir_text),
        dataset_key,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
        density_k=int(SEMANTIC_GEOMETRY_DENSITY_K),
        purity_ks=tuple(int(k) for k in SEMANTIC_GEOMETRY_PURITY_KS),
        margin_k=int(SEMANTIC_GEOMETRY_MARGIN_K),
        margin_anchor_samples_per_class=int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
        margin_rng_seed=int(SEMANTIC_PAIRWISE_RNG_SEED),
    )
    save_class_similarity_cache("image_geometry", cache_key, rows)
    return rows


def _diversity_sort_key(dim: str, value):
    if dim == "dataset_label":
        order = {"CIFAR-10": 0, "CIFAR-100": 1}
        return (order.get(str(value), 999), str(value))
    if dim == "split_label":
        order = {"Train": 0, "Test": 1}
        return (order.get(str(value), 999), str(value))
    if dim == "class_label":
        txt = str(value)
        head = txt.split(":", 1)[0].strip()
        if head.isdigit():
            return (int(head), txt)
        return (9999, txt)
    return (str(value),)


def _style_diversity_table(df: pd.DataFrame, id_col: str, numeric_df: pd.DataFrame, lower_is_better: bool = False):
    def _highlight(col: pd.Series):
        if col.name == id_col:
            return [""] * len(col)
        vals = pd.to_numeric(numeric_df[col.name], errors="coerce") if col.name in numeric_df.columns else pd.Series([None] * len(col))
        if vals.isna().all():
            return [""] * len(col)
        target = vals.min() if lower_is_better else vals.max()
        return ["font-weight: 700;" if pd.notna(v) and v == target else "" for v in vals]

    return df.style.apply(_highlight, axis=0)


def _build_diversity_tables(df: pd.DataFrame, value_col: str, row_dim: str, col_dim: str):
    work = df[df[value_col].notna()].copy()
    if work.empty:
        return []
    context_dims = [dim for dim, _ in _DIVERSITY_TABLE_DIMS if dim not in {row_dim, col_dim}]
    grouped = defaultdict(lambda: defaultdict(list))
    for row in work.to_dict("records"):
        ctx = tuple(row.get(dim) for dim in context_dims)
        grouped[ctx][(row.get(row_dim), row.get(col_dim))].append(row.get(value_col))

    out = []
    for ctx in sorted(grouped.keys(), key=lambda x: tuple(str(v) for v in x)):
        cell_map = grouped[ctx]
        row_vals = sorted({rk for rk, _ in cell_map.keys()}, key=lambda v: _diversity_sort_key(row_dim, v))
        col_vals = sorted({ck for _, ck in cell_map.keys()}, key=lambda v: _diversity_sort_key(col_dim, v))
        row_label = dict(_DIVERSITY_TABLE_DIMS)[row_dim]
        rows = []
        num_rows = []
        for row_val in row_vals:
            row_obj = {row_label: row_val}
            num_row = {row_label: row_val}
            for col_val in col_vals:
                vals = [float(v) for v in cell_map.get((row_val, col_val), []) if v is not None]
                if not vals:
                    row_obj[col_val] = "-"
                    num_row[col_val] = None
                    continue
                mean_val = float(pd.Series(vals, dtype=float).mean())
                row_obj[col_val] = f"{mean_val:.6f}"
                num_row[col_val] = mean_val
            rows.append(row_obj)
            num_rows.append(num_row)
        ctx_map = {dim: ctx[i] for i, dim in enumerate(context_dims)}
        out.append((ctx_map, pd.DataFrame(rows), pd.DataFrame(num_rows)))
    return out


def _diversity_context_header(ctx_map: dict[str, object]) -> str:
    label_map = dict(_DIVERSITY_TABLE_DIMS)
    parts = [f"{label_map[dim]}={ctx_map[dim]}" for dim in label_map if dim in ctx_map]
    return " | ".join(parts) if parts else "All matching rows"


def _render_diversity_tables(df: pd.DataFrame, metric_title: str, value_col: str, key_prefix: str):
    row_labels = [label for _, label in _DIVERSITY_TABLE_DIMS]
    label_to_dim = {label: dim for dim, label in _DIVERSITY_TABLE_DIMS}
    row_label = st.radio(
        "Row factor",
        options=row_labels,
        horizontal=True,
        key=f"{key_prefix}_row_factor",
    )
    row_dim = label_to_dim[row_label]
    col_options = [(dim, label) for dim, label in _DIVERSITY_TABLE_DIMS if dim != row_dim]
    col_label = st.radio(
        "Column factor",
        options=[label for _, label in col_options],
        horizontal=True,
        key=f"{key_prefix}_col_factor",
    )
    col_dim = next(dim for dim, label in col_options if label == col_label)

    st.caption(f"{metric_title}: rows = {row_label.lower()}, columns = {col_label.lower()}.")
    tables = _build_diversity_tables(df, value_col=value_col, row_dim=row_dim, col_dim=col_dim)
    if not tables:
        st.info("No diversity rows matched the current settings for this layout.")
        return

    if len(tables) > 1:
        headers = [_diversity_context_header(ctx_map) for ctx_map, _table_df, _numeric_df in tables]
        picked = st.selectbox("Context block", options=headers, key=f"{key_prefix}_context_pick")
        ctx_map, table_df, numeric_df = tables[headers.index(picked)]
    else:
        ctx_map, table_df, numeric_df = tables[0]

    st.markdown(_diversity_context_header(ctx_map))
    st.dataframe(
        _style_diversity_table(table_df, id_col=row_label, numeric_df=numeric_df, lower_is_better=False),
        use_container_width=True,
        hide_index=True,
    )


def _render_metric_pivot_table(df: pd.DataFrame, *, row_col: str, metric_col: str, value_col: str, title: str):
    if df.empty:
        st.info("No rows matched the current selection.")
        return
    pivot = (
        df.pivot_table(index=row_col, columns=metric_col, values=value_col, aggfunc="mean")
        .sort_index()
        .reset_index()
    )
    pivot.columns = [str(c) for c in pivot.columns]
    st.caption(title)
    st.dataframe(pivot, use_container_width=True, hide_index=True)


def _filter_geometry_payload(payload: dict, metric_prefixes: tuple[str, ...]) -> dict:
    if not metric_prefixes:
        return payload or {}
    prefixes = tuple(str(p) for p in metric_prefixes)

    def _keep_rows(rows):
        out = []
        for row in rows or []:
            key = str(row.get("metric_key") or "")
            if any(key.startswith(prefix) for prefix in prefixes):
                out.append(row)
        return out

    return {
        "summary_rows": _keep_rows((payload or {}).get("summary_rows") or []),
        "class_rows": _keep_rows((payload or {}).get("class_rows") or []),
        "pair_rows": _keep_rows((payload or {}).get("pair_rows") or []),
    }


def _render_semantic_geometry_tables(payload: dict, *, key_prefix: str, title: str = "Embedding Geometry", dataset_key: str = "cifar10-100"):
    summary_df = pd.DataFrame((payload or {}).get("summary_rows") or [])
    class_df = pd.DataFrame((payload or {}).get("class_rows") or [])
    pair_df = pd.DataFrame((payload or {}).get("pair_rows") or [])
    if summary_df.empty and class_df.empty and pair_df.empty:
        st.info("No embedding geometry rows are available.")
        return

    st.markdown(f"### {title}")
    if not summary_df.empty:
        summary_display = summary_df.copy()
        keep_cols = [
            "metric_label",
            "value_mean",
            "value_std",
            "value_min",
            "value_max",
            "aggregation_count",
        ]
        keep_cols = [c for c in keep_cols if c in summary_display.columns]
        summary_display = summary_display[keep_cols].rename(
            columns={
                "metric_label": "Metric",
                "value_mean": "Mean",
                "value_std": "Std",
                "value_min": "Min",
                "value_max": "Max",
                "aggregation_count": "Samples",
            }
        )
        st.caption("Dataset-level estimates over all selected embeddings.")
        st.dataframe(summary_display, use_container_width=True, hide_index=True)

    if class_df.empty:
        return
    metric_options = list(dict.fromkeys(class_df["metric_label"].dropna().astype(str).tolist()))
    if not metric_options:
        return
    selected_metrics = st.multiselect(
        "Class geometry metrics",
        options=metric_options,
        default=metric_options,
        key=f"{key_prefix}_geometry_metrics",
    )
    work = class_df[class_df["metric_label"].astype(str).isin(selected_metrics)].copy() if selected_metrics else class_df.iloc[0:0].copy()
    if work.empty:
        st.info("No class-level geometry metrics selected.")
        return
    pivot = (
        work.pivot_table(index="class_label", columns="metric_label", values="value_mean", aggfunc="mean")
        .sort_index(key=lambda s: s.map(lambda v: _diversity_sort_key("class_label", v)))
        .reset_index()
    )
    pivot.columns = [str(c) for c in pivot.columns]
    st.caption(
        "Class-level intrinsic dimension where available, neighborhood density, neighborhood purity, and mean class margin. "
        "Lower density distance means denser sampling; lower/more negative class margin means same-class samples are closer than sampled other-class samples."
    )
    st.dataframe(pivot, use_container_width=True, hide_index=True)

    if "class_index" in work.columns:
        pool_rows = []
        work_pool = work.copy()
        work_pool["class_index_int"] = pd.to_numeric(work_pool["class_index"], errors="coerce")
        for pool_name in _selected_pools(dataset_key):
            pool_classes = _pool_classes_for_dataset(pool_name, dataset_key)
            pool_df = work_pool[work_pool["class_index_int"].isin(pool_classes)].copy()
            if pool_df.empty:
                continue
            for metric_label, metric_df in pool_df.groupby("metric_label"):
                vals = pd.to_numeric(metric_df["value_mean"], errors="coerce").dropna()
                if vals.empty:
                    continue
                pool_rows.append(
                    {
                        "Pool": pool_name,
                        "Classes": _pool_members_label(pool_classes, dataset_key=dataset_key),
                        "Metric": str(metric_label),
                        "Pool average": float(vals.mean()),
                        "Class count": int(metric_df["class_index_int"].nunique()),
                    }
                )
        if pool_rows:
            st.markdown("#### Pool Geometry Summary")
            st.caption("Pool averages are computed from the class-level geometry rows above.")
            st.dataframe(pd.DataFrame(pool_rows), use_container_width=True, hide_index=True)

    if pair_df.empty:
        return
    margin_metric_keys = pair_df.get("metric_key", pd.Series(dtype=object)).astype(str)
    margin_rows = pair_df[margin_metric_keys.str.startswith(("class_margin_other_minus_same", "class_margin_same_minus_other"))].copy()
    if margin_rows.empty:
        return
    margin_rows["value_mean"] = pd.to_numeric(margin_rows["value_mean"], errors="coerce")
    margin_rows = margin_rows[margin_rows["value_mean"].notna()].copy()
    if margin_rows.empty:
        return

    st.markdown("#### Pairwise Class Margin Matrix")
    st.caption(
        "Rows are anchor classes and columns are comparison classes. "
        "Each cell is same-class k-neighbor distance minus sampled other-class distance; more negative is cleaner separation."
    )
    metric_labels = list(dict.fromkeys(margin_rows["metric_label"].dropna().astype(str).tolist()))
    selected_metric = metric_labels[0]
    if len(metric_labels) > 1:
        selected_metric = st.selectbox("Margin metric", options=metric_labels, key=f"{key_prefix}_margin_metric")
    work = margin_rows[margin_rows["metric_label"].astype(str) == str(selected_metric)].copy()
    matrix = (
        work.pivot_table(index="class_label", columns="other_class_label", values="value_mean", aggfunc="mean")
        .sort_index(key=lambda s: s.map(lambda v: _diversity_sort_key("class_label", v)))
    )
    if not matrix.empty:
        col_order = sorted(list(matrix.columns), key=lambda v: _diversity_sort_key("class_label", v))
        matrix = matrix[col_order].reset_index()
        matrix.columns = [str(c) for c in matrix.columns]
        st.dataframe(matrix, use_container_width=True, hide_index=True)

    pair_summary = (
        work.groupby("class_label", as_index=False)
        .agg(
            **{
                "Mean margin": ("value_mean", "mean"),
                "Best separated": ("value_mean", "min"),
                "Least separated": ("value_mean", "max"),
                "Pairs": ("other_class_label", "nunique"),
            }
        )
        .sort_values("Mean margin", ascending=True)
    )
    st.markdown("#### Class Margin Summary")
    st.dataframe(pair_summary, use_container_width=True, hide_index=True)


def _known_unknown_sets(dataset_key: str) -> tuple[set[int], set[int]]:
    compute_key = _known_unknown_dataset_key(dataset_key)
    return set(_INTER_ANCHOR_IDS.get(compute_key, list(range(10)))), set(_INTER_CANDIDATE_IDS.get(compute_key, []))


def _geometry_pair_scope(pair_df: pd.DataFrame, dataset_key: str, relation: str) -> pd.DataFrame:
    if pair_df.empty:
        return pair_df
    work = pair_df.copy()
    work["class_index_int"] = pd.to_numeric(work.get("class_index"), errors="coerce")
    work["other_class_index_int"] = pd.to_numeric(work.get("other_class_index"), errors="coerce")
    known_ids, unknown_ids = _known_unknown_sets(dataset_key)
    if relation == "known_unknown":
        return work[work["class_index_int"].isin(known_ids) & work["other_class_index_int"].isin(unknown_ids)].copy()
    return work[work["class_index_int"].isin(known_ids) & work["other_class_index_int"].isin(known_ids)].copy()


def _middle_rows(df: pd.DataFrame, score_col: str, n: int, *, ascending: bool) -> pd.DataFrame:
    ranked = df.sort_values(score_col, ascending=ascending).reset_index(drop=True)
    if ranked.empty:
        return ranked
    n = max(1, min(int(n), int(len(ranked))))
    start = max(0, (len(ranked) - n) // 2)
    return ranked.iloc[start : start + n].copy()


def _format_geometry_pair_rows(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["Anchor class"] = out.get("class_label", out.get("class_name", ""))
    out["Comparison class"] = out.get("other_class_label", out.get("other_class_name", ""))
    cols = ["Anchor class", "Comparison class", score_col]
    if "Pool" in out.columns:
        cols.insert(0, "Pool")
    display = out[[c for c in cols if c in out.columns]].rename(columns={score_col: "Score"})
    return display


def _render_ranked_geometry_pairs(
    pair_df: pd.DataFrame,
    *,
    score_col: str,
    lower_is_better: bool,
    key_prefix: str,
):
    if pair_df.empty:
        st.info("No class-pair rows are available for this metric and scope.")
        return
    control_cols = st.columns(3)
    with control_cols[0]:
        n_best = st.selectbox("Best N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_best_n")
    with control_cols[1]:
        n_worst = st.selectbox("Worst N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_worst_n")
    with control_cols[2]:
        n_middle = st.selectbox("Middle N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_middle_n")
    best = pair_df.sort_values(score_col, ascending=lower_is_better).head(int(n_best))
    worst = pair_df.sort_values(score_col, ascending=not lower_is_better).head(int(n_worst))
    middle = _middle_rows(pair_df, score_col, int(n_middle), ascending=lower_is_better)
    rank_tabs = st.tabs(["Best pairs", "Worst pairs", "Middle pairs"])
    with rank_tabs[0]:
        st.dataframe(_format_geometry_pair_rows(best, score_col), use_container_width=True, hide_index=True)
    with rank_tabs[1]:
        st.dataframe(_format_geometry_pair_rows(worst, score_col), use_container_width=True, hide_index=True)
    with rank_tabs[2]:
        st.dataframe(_format_geometry_pair_rows(middle, score_col), use_container_width=True, hide_index=True)


def _render_geometry_pool_summary(
    class_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    *,
    dataset_key: str,
    metric_kind: str,
    relation: str,
    score_col: str,
):
    if dataset_key != "cifar10-100":
        return
    rows = []
    if metric_kind == "purity" and relation == "within":
        work = class_df.copy()
        work["class_index_int"] = pd.to_numeric(work.get("class_index"), errors="coerce")
        for pool_name in _selected_pools():
            classes = CIFAR10_POOL_CLASSES.get(pool_name, [])
            sub = work[work["class_index_int"].isin(classes)]
            vals = pd.to_numeric(sub.get(score_col), errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append(
                {
                    "Pool": pool_name,
                    "Classes": _pool_members_label(classes),
                    "Average metric score": float(vals.mean()),
                    "Class count": int(sub["class_index_int"].nunique()),
                }
            )
    else:
        work = pair_df.copy()
        for pool_name in _selected_pools():
            classes = CIFAR10_POOL_CLASSES.get(pool_name, [])
            sub = work[work["class_index_int"].isin(classes)]
            if relation == "within":
                sub = sub[sub["other_class_index_int"].isin(classes)]
            vals = pd.to_numeric(sub.get(score_col), errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append(
                {
                    "Pool": pool_name,
                    "Classes": _pool_members_label(classes),
                    "Average metric score": float(vals.mean()),
                    "Pair count": int(len(vals)),
                }
            )
    if rows:
        st.markdown("#### Pool Summary")
        st.caption("Average metric score over the selected pool classes.")
        out = pd.DataFrame(rows)
        out["Pool"] = pd.Categorical(out["Pool"], categories=list(CIFAR10_POOL_CLASSES.keys()), ordered=True)
        st.dataframe(out.sort_values("Pool"), use_container_width=True, hide_index=True)


def _render_geometry_metric_scope_tables(
    payload: dict,
    *,
    dataset_key: str,
    metric_kind: str,
    relation: str,
    key_prefix: str,
    title: str,
):
    class_df = pd.DataFrame((payload or {}).get("class_rows") or [])
    pair_df = pd.DataFrame((payload or {}).get("pair_rows") or [])
    if metric_kind == "purity":
        class_prefix = "neighborhood_purity"
        pair_prefix = "neighborhood_neighbor_share"
        lower_is_better = False
        pair_title = "Neighbor-Share Pair Matrix"
        pair_caption = (
            "Rows are anchor classes and columns are comparison classes. "
            "Each cell is the share of an anchor class's k nearest neighbors that come from the comparison class; higher means stronger local mixing."
        )
        ranking_title = "Neighbor-Share Pair Rankings"
    else:
        class_prefix = pair_prefix = ("class_margin_other_minus_same", "class_margin_same_minus_other")
        lower_is_better = False
        pair_title = "Class-Margin Pair Matrix"
        pair_caption = (
            "Rows are anchor classes and columns are comparison classes. "
            "Each cell is sampled other-class distance minus same-class k-neighbor distance; larger is cleaner separation."
        )
        ranking_title = "Class-Margin Pair Rankings"
    if not class_df.empty and "metric_key" in class_df.columns:
        class_df = class_df[class_df["metric_key"].astype(str).str.startswith(class_prefix)].copy()
    if not pair_df.empty and "metric_key" in pair_df.columns:
        pair_df = pair_df[pair_df["metric_key"].astype(str).str.startswith(pair_prefix)].copy()
    if metric_kind != "purity" and not pair_df.empty and "metric_key" in pair_df.columns:
        has_new_margin = pair_df["metric_key"].astype(str).str.startswith("class_margin_other_minus_same").any()
        lower_is_better = not bool(has_new_margin)
        if not has_new_margin:
            pair_caption = (
                "Rows are anchor classes and columns are comparison classes. "
                "Each cell is same-class k-neighbor distance minus sampled other-class distance; more negative is cleaner separation."
            )
    pair_df = _geometry_pair_scope(pair_df, dataset_key, relation)
    k_values = sorted(
        {
            int(k)
            for k in pd.concat(
                [
                    pd.to_numeric(class_df.get("k", pd.Series(dtype=float)), errors="coerce"),
                    pd.to_numeric(pair_df.get("k", pd.Series(dtype=float)), errors="coerce"),
                ],
                ignore_index=True,
            ).dropna()
        }
    )
    if not k_values:
        st.info("No geometry rows are available for this metric.")
        return
    st.markdown(f"### {title}")
    k_tabs = st.tabs([f"k={k}" for k in k_values])
    for k, tab in zip(k_values, k_tabs):
        with tab:
            class_k = class_df[pd.to_numeric(class_df.get("k"), errors="coerce") == int(k)].copy() if not class_df.empty else class_df
            pair_k = pair_df[pd.to_numeric(pair_df.get("k"), errors="coerce") == int(k)].copy() if not pair_df.empty else pair_df
            class_k["value_mean"] = pd.to_numeric(class_k.get("value_mean"), errors="coerce") if not class_k.empty else pd.Series(dtype=float)
            pair_k["value_mean"] = pd.to_numeric(pair_k.get("value_mean"), errors="coerce") if not pair_k.empty else pd.Series(dtype=float)
            pair_k = pair_k[pair_k["value_mean"].notna()].copy() if not pair_k.empty else pair_k
            _render_geometry_pool_summary(
                class_k,
                pair_k,
                dataset_key=dataset_key,
                metric_kind=metric_kind,
                relation=relation,
                score_col="value_mean",
            )
            if relation == "within" and metric_kind == "purity" and not class_k.empty:
                pivot = (
                    class_k.pivot_table(index="class_label", columns="metric_label", values="value_mean", aggfunc="mean")
                    .sort_index(key=lambda s: s.map(lambda v: _diversity_sort_key("class_label", v)))
                    .reset_index()
                )
                pivot.columns = [str(c) for c in pivot.columns]
                st.markdown("#### Class Summary")
                st.caption("Same-class neighborhood purity. Higher is better.")
                st.dataframe(pivot, use_container_width=True, hide_index=True)
            if not pair_k.empty:
                st.markdown(f"#### {pair_title}")
                st.caption(pair_caption)
                matrix = (
                    pair_k.pivot_table(index="class_label", columns="other_class_label", values="value_mean", aggfunc="mean")
                    .sort_index(key=lambda s: s.map(lambda v: _diversity_sort_key("class_label", v)))
                )
                if not matrix.empty:
                    matrix = matrix[sorted(list(matrix.columns), key=lambda v: _diversity_sort_key("class_label", v))].reset_index()
                    matrix.columns = [str(c) for c in matrix.columns]
                    st.dataframe(matrix, use_container_width=True, hide_index=True)
                st.markdown(f"#### {ranking_title}")
                _render_ranked_geometry_pairs(
                    pair_k,
                    score_col="value_mean",
                    lower_is_better=lower_is_better,
                    key_prefix=f"{key_prefix}_k{k}",
                )
            elif metric_kind == "purity":
                st.info(
                    "No neighbor-share class-pair rows are available for this k/scope. "
                    "Rerun the geometry task with Neighborhood purity selected to populate pair rankings."
                )


_IMAGE_INTER_METRIC_SPECS = [
    {
        "key": "pixel_inter_l1",
        "label": "Pixel L1",
        "score_col": "value_mean",
        "metric_key": "pixel_inter_l1",
        "lower_is_closer": True,
    },
    {
        "key": "fourier_inter_l1",
        "label": "Fourier L1",
        "score_col": "value_mean",
        "metric_key": "fourier_inter_l1",
        "lower_is_closer": True,
    },
    {
        "key": "ssim_inter_diff",
        "label": "SSIM difference",
        "score_col": "value_mean",
        "metric_key": "ssim_inter_diff",
        "lower_is_closer": True,
    },
    {
        "key": "lab_hist_inter_distance",
        "label": "LAB histogram",
        "score_col": "value_mean",
        "metric_key": "lab_hist_inter_distance",
        "lower_is_closer": True,
    },
]
_SEMANTIC_INTER_METRIC_SPECS = [
    {
        "key": "semantic_inter_euclidean",
        "label": "Centroid Euclidean",
        "score_col": "euclidean_distance",
        "lower_is_closer": True,
    },
    {
        "key": "semantic_inter_angular",
        "label": "Centroid angular",
        "score_col": "angular_distance",
        "lower_is_closer": True,
    },
    {
        "key": "semantic_inter_centroid_projection",
        "label": "Centroid projection score",
        "score_col": "centroid_projection_score",
        "lower_is_closer": False,
    },
    {
        "key": "semantic_inter_classifier_weight_projection",
        "label": "Classifier weight projection score",
        "score_col": "classifier_weight_projection_score",
        "lower_is_closer": False,
    },
    {
        "key": "semantic_inter_pairwise_euclidean",
        "label": "Pairwise Euclidean",
        "score_col": "pairwise_euclidean_distance",
        "lower_is_closer": True,
    },
    {
        "key": "semantic_inter_pairwise_angular",
        "label": "Pairwise angular",
        "score_col": "pairwise_angular_distance",
        "lower_is_closer": True,
    },
    {
        "key": "semantic_inter_pairwise_projection",
        "label": "Pairwise projection score",
        "score_col": "pairwise_projection_score",
        "lower_is_closer": False,
    },
]


def _available_metric_specs(pair_df: pd.DataFrame, metric_specs: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        spec
        for spec in metric_specs
        if str(spec.get("score_col") or "") in pair_df.columns
    ]


def _compact_class_name(row: pd.Series, *, prefix: str = "") -> str:
    name = str(row.get(f"{prefix}class_name") or "").strip()
    if name:
        return name
    label = str(row.get(f"{prefix}class_label") or "").strip()
    return label.split(":", 1)[1].strip() if ":" in label else label


def _format_neighbor_items(rows: pd.DataFrame, score_col: str, n: int) -> str:
    items = []
    for _, row in rows.head(int(n)).iterrows():
        label = _compact_class_name(row, prefix="other_")
        score = pd.to_numeric(pd.Series([row.get(score_col)]), errors="coerce").iloc[0]
        if pd.isna(score):
            continue
        items.append(f"{label} ({float(score):.4g})")
    return ", ".join(items) if items else "-"


def _inter_candidate_filter(df: pd.DataFrame, dataset_key: str, *, allow_unknown_head: bool = False) -> pd.DataFrame:
    work = _with_class_index(df)
    if "other_class_index" in work.columns:
        work["other_class_index_int"] = pd.to_numeric(work["other_class_index"], errors="coerce")
    else:
        work["other_class_index_int"] = work.get("other_class_label", pd.Series(dtype=object)).map(_class_index_from_label)
    dataset_key_s = str(dataset_key)
    if dataset_key_s == "cifar100":
        return work[
            work["class_index_int"].between(0, 9, inclusive="both")
            & work["other_class_index_int"].between(10, 109, inclusive="both")
        ].copy()
    if dataset_key_s == "cifar10-to-cifar100" and allow_unknown_head:
        return work[
            work["class_index_int"].between(0, 9, inclusive="both")
            & work["other_class_index_int"].between(10, 110, inclusive="both")
        ].copy()
    if dataset_key_s == "cifar10-to-cifar100":
        return work[
            work["class_index_int"].between(0, 9, inclusive="both")
            & work["other_class_index_int"].between(10, 109, inclusive="both")
        ].copy()
    if dataset_key_s == "mnist-to-emnist":
        return work[
            work["class_index_int"].between(0, 9, inclusive="both")
            & work["other_class_index_int"].between(10, 35, inclusive="both")
        ].copy()
    return work[
        work["class_index_int"].between(0, 9, inclusive="both")
        & work["other_class_index_int"].between(0, 9, inclusive="both")
        & (work["class_index_int"] != work["other_class_index_int"])
    ].copy()


def _render_inter_metric_table(
    pair_df: pd.DataFrame,
    *,
    dataset_key: str,
    metric_spec: dict[str, object],
    n_closest: int,
    n_furthest: int,
    n_middle: int,
    n_global_closest: int,
    n_global_furthest: int,
    n_global_middle: int,
    sort_mode: str,
    allow_unknown_head: bool = False,
):
    score_col = str(metric_spec["score_col"])
    work = pair_df.copy()
    metric_key = metric_spec.get("metric_key")
    if metric_key and "metric_key" in work.columns:
        work = work[work["metric_key"] == metric_key].copy()
    work = _inter_candidate_filter(work, dataset_key, allow_unknown_head=allow_unknown_head)
    if work.empty or score_col not in work.columns:
        st.info("No pair rows matched this metric and dataset scope.")
        return
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work = work[work[score_col].notna()].copy()
    if work.empty:
        st.info("No numeric scores are available for this metric.")
        return

    lower_is_closer = bool(metric_spec.get("lower_is_closer", True))
    rows = []
    for class_idx, class_df in work.groupby("class_index_int"):
        class_df = class_df.sort_values(score_col, ascending=lower_is_closer)
        furthest_df = class_df.sort_values(score_col, ascending=not lower_is_closer)
        vals = pd.to_numeric(class_df[score_col], errors="coerce").dropna()
        label_row = class_df.iloc[0]
        mean_val = float(vals.mean()) if not vals.empty else None
        std_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0 if len(vals) == 1 else None
        rows.append(
            {
                "Train class": _compact_class_name(label_row),
                "Closest N": _format_neighbor_items(class_df, score_col, int(n_closest)),
                "Furthest N": _format_neighbor_items(furthest_df, score_col, int(n_furthest)),
                "Middle N": _format_neighbor_items(_middle_rows(class_df, score_col, int(n_middle), ascending=lower_is_closer), score_col, int(n_middle)),
                "Mean \u00b1 Std": "-" if mean_val is None else f"{mean_val:.4g} \u00b1 {0.0 if std_val is None else std_val:.4g}",
                "_mean_score": mean_val,
                "_std_score": std_val,
                "_class_index": int(class_idx),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        st.info("No class rankings are available.")
        return
    sorters = {
        "Class order": ["_class_index"],
        "Most isolated": ["_mean_score"],
        "Most ambiguous": ["_mean_score"],
        "Widest range": ["_std_score"],
    }
    if sort_mode == "Most isolated":
        out = out.sort_values(sorters[sort_mode], ascending=not lower_is_closer)
    elif sort_mode == "Most ambiguous":
        out = out.sort_values(sorters[sort_mode], ascending=lower_is_closer)
    elif sort_mode == "Widest range":
        out = out.sort_values(sorters[sort_mode], ascending=False)
    else:
        out = out.sort_values(sorters.get(sort_mode, ["_class_index"]), ascending=True)
    out = out.drop(columns=["_class_index", "_mean_score", "_std_score"])
    st.dataframe(out, use_container_width=True, hide_index=True)

    def _render_global_pairs(*, title: str, ascending: bool, n_rows: int):
        source = work.copy()
        if str(dataset_key) == "cifar10":
            pair_keys = source.apply(
                lambda row: tuple(sorted((int(row["class_index_int"]), int(row["other_class_index_int"])))),
                axis=1,
            )
            source = source.assign(_pair_key=pair_keys).drop_duplicates("_pair_key")
        pairs = source.sort_values(score_col, ascending=ascending).head(int(n_rows)).copy()
        if pairs.empty:
            return
        global_rows = pd.DataFrame(
            {
                "Rank": list(range(1, len(pairs) + 1)),
                "Train class": [_compact_class_name(row) for _, row in pairs.iterrows()],
                "Matched class": [_compact_class_name(row, prefix="other_") for _, row in pairs.iterrows()],
                "Score": [float(v) for v in pairs[score_col].tolist()],
            }
        )
        st.markdown(f"#### {title}")
        st.dataframe(global_rows, use_container_width=True, hide_index=True)

    _render_global_pairs(
        title="Global Closest Pairs",
        ascending=lower_is_closer,
        n_rows=int(n_global_closest),
    )
    _render_global_pairs(
        title="Global Furthest Pairs",
        ascending=not lower_is_closer,
        n_rows=int(n_global_furthest),
    )
    middle_pairs = _middle_rows(work, score_col, int(n_global_middle), ascending=lower_is_closer)
    if not middle_pairs.empty:
        global_rows = pd.DataFrame(
            {
                "Rank": list(range(1, len(middle_pairs) + 1)),
                "Train class": [_compact_class_name(row) for _, row in middle_pairs.iterrows()],
                "Matched class": [_compact_class_name(row, prefix="other_") for _, row in middle_pairs.iterrows()],
                "Score": [float(v) for v in middle_pairs[score_col].tolist()],
            }
        )
        st.markdown("#### Global Middle Pairs")
        st.dataframe(global_rows, use_container_width=True, hide_index=True)


def _render_inter_metric_correlation_table(
    pair_df: pd.DataFrame,
    *,
    dataset_key: str,
    metric_specs: list[dict[str, object]],
    allow_unknown_head: bool = False,
):
    work = _inter_candidate_filter(pair_df.copy(), dataset_key, allow_unknown_head=allow_unknown_head)
    if work.empty:
        return
    if str(dataset_key) == "cifar10":
        pair_keys = work.apply(
            lambda row: tuple(sorted((int(row["class_index_int"]), int(row["other_class_index_int"])))),
            axis=1,
        )
        work = work.assign(_pair_key=pair_keys).drop_duplicates("_pair_key")

    metric_cols: list[tuple[str, str]] = []
    for spec in metric_specs:
        score_col = str(spec.get("score_col") or "")
        if score_col and score_col in work.columns:
            work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
            metric_cols.append((str(spec.get("label") or score_col), score_col))
    if len(metric_cols) < 2:
        return

    spread_rows = []
    for label, col in metric_cols:
        vals = pd.to_numeric(work[col], errors="coerce").dropna()
        n = int(len(vals))
        if n == 0:
            continue
        mean_val = float(vals.mean())
        std_val = float(vals.std(ddof=1)) if n > 1 else 0.0
        min_val = float(vals.min())
        max_val = float(vals.max())
        median_val = float(vals.median())
        q25 = float(vals.quantile(0.25))
        q75 = float(vals.quantile(0.75))
        iqr = q75 - q25
        abs_mean = abs(mean_val)
        abs_median = abs(median_val)
        range_val = max_val - min_val
        spread_rows.append(
            {
                "Metric": label,
                "Mean": mean_val,
                "Median": median_val,
                "Std": std_val,
                "Min": min_val,
                "Max": max_val,
                "Range": range_val,
                "IQR": iqr,
                "IQR %": None if abs_median <= 1e-12 else 100.0 * iqr / abs_median,
                "Range %": None if abs_median <= 1e-12 else 100.0 * range_val / abs_median,
                "CV": None if abs_mean <= 1e-12 else std_val / abs_mean,
            }
        )

    rows = []
    for idx_a, (label_a, col_a) in enumerate(metric_cols):
        for label_b, col_b in metric_cols[idx_a + 1 :]:
            vals = work[[col_a, col_b]].dropna()
            n = int(len(vals))
            if n < 2 or vals[col_a].nunique(dropna=True) < 2 or vals[col_b].nunique(dropna=True) < 2:
                pearson = None
                spearman = None
            else:
                pearson = float(vals[col_a].corr(vals[col_b], method="pearson"))
                spearman = float(vals[col_a].corr(vals[col_b], method="spearman"))
            rows.append(
                {
                    "Metric A": label_a,
                    "Metric B": label_b,
                    "Pearson r": pearson,
                    "Spearman rho": spearman,
                    "|Spearman|": None if spearman is None else abs(spearman),
                }
            )
    corr_df = pd.DataFrame(rows)
    if corr_df.empty:
        return
    corr_df = corr_df.sort_values("|Spearman|", ascending=False, na_position="last")
    display_df = corr_df.copy()
    for col in ["Pearson r", "Spearman rho", "|Spearman|"]:
        display_df[col] = display_df[col].map(lambda v: "-" if pd.isna(v) else f"{float(v):.4f}")
    st.markdown("#### Metric Correlations")
    st.caption(
        "Correlations are computed across cached class-pair scores in the current inter-class scope. "
        "Projection scores use the raw higher-is-closer direction, so strong negative correlations can still indicate similar rankings to distance metrics."
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    spread_df = pd.DataFrame(spread_rows)
    if spread_df.empty:
        return
    spread_df = spread_df.sort_values("IQR %", ascending=False, na_position="last")
    spread_display = spread_df.copy()
    for col in ["Mean", "Median", "Std", "Min", "Max", "Range", "IQR"]:
        spread_display[col] = spread_display[col].map(lambda v: "-" if pd.isna(v) else f"{float(v):.4g}")
    for col in ["IQR %", "Range %"]:
        spread_display[col] = spread_display[col].map(lambda v: "-" if pd.isna(v) else f"{float(v):.2f}%")
    spread_display["CV"] = spread_display["CV"].map(lambda v: "-" if pd.isna(v) else f"{float(v):.4g}")
    st.markdown("#### Metric Spread")
    st.caption(
        "Spread is computed on each metric's class-pair score vector. IQR % is IQR divided by the median, "
        "so it is the most comparable robust spread column across metrics with different scales."
    )
    st.dataframe(spread_display, use_container_width=True, hide_index=True)


def _render_inter_class_rankings(
    pair_df: pd.DataFrame,
    *,
    dataset_key: str,
    metric_specs: list[dict[str, object]],
    key_prefix: str,
    allow_unknown_head: bool = False,
):
    if pair_df.empty:
        st.info("No inter-class pair rows available.")
        return
    available_specs = _available_metric_specs(pair_df, metric_specs)
    if not available_specs:
        st.info("No metric score columns are available for these inter-class pair rows.")
        return
    control_cols = st.columns(5)
    with control_cols[0]:
        n_closest = st.selectbox("Closest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_closest_n")
    with control_cols[1]:
        n_furthest = st.selectbox("Furthest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_furthest_n")
    with control_cols[2]:
        n_middle = st.selectbox("Middle N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_middle_n")
    with control_cols[3]:
        n_global_closest = st.selectbox("Global closest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_global_closest_n")
    with control_cols[4]:
        n_global_furthest = st.selectbox("Global furthest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_global_furthest_n")
    n_global_middle = n_middle
    with st.container():
        sort_mode = st.selectbox(
            "Sort rows",
            ["Class order", "Most ambiguous", "Most isolated", "Widest range"],
            key=f"{key_prefix}_sort",
        )
    tabs = st.tabs([str(spec["label"]) for spec in available_specs])
    if str(dataset_key) == "mnist-to-emnist":
        anchor_label = "MNIST digit"
        target_label = "EMNIST letter classes"
    else:
        anchor_label = "CIFAR-10 train"
        target_label = "CIFAR-100 classes" if str(dataset_key) in ("cifar100", "cifar10-to-cifar100") else "other CIFAR-10 classes"
    if allow_unknown_head and str(dataset_key) == "cifar10-to-cifar100":
        target_label = "CIFAR-100 classes + unknown head"
    for spec, tab in zip(available_specs, tabs):
        with tab:
            closeness_rule = "lower score means closer" if bool(spec.get("lower_is_closer", True)) else "higher score means closer"
            st.caption(
                f"Each row anchors one {anchor_label} class. Closest and furthest lists are ranked against {target_label}; "
                f"{closeness_rule}."
            )
            _render_inter_metric_table(
                pair_df,
                dataset_key=dataset_key,
                metric_spec=spec,
                n_closest=int(n_closest),
                n_furthest=int(n_furthest),
                n_middle=int(n_middle),
                n_global_closest=int(n_global_closest),
                n_global_furthest=int(n_global_furthest),
                n_global_middle=int(n_global_middle),
                sort_mode=str(sort_mode),
                allow_unknown_head=allow_unknown_head,
            )
    _render_inter_metric_correlation_table(
        pair_df,
        dataset_key=dataset_key,
        metric_specs=available_specs,
        allow_unknown_head=allow_unknown_head,
    )


def _pool_variant_label(variant: str) -> str:
    labels = {
        "1": "Variant 1 (4800/class)",
        "2": "Variant 2 (2000/class)",
        "3": "Variant 3 (800/class)",
        "4": "Variant 4 (100/class)",
        "v1000": "v1000 (1000/class)",
        "v500": "v500 (500/class)",
    }
    return labels.get(str(variant), f"Variant {variant}")


def _selected_pool_variants() -> list[str]:
    selected = [str(v) for v in st.session_state.get("sim_filter_pool_variants", []) if str(v)]
    if not selected:
        selected = ["1", "2", "3", "4", "v1000", "v500"]
    return sorted(set(selected), key=lambda v: int(v) if str(v).isdigit() else (5 if str(v) == "v1000" else 6 if str(v) == "v500" else 999))


def _selected_pools(dataset_key: str = "cifar10-100") -> list[str]:
    is_imagenet = str(dataset_key).strip().lower() == "imagenet"
    pool_map = IMAGENET_DUMMY_POOL_CLASSES if is_imagenet else CIFAR10_POOL_CLASSES
    selected = [str(v).upper() for v in st.session_state.get("sim_filter_pools", []) if str(v)]
    valid = set(pool_map)
    selected = [v for v in selected if v in valid]
    if not selected:
        selected = list(pool_map.keys())
    return sorted(set(selected), key=lambda v: _pool_sort_key(v))


def _pool_classes_for_dataset(pool_name: str, dataset_key: str) -> list[int]:
    if str(dataset_key).strip().lower() == "imagenet":
        return list(IMAGENET_DUMMY_POOL_CLASSES.get(str(pool_name).upper(), []))
    return list(CIFAR10_POOL_CLASSES.get(str(pool_name).upper(), []))


def _selected_knownness_scores() -> list[str]:
    selected = [str(v) for v in st.session_state.get("sim_filter_knownness_scores", []) if str(v)]
    valid = set(POSTHOC_SCORE_NAMES)
    selected = [v for v in selected if v in valid]
    if not selected:
        selected = [s for s in POSTHOC_SCORE_NAMES if POSTHOC_SCORE_DEFAULTS.get(s, True)]
    return selected


def _selected_model_scope(model_options: list[str]) -> str:
    scope = str(st.session_state.get("sim_filter_model_scope", "Overall") or "Overall")
    valid = {"Overall", *{str(m) for m in model_options if str(m)}}
    return scope if scope in valid else "Overall"


def _custom_result_model_options(custom_runs: list[dict[str, object]]) -> list[str]:
    return sorted({str(r.get("model")) for r in custom_runs if str(r.get("model") or "").strip()})


def _pool_distance_scope(
    pair_df: pd.DataFrame,
    *,
    allow_unknown_head: bool = False,
) -> pd.DataFrame:
    if pair_df.empty:
        return pd.DataFrame()
    work = _with_class_index(pair_df)
    if "other_class_index" in work.columns:
        work["other_class_index_int"] = pd.to_numeric(work["other_class_index"], errors="coerce")
    else:
        work["other_class_index_int"] = work.get("other_class_label", pd.Series(dtype=object)).map(_class_index_from_label)
    upper = 110 if allow_unknown_head else 109
    return work[
        work["class_index_int"].between(0, 9, inclusive="both")
        & work["other_class_index_int"].between(10, upper, inclusive="both")
    ].copy()


def _pool_distance_rows_for_metric(
    pair_df: pd.DataFrame,
    *,
    metric_spec: dict[str, object],
    allow_unknown_head: bool = False,
    dataset_key: str = "cifar10-100",
) -> pd.DataFrame:
    score_col = str(metric_spec["score_col"])
    lower_is_closer = bool(metric_spec.get("lower_is_closer", True))
    work = _pool_distance_scope(pair_df, allow_unknown_head=allow_unknown_head)
    metric_key = metric_spec.get("metric_key")
    if metric_key and "metric_key" in work.columns:
        work = work[work["metric_key"] == metric_key].copy()
    if work.empty or score_col not in work.columns:
        return pd.DataFrame()
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work = work[work[score_col].notna()].copy()
    if work.empty:
        return pd.DataFrame()

    rows = []
    for pool_name in _selected_pools(dataset_key):
        classes = _pool_classes_for_dataset(pool_name, dataset_key)
        pool_df = work[work["class_index_int"].isin(classes)].copy()
        if pool_df.empty:
            continue
        for other_idx, other_df in pool_df.groupby("other_class_index_int"):
            vals = pd.to_numeric(other_df[score_col], errors="coerce").dropna()
            if vals.empty:
                continue
            ranked = other_df.loc[vals.index].copy()
            ranked[score_col] = vals
            selected = ranked.sort_values(score_col, ascending=lower_is_closer).iloc[0]
            rows.append(
                {
                    "Pool": pool_name,
                    "Classes": _pool_members_label(classes, dataset_key=dataset_key),
                    "Known classes": int(pool_df["class_index_int"].nunique()),
                    "Matched class": _compact_class_name(selected, prefix="other_"),
                    "Matched class index": int(other_idx),
                    "Pool class used": _compact_class_name(selected),
                    "Pool class index used": int(selected["class_index_int"]),
                    "Score": float(selected[score_col]),
                    "Pool member scores": int(len(vals)),
                }
            )
    return pd.DataFrame(rows)


def _render_pool_metric_table(
    pair_df: pd.DataFrame,
    *,
    metric_spec: dict[str, object],
    n_closest: int,
    n_furthest: int,
    n_middle: int = 5,
    n_global_closest: int = 5,
    n_global_furthest: int = 5,
    n_global_middle: int = 5,
    sort_mode: str,
    allow_unknown_head: bool = False,
    dataset_key: str = "cifar10-100",
):
    pooled = _pool_distance_rows_for_metric(
        pair_df,
        metric_spec=metric_spec,
        allow_unknown_head=allow_unknown_head,
        dataset_key=dataset_key,
    )
    if pooled.empty:
        st.info("No pool-to-unknown rows matched this metric.")
        return

    selected_scores = tuple(_selected_knownness_scores())
    perf = _cached_pool_performance_by_pool(selected_scores=selected_scores)
    lower_is_closer = bool(metric_spec.get("lower_is_closer", True))
    rows = []
    for pool_name, pool_df in pooled.groupby("Pool"):
        pool_df = pool_df.sort_values("Score", ascending=lower_is_closer)
        furthest_df = pool_df.sort_values("Score", ascending=not lower_is_closer)
        vals = pd.to_numeric(pool_df["Score"], errors="coerce").dropna()
        mean_val = float(vals.mean()) if not vals.empty else None
        std_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0 if len(vals) == 1 else None
        rows.append(
            {
                "Pool": pool_name,
                "Classes": str(pool_df.iloc[0]["Classes"]),
                "Closest N": _format_neighbor_items(
                    pool_df.rename(columns={"Matched class": "other_class_name", "Score": "_score"}),
                    "_score",
                    int(n_closest),
                ),
                "Furthest N": _format_neighbor_items(
                    furthest_df.rename(columns={"Matched class": "other_class_name", "Score": "_score"}),
                    "_score",
                    int(n_furthest),
                ),
                "Middle N": _format_neighbor_items(
                    _middle_rows(pool_df, "Score", int(n_middle), ascending=lower_is_closer).rename(columns={"Matched class": "other_class_name", "Score": "_score"}),
                    "_score",
                    int(n_middle),
                ),
                "Diversity (mean +/- std)": "-" if mean_val is None else f"{mean_val:.4g} +/- {0.0 if std_val is None else std_val:.4g}",
                "CSA": None,
                "AUROC (%)": None,
                "_mean_score": mean_val,
                "_std_score": std_val,
                "_pool_sort": _pool_sort_key(pool_name),
            }
        )
    out = pd.DataFrame(rows)
    if not perf.empty:
        out = out.merge(perf, on="Pool", how="left", suffixes=("", "_perf"))
        if "CSA_perf" in out.columns:
            out["CSA"] = out["CSA_perf"].combine_first(out["CSA"])
            out = out.drop(columns=["CSA_perf"])
        if "AUROC (%)_perf" in out.columns:
            out["AUROC (%)"] = out["AUROC (%)_perf"].combine_first(out["AUROC (%)"])
            out = out.drop(columns=["AUROC (%)_perf"])
    if out.empty:
        st.info("No pool rankings are available.")
        return
    if sort_mode == "Most isolated":
        out = out.sort_values("_mean_score", ascending=not lower_is_closer)
    elif sort_mode == "Most ambiguous":
        out = out.sort_values("_mean_score", ascending=lower_is_closer)
    elif sort_mode == "Widest range":
        out = out.sort_values("_std_score", ascending=False)
    else:
        out = out.sort_values("_pool_sort", ascending=True)
    desired_cols = [
        "Pool",
        "Classes",
        "CSA",
        "AUROC (%)",
        "Diversity (mean +/- std)",
        "Closest N",
        "Furthest N",
        "Middle N",
    ]
    out = out[[c for c in desired_cols if c in out.columns] + [c for c in out.columns if c not in desired_cols and not c.startswith("_")]]
    st.dataframe(
        out.drop(columns=["_mean_score", "_std_score", "_pool_sort"], errors="ignore"),
        use_container_width=True,
        hide_index=True,
    )

    def _render_global(*, title: str, ascending: bool, n_rows: int):
        pairs = pooled.sort_values("Score", ascending=ascending).head(int(n_rows)).copy()
        if pairs.empty:
            return
        global_payload = {
            "Rank": list(range(1, len(pairs) + 1)),
            "Pool": pairs["Pool"].tolist(),
            "Classes": pairs["Classes"].tolist(),
            "Matched unknown class": pairs["Matched class"].tolist(),
            "Score": [float(v) for v in pairs["Score"].tolist()],
        }
        if "Pool class used" in pairs.columns:
            global_payload["Pool class used"] = pairs["Pool class used"].tolist()
        global_rows = pd.DataFrame(global_payload)
        st.markdown(f"#### {title}")
        st.dataframe(global_rows, use_container_width=True, hide_index=True)

    _render_global(title="Global Closest Pool-Class Pairs", ascending=lower_is_closer, n_rows=int(n_global_closest))
    _render_global(title="Global Furthest Pool-Class Pairs", ascending=not lower_is_closer, n_rows=int(n_global_furthest))
    middle_pairs = _middle_rows(pooled, "Score", int(n_global_middle), ascending=lower_is_closer)
    if not middle_pairs.empty:
        global_payload = {
            "Rank": list(range(1, len(middle_pairs) + 1)),
            "Pool": middle_pairs["Pool"].tolist(),
            "Classes": middle_pairs["Classes"].tolist(),
            "Matched unknown class": middle_pairs["Matched class"].tolist(),
            "Score": [float(v) for v in middle_pairs["Score"].tolist()],
        }
        if "Pool class used" in middle_pairs.columns:
            global_payload["Pool class used"] = middle_pairs["Pool class used"].tolist()
        st.markdown("#### Global Middle Pool-Class Pairs")
        st.dataframe(pd.DataFrame(global_payload), use_container_width=True, hide_index=True)


def _render_pool_distance_rankings(
    pair_df: pd.DataFrame,
    *,
    metric_specs: list[dict[str, object]],
    key_prefix: str,
    variant: str,
    allow_unknown_head: bool = False,
    variant_specific: bool = False,
    n_closest: int | None = None,
    n_furthest: int | None = None,
    n_global_closest: int | None = None,
    n_global_furthest: int | None = None,
    sort_mode: str | None = None,
    dataset_key: str = "cifar10-100",
):
    if pair_df.empty:
        st.info("No pool-to-unknown pair rows available.")
        return
    if not variant_specific:
        st.caption(
            "This metric family is computed from fixed image/class data, so variants share the same pool membership; "
            "the variant tab keeps the view aligned with experiment pool variants."
        )
    if n_closest is None or n_furthest is None or n_global_closest is None or n_global_furthest is None or sort_mode is None:
        control_cols = st.columns(4)
        with control_cols[0]:
            n_closest = st.selectbox("Closest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_v{variant}_closest_n")
        with control_cols[1]:
            n_furthest = st.selectbox("Furthest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_v{variant}_furthest_n")
        with control_cols[2]:
            n_global_closest = st.selectbox("Global closest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_v{variant}_global_closest_n")
        with control_cols[3]:
            n_global_furthest = st.selectbox("Global furthest N", [3, 5, 10, 20], index=1, key=f"{key_prefix}_v{variant}_global_furthest_n")
        sort_mode = st.selectbox(
            "Sort rows",
            ["Pool order", "Most ambiguous", "Most isolated", "Widest range"],
            key=f"{key_prefix}_v{variant}_sort",
        )
    metric_tabs = st.tabs([str(spec["label"]) for spec in metric_specs])
    for spec, tab in zip(metric_specs, metric_tabs):
        with tab:
            closeness_rule = "lower score means closer" if bool(spec.get("lower_is_closer", True)) else "higher score means closer"
            st.caption(f"Each row anchors one known pool and ranks unknown classes; {closeness_rule}.")
            _render_pool_metric_table(
                pair_df,
                metric_spec=spec,
                n_closest=int(n_closest),
                n_furthest=int(n_furthest),
                n_global_closest=int(n_global_closest),
                n_global_furthest=int(n_global_furthest),
                sort_mode=str(sort_mode),
                allow_unknown_head=allow_unknown_head,
                dataset_key=dataset_key,
            )


def _class_index_from_label(label) -> int | None:
    txt = str(label or "").strip()
    head = txt.split(":", 1)[0].strip()
    if head.lstrip("-").isdigit():
        return int(head)
    return None


def _with_class_index(df: pd.DataFrame, label_col: str = "class_label") -> pd.DataFrame:
    out = df.copy()
    if "class_index" in out.columns:
        out["class_index_int"] = pd.to_numeric(out["class_index"], errors="coerce")
    else:
        out["class_index_int"] = out[label_col].map(_class_index_from_label)
    return out


def _class_display_name_for_dataset(dataset_key: str, class_idx: int) -> str:
    ds = str(dataset_key or "").strip().lower()
    if ds == "imagenet":
        return describe_class_name("imagenet", int(class_idx))
    return CIFAR10_CLASS_NAMES.get(int(class_idx), str(int(class_idx)))


def _pool_members_label(classes: list[int], dataset_key: str = "cifar10-100") -> str:
    return ", ".join(f"{i}: {_class_display_name_for_dataset(dataset_key, int(i))}" for i in classes)


def _pool_sort_key(pool_name: str) -> tuple[int, str]:
    text = str(pool_name or "").strip().upper()
    if text in _CIFAR10_POOL_ORDER:
        return (0, _CIFAR10_POOL_ORDER[text], text)
    if text in _IMAGENET_POOL_ORDER:
        return (1, _IMAGENET_POOL_ORDER[text], text)
    return (2, text)


def _pool_members_label_for_pools(pool_names: list[str], dataset_key: str = "cifar10-100") -> str:
    classes: list[int] = []
    seen: set[int] = set()
    for pool_name in pool_names:
        for cls in _pool_classes_for_dataset(str(pool_name), dataset_key):
            if cls not in seen:
                seen.add(cls)
                classes.append(cls)
    return _pool_members_label(classes, dataset_key=dataset_key)


def _parse_pool_folder_token(known_folder: str):
    token = str(known_folder or "").replace("\\", "/").split("/", 1)[0]
    m = re.match(r"^pool_(Full|[A-Za-z])((?:v)?[1-9]\d*)$", token, flags=re.IGNORECASE)
    if not m:
        known_match = re.match(r"^Known_([0-9_]+)$", token)
        if not known_match:
            return None, None
        try:
            known_classes = tuple(sorted(int(x) for x in known_match.group(1).split("_") if x != ""))
        except ValueError:
            return None, None
        reverse = {tuple(sorted(v)): k for k, v in CIFAR10_POOL_CLASSES.items()}
        pool_base = reverse.get(known_classes)
        return (pool_base, "1") if pool_base else (None, None)
    pool_base = m.group(1)
    if pool_base.lower() == "full":
        pool_base = "A"
    else:
        pool_base = pool_base.upper()
    return pool_base, m.group(2)


@st.cache_data(show_spinner=False)
def _cached_pool_result_summary(
    result_root_text: str = str(PROJECT_ROOT / "results" / "main_experiments" / "large"),
    selected_scores: tuple[str, ...] = ("mls", "msp", "energy"),
) -> pd.DataFrame:
    data = load_all_results(result_root_text) or {}
    rows = []
    selected_scores = tuple(s for s in selected_scores if s in POSTHOC_SCORE_NAMES)
    if not selected_scores:
        selected_scores = tuple(s for s in POSTHOC_SCORE_NAMES if POSTHOC_SCORE_DEFAULTS.get(s, True))
    for cfg_key, key_metrics in data.items():
        model, optimizer, epochs, batch_size, cd_lr, weight_decay, momentum = cfg_key
        for (method, dataset, known_folder), metrics in key_metrics.items():
            if str(dataset) not in {"cifar10-100", "imagenet"}:
                continue
            pool_base, pool_version = _parse_pool_folder_token(known_folder)
            if pool_base is None:
                continue
            auroc_values = []
            for score_name in selected_scores:
                auroc_values.extend(pd.to_numeric(pd.Series(metrics.get(f"auroc_{score_name}", [])), errors="coerce").dropna().tolist())
            auroc_vals = pd.to_numeric(pd.Series(auroc_values), errors="coerce").dropna()
            csa_vals = pd.to_numeric(pd.Series(metrics.get("cs_accuracy", [])), errors="coerce").dropna()
            if auroc_vals.empty and csa_vals.empty:
                continue
            rows.append(
                {
                    "Pool": pool_base,
                    "Pool variant": pool_version or "1",
                    "Method": str(method),
                    "Model": model,
                    "Optimizer": optimizer,
                    "Epochs": epochs,
                    "Batch size": batch_size,
                    "LR": cd_lr,
                    "Weight decay": weight_decay,
                    "Momentum": momentum,
                    "AUROC": float(auroc_vals.mean() * 100.0) if not auroc_vals.empty else None,
                    "CSA": float(csa_vals.mean()) if not csa_vals.empty else None,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Pool", "Pool variant", "Method", "Model", "Optimizer", "Epochs", "Batch size", "LR", "Weight decay", "Momentum", "AUROC", "CSA"])
    out = pd.DataFrame(rows)
    out = out.groupby(["Pool", "Pool variant", "Method", "Model"], as_index=False).agg({"AUROC": "mean", "CSA": "mean"})
    out["Pool"] = pd.Categorical(out["Pool"], categories=list(CIFAR10_POOL_CLASSES.keys()) + list(IMAGENET_DUMMY_POOL_CLASSES.keys()), ordered=True)
    out["Pool variant"] = pd.Categorical(out["Pool variant"], categories=["1", "2", "3", "4", "v1000", "v500"], ordered=True)
    out = out.sort_values(["Pool", "Pool variant", "Method", "Model"]).reset_index(drop=True)
    return out


def _cached_pool_performance_by_pool(
    result_root_text: str = str(PROJECT_ROOT / "results" / "main_experiments" / "large"),
    selected_scores: tuple[str, ...] = ("mls", "msp", "energy"),
) -> pd.DataFrame:
    summary = _cached_pool_result_summary(result_root_text, selected_scores)
    if summary.empty:
        return pd.DataFrame(columns=["Pool", "CSA", "AUROC (%)"])

    pool_opts = [str(x) for x in summary.get("Pool", pd.Series(dtype=object)).dropna().astype(str).tolist()]
    variant_opts = [str(x) for x in summary.get("Pool variant", pd.Series(dtype=object)).dropna().astype(str).tolist()]
    method_opts = [str(x) for x in summary.get("Method", pd.Series(dtype=object)).dropna().astype(str).tolist()]

    selected_pools = set(_dd_selected_multi_values("sim_filter_pools", pool_opts))
    selected_variants = set(_dd_selected_multi_values("sim_filter_pool_variants", variant_opts))
    selected_methods = set(_dd_selected_multi_values("sim_filter_methods", method_opts))
    model_opts = [str(x) for x in summary.get("Model", pd.Series(dtype=object)).dropna().astype(str).tolist()]
    model_scope = _selected_model_scope(model_opts)
    if selected_pools:
        summary = summary[summary["Pool"].astype(str).isin(selected_pools)]
    if selected_variants:
        summary = summary[summary["Pool variant"].astype(str).isin(selected_variants)]
    if selected_methods:
        summary = summary[summary["Method"].astype(str).isin(selected_methods)]
    if model_scope != "Overall":
        summary = summary[summary["Model"].astype(str) == model_scope]
    if summary.empty:
        return pd.DataFrame(columns=["Pool", "CSA", "AUROC (%)"])

    perf = summary.groupby("Pool", as_index=False)[["CSA", "AUROC"]].mean()
    perf = perf.rename(columns={"AUROC": "AUROC (%)"})
    return perf


def _pool_intra_method_display(method: str) -> str:
    s = str(method or "").strip().lower()
    if s in {"none", "basic", "originals"}:
        return "Basic"
    if s in {"pos", "positive", "pair:rand-augment", "rand-augment"}:
        return "Positive"
    if s in {"negative", "openmix_bank"}:
        return "Negative"
    if s in {"combined", "openmix_bank_ra"}:
        return "Combined"
    return str(method or "").strip() or "Unknown"


def _pool_intra_same_class_multiplier(method_display: str) -> int:
    return 2 if str(method_display) in {"Positive", "Combined"} else 1


def _pool_variant_sample_cap(variant: str) -> float | None:
    value = {"v1000": 1000, "v500": 500}.get(str(variant), LARGE_VARIANT_MAX_PER_CLASS.get(str(variant)))
    return None if value is None else float(value)


def _render_pool_intra_diversity(
    df: pd.DataFrame,
    *,
    value_col: str = "value_mean",
    key_prefix: str = "pool_intra",
):
    if df.empty or value_col not in df.columns:
        return
    work = _with_class_index(df)
    work = work[work["class_index_int"].between(0, 9, inclusive="both")].copy()
    if work.empty:
        return
    rows = []
    for pool_name, classes in CIFAR10_POOL_CLASSES.items():
        pool_df = work[work["class_index_int"].isin(classes)]
        if pool_df.empty:
            continue
        for metric_label, metric_df in pool_df.groupby("metric_label"):
            vals = pd.to_numeric(metric_df[value_col], errors="coerce").dropna()
            if vals.empty:
                continue
            sample_counts = pd.to_numeric(metric_df.get("sample_count", pd.Series(dtype=float)), errors="coerce").dropna()
            base_samples = float(sample_counts.mean()) if not sample_counts.empty else 1.0
            rows.append(
                {
                    "Pool": pool_name,
                    "Classes": _pool_members_label(classes),
                    "Metric": metric_label,
                    "Mean per-sample diversity": float(vals.mean()),
                    "Base samples/class": base_samples,
                    "Class count": int(metric_df["class_index_int"].nunique()),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return
    selected_scores = tuple(_selected_knownness_scores())
    summary = _cached_pool_result_summary(selected_scores=selected_scores)
    selected_method_displays: set[str] = set()
    if not summary.empty:
        summary = summary.copy()
        summary["Pool variant"] = summary["Pool variant"].astype(str)
        summary["Method display"] = summary["Method"].map(_pool_intra_method_display)
        summary["Variant samples/class"] = summary["Pool variant"].map(_pool_variant_sample_cap)
        summary["Same-class multiplier"] = summary["Method display"].map(_pool_intra_same_class_multiplier)
        summary["Effective samples/class"] = summary["Variant samples/class"] * summary["Same-class multiplier"]
        pool_opts = [str(x) for x in summary.get("Pool", pd.Series(dtype=object)).dropna().astype(str).tolist()]
        variant_opts = [str(x) for x in summary.get("Pool variant", pd.Series(dtype=object)).dropna().astype(str).tolist()]
        method_opts = [str(x) for x in summary.get("Method", pd.Series(dtype=object)).dropna().astype(str).tolist()]
        selected_pools = set(_dd_selected_multi_values("sim_filter_pools", pool_opts))
        selected_variants = set(_dd_selected_multi_values("sim_filter_pool_variants", variant_opts))
        selected_methods = set(_dd_selected_multi_values("sim_filter_methods", method_opts))
        model_scope = _selected_model_scope([str(x) for x in summary.get("Model", pd.Series(dtype=object)).dropna().astype(str).tolist()])
        if selected_pools:
            summary = summary[summary["Pool"].astype(str).isin(selected_pools)]
        if selected_variants:
            summary = summary[summary["Pool variant"].astype(str).isin(selected_variants)]
        if selected_methods:
            summary = summary[summary["Method"].astype(str).isin(selected_methods)]
        if model_scope != "Overall":
            summary = summary[summary["Model"].astype(str) == model_scope]
        selected_method_displays = set(summary.get("Method display", pd.Series(dtype=object)).dropna().astype(str).tolist())
        if not summary.empty:
            out = out.merge(summary, on="Pool", how="left")
    out["Method display"] = out.get("Method display", pd.Series(["Basic"] * len(out), index=out.index)).fillna("Basic")
    out["Effective samples/class"] = pd.to_numeric(
        out.get("Effective samples/class", pd.Series(dtype=float)),
        errors="coerce",
    )
    out["Effective samples/class"] = out["Effective samples/class"].fillna(
        pd.to_numeric(out.get("Base samples/class", pd.Series(1.0, index=out.index)), errors="coerce").fillna(1.0)
    )
    out["Overall diversity score"] = (
        pd.to_numeric(out["Mean per-sample diversity"], errors="coerce")
        * pd.to_numeric(out["Effective samples/class"], errors="coerce")
    )
    st.markdown("#### Within-Known Intra-Pool Overall Diversity")
    st.caption(
        "Overall diversity is count-sensitive: mean per-class spread multiplied by the effective same-class samples. "
        "Positive counts original plus augmented same-class samples; negative-only methods do not add same-class samples."
    )
    if out.empty:
        st.info("No pool diversity rows available.")
        return
    metric_options = list(dict.fromkeys(out["Metric"].dropna().astype(str).tolist()))
    selected_summary_metric = None
    if metric_options:
        selected_summary_metric = st.radio(
            "Pool summary metric",
            options=metric_options,
            horizontal=True,
            key=f"{key_prefix}_overall_summary_metric",
        )
        out = out[out["Metric"].astype(str) == str(selected_summary_metric)].copy()
        if out.empty:
            st.info("No pool diversity rows are available for the selected summary metric.")
            return

    def _build_group_table(group_col: str, group_order: list[str]) -> pd.DataFrame | None:
        work_tab = out.copy()
        if group_col not in work_tab.columns:
            return None
        work_tab = work_tab[work_tab[group_col].notna()].copy()
        if work_tab.empty:
            return None
        work_tab[group_col] = work_tab[group_col].astype(str)
        order_set = set(work_tab[group_col].tolist())
        order = [str(x) for x in group_order if str(x) in order_set]
        if not order:
            order = sorted(work_tab[group_col].dropna().unique().tolist())
        rows_out = []
        for group_value in order:
            grp = work_tab[work_tab[group_col] == group_value].copy()
            if grp.empty:
                continue
            metric_table = grp.pivot_table(
                index=group_col,
                columns="Metric",
                values="Overall diversity score",
                aggfunc="mean",
            ).reset_index()
            metric_cols = [c for c in metric_table.columns if c != group_col]
            if selected_summary_metric is not None and selected_summary_metric in metric_cols:
                metric_table = metric_table.rename(columns={selected_summary_metric: "Overall diversity score"})
                metric_cols = ["Overall diversity score"]
            if "AUROC" in grp.columns:
                stats = grp.groupby(group_col, as_index=False)[["AUROC", "CSA"]].mean()
                metric_table = metric_table.merge(stats, on=group_col, how="left")
                metric_table = metric_table.rename(columns={"AUROC": "AUROC (%)"})
            if "Effective samples/class" in grp.columns:
                sample_stats = grp.groupby(group_col, as_index=False)["Effective samples/class"].mean()
                metric_table = metric_table.merge(sample_stats, on=group_col, how="left")
            pool_names = sorted(set(grp["Pool"].astype(str).tolist()), key=lambda v: _pool_sort_key(v))
            class_label = _pool_members_label_for_pools(pool_names)
            class_count = len({c for p in pool_names for c in CIFAR10_POOL_CLASSES.get(p, [])})
            metric_table["Class count"] = class_count
            metric_table["Classes"] = class_label
            if "CSA" in metric_table.columns:
                desired_cols = [group_col] + metric_cols + ["CSA"]
            else:
                desired_cols = [group_col] + metric_cols
            if "AUROC (%)" in metric_table.columns:
                desired_cols += ["AUROC (%)"]
            if "Effective samples/class" in metric_table.columns:
                desired_cols += ["Effective samples/class"]
            desired_cols += ["Class count", "Classes"]
            metric_table = metric_table[[c for c in desired_cols if c in metric_table.columns]]
            if group_col == "Method display" and "Method display" in metric_table.columns:
                metric_table = metric_table.rename(columns={"Method display": "Method"})
            rows_out.append(metric_table)
        if not rows_out:
            return None
        return pd.concat(rows_out, ignore_index=True)

    pool_tab, variant_tab, method_tab = st.tabs(["Pool", "Pool variant", "Method"])
    with pool_tab:
        table = _build_group_table("Pool", list(CIFAR10_POOL_CLASSES.keys()))
        if table is None:
            st.info("No pool data available.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)
    with variant_tab:
        table = _build_group_table("Pool variant", ["1", "2", "3", "4"])
        if table is None:
            st.info("No pool variant data available.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)
    with method_tab:
        method_order = [m for m in ["Basic", "Positive"] if not selected_method_displays or m in selected_method_displays]
        method_out = out[out["Method display"].isin(method_order)].copy()
        original_out = out
        out = method_out
        table = _build_group_table("Method display", method_order)
        out = original_out
        if table is None:
            st.info("No Basic/Positive method data available.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)


def _known_unknown_distance_frames(pair_df: pd.DataFrame, *, metric_family: str, allow_unknown_head: bool = False):
    if pair_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    work = _with_class_index(pair_df)
    if "other_class_index" in work.columns:
        work["other_class_index_int"] = pd.to_numeric(work["other_class_index"], errors="coerce")
    else:
        work["other_class_index_int"] = work.get("other_class_label", pd.Series(dtype=object)).map(_class_index_from_label)
    work = work[
        work["class_index_int"].between(0, 9, inclusive="both")
        & work["other_class_index_int"].between(10, 110 if allow_unknown_head else 109, inclusive="both")
    ].copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()

    if metric_family == "image":
        value_cols = [("value_mean", "Distance")]
        metric_col = "metric_label"
    else:
        value_cols = [("angular_distance", "Angular"), ("euclidean_distance", "Euclidean")]
        metric_col = None

    class_rows = []
    for class_idx, class_df in work.groupby("class_index_int"):
        base = {
            "Class": f"{int(class_idx)}: {_cifar10_display_name(int(class_idx))}",
            "CIFAR-100 classes compared": int(class_df["other_class_index_int"].nunique()),
        }
        if allow_unknown_head and (class_df["other_class_index_int"] == 110).any():
            unknown_df = class_df[class_df["other_class_index_int"] == 110]
            if metric_col:
                for metric_label, metric_df in unknown_df.groupby(metric_col):
                    vals = pd.to_numeric(metric_df[value_cols[0][0]], errors="coerce").dropna()
                    if not vals.empty:
                        base[f"Mean distance to unknown head ({metric_label})"] = float(vals.mean())
            else:
                for col, label in value_cols:
                    vals = pd.to_numeric(unknown_df[col], errors="coerce").dropna()
                    if not vals.empty:
                        base[f"Mean {label} to unknown head"] = float(vals.mean())
        if metric_col:
            for metric_label, metric_df in class_df.groupby(metric_col):
                vals = pd.to_numeric(metric_df[value_cols[0][0]], errors="coerce").dropna()
                if not vals.empty:
                    class_rows.append({**base, "Metric": metric_label, "Mean distance to CIFAR-100 unknown": float(vals.mean())})
        else:
            row = dict(base)
            for col, label in value_cols:
                vals = pd.to_numeric(class_df[col], errors="coerce").dropna()
                row[f"Mean {label} to CIFAR-100 unknown"] = float(vals.mean()) if not vals.empty else None
            class_rows.append(row)

    pool_rows = []
    for pool_name, classes in CIFAR10_POOL_CLASSES.items():
        pool_df = work[work["class_index_int"].isin(classes)]
        if pool_df.empty:
            continue
        base = {
            "Pool": pool_name,
            "Classes": _pool_members_label(classes),
            "CIFAR-100 classes compared": int(pool_df["other_class_index_int"].nunique()),
        }
        if allow_unknown_head and (pool_df["other_class_index_int"] == 110).any():
            unknown_df = pool_df[pool_df["other_class_index_int"] == 110]
            if metric_col:
                for metric_label, metric_df in unknown_df.groupby(metric_col):
                    vals = pd.to_numeric(metric_df[value_cols[0][0]], errors="coerce").dropna()
                    if not vals.empty:
                        base[f"Mean distance to unknown head ({metric_label})"] = float(vals.mean())
            else:
                for col, label in value_cols:
                    vals = pd.to_numeric(unknown_df[col], errors="coerce").dropna()
                    if not vals.empty:
                        base[f"Mean {label} to unknown head"] = float(vals.mean())
        if metric_col:
            for metric_label, metric_df in pool_df.groupby(metric_col):
                vals = pd.to_numeric(metric_df[value_cols[0][0]], errors="coerce").dropna()
                if not vals.empty:
                    pool_rows.append({**base, "Metric": metric_label, "Mean distance to CIFAR-100 unknown": float(vals.mean())})
        else:
            row = dict(base)
            for col, label in value_cols:
                vals = pd.to_numeric(pool_df[col], errors="coerce").dropna()
                row[f"Mean {label} to CIFAR-100 unknown"] = float(vals.mean()) if not vals.empty else None
            pool_rows.append(row)

    class_out = pd.DataFrame(class_rows)
    pool_out = pd.DataFrame(pool_rows)
    if metric_col and not class_out.empty:
        class_out = class_out.pivot_table(
            index=["Class", "CIFAR-100 classes compared"],
            columns="Metric",
            values="Mean distance to CIFAR-100 unknown",
            aggfunc="mean",
        ).reset_index()
        pool_out = pool_out.pivot_table(
            index=["Pool", "Classes", "CIFAR-100 classes compared"],
            columns="Metric",
            values="Mean distance to CIFAR-100 unknown",
            aggfunc="mean",
        ).reset_index()
    return class_out, pool_out


def _dataset_tabs(dataset_keys: list[str]):
    if len(dataset_keys) == 1:
        return [(dataset_keys[0], None)]
    tabs = st.tabs([dict(_DIVERSITY_DATASET_OPTIONS).get(k, k) for k in dataset_keys])
    return list(zip(dataset_keys, tabs))


def _cifar10_class_only(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = _with_class_index(df)
    if "class_index_int" not in work.columns:
        return work
    return work[work["class_index_int"].between(0, 9, inclusive="both")].copy()


NEGATIVE_BANK_DATASET_OPTIONS = [
    ("cifar10", "CIFAR-10"),
    ("cifar100", "CIFAR-100"),
    ("mnist", "MNIST"),
    ("emnist", "EMNIST Letters"),
    ("imagenet", "ImageNet-64"),
]


def _negative_bank_log_dir() -> Path:
    return DASHBOARD_DIR / "runtime" / "openmix_banks"


def _negative_bank_launch(
    dataset: str,
    *,
    action: str,
    max_grabcut: int,
    num_versions: int,
    grid_size: int,
) -> tuple[Path, list[str]]:
    log_dir = _negative_bank_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    slug = openmix_bank_dataset_stem(dataset)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{slug}_{action}_{ts}.log"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "dataloading.precompute_openmix_banks",
        "--datasets",
        str(dataset),
        "--datadir",
        str(PROJECT_ROOT / "data"),
        "--openmix-max-grabcut",
        str(int(max_grabcut)),
        "--openmix-bank-num-versions",
        str(int(num_versions)),
        "--grid-size",
        str(int(grid_size)),
        "--permutation-path",
        str(PROJECT_ROOT / "data" / "openmix_neg_banks" / "permutations.pt"),
    ]
    if str(dataset).strip().lower() == "imagenet":
        cmd.extend(["--bank-dtype", "float16"])
    if action == "recompute":
        cmd.append("--force")
    return log_path, cmd


def _launch_negative_bank_job(
    dataset: str,
    *,
    action: str,
    max_grabcut: int,
    num_versions: int,
    grid_size: int,
) -> tuple[Path, list[str]]:
    log_path, cmd = _negative_bank_launch(
        dataset,
        action=action,
        max_grabcut=max_grabcut,
        num_versions=num_versions,
        grid_size=grid_size,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log_path, "a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    st.session_state["negative_bank_last_launch"] = {
        "dataset": dataset,
        "action": action,
        "log_path": str(log_path),
        "pid": int(proc.pid) if proc.pid is not None else None,
        "cmd": cmd,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    clear_viz_bank_cache()
    return log_path, cmd


SIM_QUEUE_RUNTIME_DIR = DASHBOARD_DIR / "runtime" / "similarity_queues"


def _sim_slot_filename(kind: str) -> str:
    suffix = str(kind).strip()
    names = {
        ".state.json": "state.json",
        ".progress.json": "progress.json",
        ".log": "queue.log",
        ".launch.py": "launch.py",
        ".launch.bat": "launch.bat",
        ".train.bat": "train.bat",
    }
    if suffix in names:
        return names[suffix]
    if suffix.startswith("."):
        return suffix[1:]
    return suffix


def _sim_slot_path(slot_index: int, kind: str) -> Path:
    return SIM_QUEUE_RUNTIME_DIR / f"q{slot_index + 1}" / _sim_slot_filename(kind)


def _sim_legacy_slot_path(slot_index: int, kind: str) -> Path:
    suffix = str(kind).strip()
    if suffix.startswith("."):
        return PROJECT_ROOT / f".dashboard_similarity_q{slot_index + 1}{suffix}"
    return PROJECT_ROOT / f".dashboard_similarity_q{slot_index + 1}_{suffix}"


def _sim_migrate_legacy_slot_files() -> None:
    for slot_index in range(4):
        for kind in (".state.json", ".progress.json", ".log", ".launch.py", ".launch.bat", ".train.bat"):
            old_path = _sim_legacy_slot_path(slot_index, kind)
            new_path = _sim_slot_path(slot_index, kind)
            if not old_path.is_file() or new_path.exists():
                continue
            try:
                new_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_path), str(new_path))
            except Exception:
                pass


def _sim_read_json(path: Path | None):
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _sim_write_json(path: Path | None, payload) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        pass


def _sim_parse_iso_dt(text: str | None):
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text))
    except Exception:
        return None


def _sim_pid_alive(pid) -> bool:
    try:
        pid_i = int(pid)
    except Exception:
        return False
    if pid_i <= 0:
        return False
    if psutil is not None:
        try:
            return psutil.pid_exists(pid_i)
        except Exception:
            pass
    try:
        os.kill(pid_i, 0)
        return True
    except Exception:
        return False


def _ensure_sim_slots():
    _sim_migrate_legacy_slot_files()
    normalized = []
    for i in range(4):
        normalized.append(
            {
                "queue_label": _SIM_QUEUE_LABELS[i],
                "state_path": str(_sim_slot_path(i, ".state.json")),
                "progress_path": str(_sim_slot_path(i, ".progress.json")),
                "log_path": str(_sim_slot_path(i, ".log")),
                "launcher_path": str(_sim_slot_path(i, ".launch.py")),
            }
        )
    st.session_state["_sim_slots"] = normalized


def _sim_slot_state(slot: dict) -> dict:
    state = _sim_read_json(Path(slot.get("state_path") or "")) or {}
    status = str(state.get("status") or "idle").strip().lower()
    pid = state.get("pid")
    started_at = _sim_parse_iso_dt(state.get("started_at"))
    if status in {"launching", "running"}:
        alive = _sim_pid_alive(pid)
        if not alive:
            age = (datetime.now() - started_at).total_seconds() if started_at else 0.0
            if status == "launching" and age < 120.0:
                pass
            else:
                status = "failed"
                state.setdefault("ended_at", datetime.now().isoformat(timespec="seconds"))
                state.setdefault("error", "Job process is no longer running.")
    state["status"] = status
    return state


def _sim_job_busy(state: dict) -> bool:
    return str(state.get("status") or "idle").lower() in {"launching", "running"}


def _sim_any_running_job() -> bool:
    slots = st.session_state.get("_sim_slots", [])
    for slot in slots:
        if _sim_job_busy(_sim_slot_state(slot)):
            return True
    return False


def _poll_running_job():
    if _sim_any_running_job():
        try:
            from streamlit_autorefresh import st_autorefresh

            st_autorefresh(interval=4000, key="dataset_analysis_autorefresh")
        except Exception:
            pass


_HAS_ST_PILLS = getattr(st, "pills", None) is not None


def _sim_clamp_multi_pills(state_key, options, default_if_empty):
    opts = list(options)
    if not opts:
        return
    opt_set = set(opts)
    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [o for o in cur if o in opt_set]
    if not filtered:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
    else:
        st.session_state[state_key] = filtered


def _sim_clamp_multi_pills_ordered(state_key, options, default_if_empty):
    _sim_clamp_multi_pills(state_key, options, default_if_empty)
    opts = list(options)
    if not opts:
        return
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return
    opt_set = set(cur)
    ordered = [o for o in opts if o in opt_set]
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


def _sim_clamp_multi_pills_float(state_key, options, default_if_empty):
    opts = list(options)
    if not opts:
        return

    def nearest(v):
        fv = float(v)
        for o in opts:
            fo = float(o)
            if abs(fo - fv) <= 1e-9 * max(1.0, abs(fo)):
                return o
        return None

    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = []
    for x in cur:
        n = nearest(x)
        if n is not None and n not in filtered:
            filtered.append(n)
    if not filtered:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
    else:
        st.session_state[state_key] = filtered


def _sim_clamp_multi_pills_float_ordered(state_key, options, default_if_empty):
    _sim_clamp_multi_pills_float(state_key, options, default_if_empty)
    opts = list(options)
    if not opts:
        return
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return

    def nearest(v):
        fv = float(v)
        for o in opts:
            fo = float(o)
            if abs(fo - fv) <= 1e-9 * max(1.0, abs(fo)):
                return o
        return None

    ordered = []
    for o in opts:
        if any(nearest(x) == o for x in cur):
            ordered.append(o)
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


_SIM_SEED_OPTS = [1, 2, 3, 4, 5, 6]
_SIM_EPOCH_PRESETS = [1, 20, 100]
_SIM_LR_FIXED_OPTIONS = [0.1, 0.05, 0.01, 0.001, 0.0001]
_SIM_WEIGHT_DECAY_OPTIONS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
_SIM_BATCH_SIZE_OPTIONS = [16, 32, 64, 128, 256]
_SIM_MOMENTUM_OPTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
_SIM_OPT_PRESETS = ["sgd", "adamw"]
_SIM_DATASET_SCALE_OPTIONS = ("small", "large")
_SIM_DATASET_DISPLAY = {
    "mnist": "MNIST",
    "mnist-emnist": "MNIST + Letters",
    "mnist+emnist": "MNIST + EMNIST Letters",
    "fashion-mnist": "Fashion-MNIST",
    "cifar10": "CIFAR-10",
    "cifar10-100": "CIFAR",
    "cifar10+cifar100": "CIFAR-10 + CIFAR-100",
    "imagenet": "ImageNet-64",
}

# Fixed paths / device for dashboard runs (no sidebar fields).
SIM_FIXED_DATADIR = "./data"
SIM_FIXED_RESULT_DIR = "similarity_result"
SIM_FIXED_EVAL_BATCH_SIZE = 256

# Local similarity slots (labels align with Home sidebar `QUEUE_LABELS`).
_SIM_QUEUE_LABELS = (
    "Queue 1 - Custom disc",
    "Queue 2 - Custom SSL",
    "Queue 3 - DINO",
    "Queue 4 - Image space",
)
_SIM_FIXED_QUEUE_BY_TASK = {
    "custom_discriminative": 0,
    "custom_ssl": 1,
    "pretrained": 2,
    "image": 3,
}
_SIM_FIXED_QUEUE_CAPTIONS = {
    "custom_discriminative": "Queue 1: custom discriminative embeddings",
    "custom_ssl": "Queue 2: custom SSL embeddings",
    "pretrained": "Queue 3: DINO/pretrained embedding metrics",
    "image": "Queue 4: image-space metrics",
}


def _fixed_similarity_device() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _sim_default_epochs_for_scale(scale: str):
    return [100] if scale == "large" else [20]


def _sim_migrate_legacy_sidebar_keys():
    if st.session_state.get("_sim_sidebar_migrated_v2"):
        return
    legacy_task_kind = st.session_state.get("sim_task_kind")
    if legacy_task_kind == "Image-space metrics":
        st.session_state["sim_task_kind"] = "image"
    elif legacy_task_kind == "DINOv2 semantic metrics":
        st.session_state["sim_task_kind"] = "pretrained"
    elif legacy_task_kind == "Train custom model + evaluate embeddings":
        st.session_state["sim_task_kind"] = "custom_discriminative"
    elif legacy_task_kind == "custom":
        st.session_state["sim_task_kind"] = "custom_discriminative"
    if st.session_state.get("sim_sidebar_view") not in SIDEBAR_VIEW_OPTIONS:
        st.session_state["sim_sidebar_view"] = "Task launcher"
    if "sim_epochs_pill" in st.session_state:
        ep = st.session_state.get("sim_epochs_pill")
        if isinstance(ep, list):
            ep = ep[0] if ep else None
        ep = str(ep) if ep is not None else ""
        if ep and ep != "Default (per dataset)" and ep.isdigit():
            st.session_state["sim_epochs_fixed_selected"] = [int(ep)]
    if "sim_lr_pill" in st.session_state:
        lr = st.session_state.get("sim_lr_pill")
        if isinstance(lr, list):
            lr = lr[0] if lr else None
        if lr and str(lr) != "Default (per dataset)":
            try:
                st.session_state["sim_lr_fixed_selected"] = [float(lr)]
                st.session_state["sim_lr_custom_enabled"] = False
            except (TypeError, ValueError):
                pass
    if "sim_optimizer_pill" in st.session_state:
        op = st.session_state.get("sim_optimizer_pill")
        if isinstance(op, list):
            op = op[0] if op else "adamw"
        op = str(op).lower().strip()
        if op in _SIM_OPT_PRESETS:
            st.session_state["sim_optimizer_selected"] = [op]
        elif op == "adam":
            st.session_state["sim_optimizer_selected"] = ["adamw"]
    st.session_state.pop("sim_eval_bs", None)
    st.session_state["_sim_sidebar_migrated_v2"] = True


def _sim_init_defaults():
    if st.session_state.get("sim_sidebar_view") not in SIDEBAR_VIEW_OPTIONS:
        st.session_state["sim_sidebar_view"] = "Task launcher"
    if st.session_state.get("sim_task_kind") not in TASK_KIND_OPTIONS:
        st.session_state["sim_task_kind"] = "pretrained"
    if st.session_state.get("sim_task_queue_pick") not in _SIM_QUEUE_LABELS:
        st.session_state["sim_task_queue_pick"] = _SIM_QUEUE_LABELS[0]
    if "sim_dataset_scale" not in st.session_state:
        st.session_state["sim_dataset_scale"] = "small"
    if "sim_ds_selected" not in st.session_state:
        st.session_state["sim_ds_selected"] = ["cifar10"] if "cifar10" in SUPPORTED_DATASETS else [SUPPORTED_DATASETS[0]]
    if "sim_model_selected" not in st.session_state:
        st.session_state["sim_model_selected"] = (
            ["SimpleCNN2"] if "SimpleCNN2" in SUPPORTED_MODELS else [SUPPORTED_MODELS[0]]
        )
    if "sim_seed_fixed_selected" not in st.session_state:
        st.session_state["sim_seed_fixed_selected"] = [1, 2, 3]
    scale = st.session_state.get("sim_dataset_scale", "small")
    de = _sim_default_epochs_for_scale(scale)
    if "sim_epochs_fixed_selected" not in st.session_state:
        st.session_state["sim_epochs_fixed_selected"] = de
    if "sim_epochs_custom_enabled" not in st.session_state:
        st.session_state["sim_epochs_custom_enabled"] = False
    if "sim_epochs_custom_values" not in st.session_state:
        st.session_state["sim_epochs_custom_values"] = []
    if "sim_lr_fixed_selected" not in st.session_state:
        st.session_state["sim_lr_fixed_selected"] = [0.001]
    if "sim_lr_custom_enabled" not in st.session_state:
        st.session_state["sim_lr_custom_enabled"] = False
    if "sim_lr_custom_values" not in st.session_state:
        st.session_state["sim_lr_custom_values"] = []
    if "sim_weight_decay_list" not in st.session_state:
        st.session_state["sim_weight_decay_list"] = [0.0]
    if "sim_optimizer_selected" not in st.session_state:
        st.session_state["sim_optimizer_selected"] = ["adamw"]
    if "sim_momentum_selected" not in st.session_state:
        st.session_state["sim_momentum_selected"] = [0.1]
    if "sim_batch_size_selected" not in st.session_state:
        st.session_state["sim_batch_size_selected"] = [64]
    if "sim_add_to_queue" not in st.session_state:
        st.session_state["sim_add_to_queue"] = _SIM_QUEUE_LABELS[0]
    if "sim_filter_pools" not in st.session_state:
        st.session_state["sim_filter_pools"] = []
    if "sim_filter_pool_variants" not in st.session_state:
        st.session_state["sim_filter_pool_variants"] = []
    if "sim_filter_methods" not in st.session_state:
        st.session_state["sim_filter_methods"] = []
    if "sim_filter_model_scope" not in st.session_state:
        st.session_state["sim_filter_model_scope"] = "Overall"
    if "sim_filter_knownness_scores" not in st.session_state:
        st.session_state["sim_filter_knownness_scores"] = [s for s in POSTHOC_SCORE_NAMES if POSTHOC_SCORE_DEFAULTS.get(s, True)]
    if "sim_queue_expanded_id" not in st.session_state:
        st.session_state["sim_queue_expanded_id"] = None


def _sim_lr_pill_label(lr):
    lr = float(lr)
    return str(lr) if lr >= 0.01 else f"{lr:.4f}"


def _sim_wd_pill_label(wd):
    return "0" if float(wd) == 0.0 else f"{float(wd):.0e}"


def _sim_ordered_epochs_list():
    out = list(st.session_state.get("sim_epochs_fixed_selected", []) or [])
    if st.session_state.get("sim_epochs_custom_enabled", False):
        out.extend(st.session_state.get("sim_epochs_custom_values", []) or [])
    seen = set()
    ordered = []
    for e in out:
        e = int(e)
        if e not in seen:
            seen.add(e)
            ordered.append(e)
    return ordered


def _sim_ordered_lr_list():
    out = list(st.session_state.get("sim_lr_fixed_selected", []) or [])
    if st.session_state.get("sim_lr_custom_enabled", False):
        out.extend(st.session_state.get("sim_lr_custom_values", []) or [])
    seen = set()
    ordered = []
    for x in out:
        x = float(x)
        if x not in seen:
            seen.add(x)
            ordered.append(x)
    return ordered


def _sim_hyperparam_combos_for_custom():
    """Cartesian product for hyperparameters (same spirit as Home sweep expansion)."""
    epochs_list = _sim_ordered_epochs_list()
    lr_list = _sim_ordered_lr_list()
    wd_list = [float(x) for x in st.session_state.get("sim_weight_decay_list", [0.0]) or []]
    bs_list = [int(x) for x in st.session_state.get("sim_batch_size_selected", [64]) or []]
    opt_list = list(st.session_state.get("sim_optimizer_selected", ["adamw"]) or [])
    if not epochs_list or not lr_list or not wd_list or not bs_list or not opt_list:
        return []
    combos = []
    for epochs_i, lr_f, wd_f, bs_i, opt_s in itertools.product(epochs_list, lr_list, wd_list, bs_list, opt_list):
        opt_s = str(opt_s).lower().strip()
        if opt_s == "sgd":
            for mom in st.session_state.get("sim_momentum_selected", [0.1]) or []:
                combos.append(
                    {
                        "epochs": int(epochs_i),
                        "lr": float(lr_f),
                        "weight_decay": float(wd_f),
                        "batch_size": int(bs_i),
                        "optimizer": "sgd",
                        "momentum": float(mom),
                    }
                )
        else:
            combos.append(
                {
                    "epochs": int(epochs_i),
                    "lr": float(lr_f),
                    "weight_decay": float(wd_f),
                    "batch_size": int(bs_i),
                    "optimizer": "adamw",
                    "momentum": 0.9,
                }
            )
    return combos


def _sim_sweep_slug(name: str) -> str:
    s = "".join(ch if ch.isalnum() else "_" for ch in (name or "").strip()).strip("_")
    return s[:56] if s else "sim"


def _sim_idle_queue_indices(slots: list) -> list[int]:
    out = []
    for i, slot in enumerate(slots):
        if not isinstance(slot, dict):
            out.append(i)
            continue
        state = _sim_slot_state(slot)
        if not _sim_job_busy(state):
            out.append(i)
    return out


def _sim_combo_caption(spec: dict) -> str:
    ep = spec.get("epochs")
    ep_s = str(ep) if ep is not None else "default"
    lr = spec.get("lr")
    lr_s = f"{float(lr):.4f}" if lr is not None else "default"
    return f"ep={ep_s} lr={lr_s} {spec.get('optimizer')} bs={spec.get('batch_size')} wd={spec.get('weight_decay')}"


def _sim_queue_status_color(status: str):
    status = str(status or "idle").strip().lower()
    colors = {
        "idle": ("#1a2a3d", "#2d3d5a", "#60a5fa"),
        "pending": ("#3d3500", "#5c4d00", "#facc15"),
        "launching": ("#3d3500", "#5c4d00", "#facc15"),
        "running": ("#1a3d1a", "#2d5a2d", "#4ade80"),
        "completed": ("#122b1b", "#1f5f36", "#34d399"),
        "completed_with_failures": ("#3d3500", "#5c4d00", "#facc15"),
        "failed": ("#2b1515", "#5a2d2d", "#f87171"),
        "cancelled": ("#2b1515", "#5a2d2d", "#f87171"),
    }
    return colors.get(status, ("#2a2a2a", "#3d3d3d", "#94a3b8"))


def _sim_pct(done, total):
    try:
        total_i = max(int(total or 0), 0)
        done_i = max(int(done or 0), 0)
    except Exception:
        return 0
    if total_i <= 0:
        return 0
    return max(0, min(100, round(100 * done_i / total_i)))


def _sim_bar_html(label, done, total, *, fill="#4ade80", track="rgba(255,255,255,0.12)", text=None, height=8):
    pct = _sim_pct(done, total)
    if text is None:
        text = f"{done}/{total}" if total else "-"
    return (
        f'<div style="margin-top:6px;">'
        f'<div style="display:flex;justify-content:space-between;gap:8px;font-size:0.72rem;color:rgba(255,255,255,0.85);">'
        f'<span>{html_escape.escape(str(label))}</span><span>{html_escape.escape(str(text))}</span></div>'
        f'<div style="margin-top:4px;height:{int(height)}px;background:{track};border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);">'
        f'<div style="height:100%;width:{pct}%;background:{fill};opacity:0.95;"></div>'
        f"</div></div>"
    )


def _sim_queue_progress_values(state: dict, progress: dict | None):
    progress = progress or {}
    task_kind = str(state.get("task_kind") or "").strip()
    status = str(state.get("status") or "idle").strip().lower()
    default_stage = {
        "idle": "Idle",
        "pending": "Pending",
        "launching": "Launching",
        "running": "Running",
        "completed": "Completed",
        "failed": "Failed",
        "cancelled": "Cancelled",
    }.get(status, "Running")
    is_training_progress = progress.get("epoch") is not None and progress.get("total_epochs") is not None
    if state.get("stage") == "training" or is_training_progress:
        current = progress.get("epoch")
        total = progress.get("total_epochs")
        label = "Epoch progress"
        stage = progress.get("stage_label") or state.get("stage_label") or "Training"
        text = f"epoch {current}/{total}" if current is not None and total else "training"
        if progress.get("loss") is not None:
            text = f"{text} | loss {float(progress.get('loss')):.4f}"
        return label, current, total, stage, text
    pending_jobs = state.get("pending_jobs") or []
    if status == "pending":
        queued = int(state.get("pending_count") or len(pending_jobs) or 0)
        return "Queued jobs", queued, queued, "Pending", f"{queued} job(s) queued"
    current = progress.get("class_position") or progress.get("current")
    total = progress.get("class_total") or progress.get("total")
    stage = progress.get("stage_label") or state.get("stage_label") or default_stage
    if task_kind in {"custom_train", "diversity_custom_train", "custom_metrics"} or task_kind.startswith("custom_"):
        label = "Job progress"
        current = progress.get("job_index") or progress.get("current") or state.get("current_job_index")
        total = progress.get("job_total") or progress.get("total") or state.get("job_count")
        details = [stage]
        if current is not None and total:
            details.append(f"job {current}/{total}")
        if progress.get("sample_count") is not None:
            details.append(f"samples {progress.get('sample_count')}")
        if progress.get("batch_size") is not None:
            details.append(f"bs {progress.get('batch_size')}")
        if state.get("current_job_label"):
            details.append(str(state.get("current_job_label")))
        return label, current, total, stage, " | ".join(details)
    if task_kind == "image_space":
        label = "Class progress"
        details = [stage]
        if current is not None and total:
            details.append(f"class {current}/{total}")
        if progress.get("sample_count") is not None:
            details.append(f"samples {progress.get('sample_count')}")
        if progress.get("lab_pair_target") is not None:
            details.append(f"pairs {progress.get('lab_pair_target')}")
        return label, current, total, stage, " | ".join(details)
    if task_kind == "semantic_dino":
        label = "Embedding progress"
        details = [stage]
        if current is not None and total:
            details.append(f"class {current}/{total}")
        if progress.get("sample_count") is not None:
            details.append(f"samples {progress.get('sample_count')}")
        if progress.get("batch_size") is not None:
            details.append(f"bs {progress.get('batch_size')}")
        return label, current, total, stage, " | ".join(details)
    label = "Job progress"
    details = [stage]
    if current is not None and total:
        details.append(f"{current}/{total}")
    return label, current, total, stage, " | ".join(details)


def _sim_queue_progress_pct(state: dict, progress: dict | None) -> int:
    status = str(state.get("status") or "idle").strip().lower()
    _, current, total, _, _ = _sim_queue_progress_values(state, progress)
    pct = _sim_pct(current, total)
    if pct <= 0 and status == "completed":
        return 100
    return pct


def _sim_queue_progress_text(state: dict, progress: dict | None) -> str:
    _, _, _, _, text = _sim_queue_progress_values(state, progress)
    return text


def _sim_queue_progress_label(state: dict, progress: dict | None) -> str:
    label, _, _, _, _ = _sim_queue_progress_values(state, progress)
    return label


def _sim_task_kind_display(task_kind: str) -> str:
    mapping = {
        "image_space": "Image space",
        "semantic_dino": "Pretrained emb",
        "custom_discriminative": "Custom discriminative",
        "custom_ssl": "Custom SSL",
        "custom_train": "Custom training",
        "custom_metrics": "Custom metrics",
        "custom_discriminative_train": "Custom discriminative training",
        "custom_ssl_train": "Custom SSL training",
        "custom_originals_train": "Custom discriminative training",
        "custom_discriminative_metrics": "Custom discriminative metrics",
        "custom_ssl_metrics": "Custom SSL metrics",
        "custom_originals_metrics": "Custom discriminative metrics",
        "diversity_custom_train": "Custom training",
    }
    return mapping.get(str(task_kind or "").strip(), str(task_kind or "-"))


def _sim_queue_kill_pid(pid) -> None:
    try:
        pid_i = int(pid)
    except Exception:
        return
    if pid_i <= 0:
        return
    if psutil is not None:
        try:
            proc = psutil.Process(pid_i)
            targets = proc.children(recursive=True) + [proc]
            for p in targets:
                try:
                    p.terminate()
                except Exception:
                    pass
            try:
                psutil.wait_procs(targets, timeout=5)
            except Exception:
                pass
            for p in targets:
                try:
                    if p.is_running():
                        p.kill()
                except Exception:
                    pass
            return
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/PID", str(pid_i), "/T", "/F"], check=False)
        except Exception:
            pass


TASK_RUNNER = PROJECT_ROOT / "dashboard" / "run_diversity_metrics_task.py"
DIVERSITY_TRAINING_RUNNER = PROJECT_ROOT / "dashboard" / "diversity_training_runner.py"
CUSTOM_MODEL_OPTIONS = ["SimpleCNN4", "vgg11", "resnet18"]
CUSTOM_MODEL_OPTIONS_IMAGENET = [
    "SimpleCNNImageNet",
    "SimpleCNN2ImageNet",
    "SimpleCNN3ImageNet",
    "SimpleCNN4ImageNet",
    "SimpleCNN5ImageNet",
]
CUSTOM_RESULT_ROOT = "geometry_results/diversity"
CUSTOM_TRAINING_SEEDS = [1, 2, 3]
CUSTOM_TRAINING_DATASETS = {
    "cifar10-100": {
        "label": "CIFAR",
        "train_dataset": "cifar10+cifar100",
        "known_classes": "110",
        "epochs": 100,
        "batch_size": 128,
    },
    "mnist-emnist": {
        "label": "MNIST",
        "train_dataset": "mnist+emnist",
        "known_classes": "36",
        "epochs": 100,
        "batch_size": 128,
    },
    "imagenet": {
        "label": "ImageNet-64",
        "train_dataset": "imagenet",
        "known_classes": "110",
        "epochs": 100,
        "ssl_epochs": 300,
        "batch_size": 64,
        "pool": "A",
        "pool_version": "v1000",
    },
}
DATA_POPULATION_OPTIONS = [
    ("originals", "Discriminative"),
    ("ssl", "SSL"),
]
DATA_POPULATION_TO_METHOD = {
    "originals": "none",
    "ssl": "ssl",
}
DATA_POPULATION_TO_TRAIN_METHOD = {
    "originals": "none",
    "ssl": "ssl",
}


def _custom_method_population_key(method: str) -> str:
    s = str(method or "").strip().lower()
    if s in ("none", "originals", "basic"):
        return "originals"
    if s in ("ssl", "contrastive_ssl", "ssl_contrastive", "contrastive_positive", "simclr"):
        return "ssl"
    if s in ("pos", "positive", "pair:rand-augment", "rand-augment"):
        return "positive"
    if s in ("negative", "openmix_bank"):
        return "negative"
    if s in ("combined", "openmix_bank_ra"):
        return "combined"
    return s


def _custom_training_dataset_for_display(dataset_key: str) -> str:
    cfg = CUSTOM_TRAINING_DATASETS.get(str(dataset_key), {})
    return str(cfg.get("train_dataset") or dataset_key)


def _custom_model_options_for_dataset(dataset_key: str) -> list[str]:
    if str(dataset_key).strip().lower() == "imagenet":
        return list(CUSTOM_MODEL_OPTIONS_IMAGENET)
    return list(CUSTOM_MODEL_OPTIONS)


def _known_side_dataset_key(dataset_key: str) -> str:
    key = str(dataset_key)
    if key == "cifar10-100":
        return "cifar10"
    if key == "mnist-emnist":
        return "mnist"
    if key == "imagenet":
        return "imagenet"
    return key


def _known_unknown_dataset_key(dataset_key: str) -> str:
    return _INTER_DATASET_TO_COMPUTE_KEY.get(str(dataset_key), str(dataset_key))


def _custom_display_dataset_for_training(dataset_key: str) -> str:
    dataset_s = str(dataset_key)
    for display_key, cfg in CUSTOM_TRAINING_DATASETS.items():
        if str(cfg.get("train_dataset")) == dataset_s:
            return display_key
    return dataset_s


def _custom_training_status_rows(
    result_root_text: str,
    *,
    dataset_key: str | None = None,
    population_filter: set[str] | None = None,
) -> pd.DataFrame:
    result_root = resolve_result_path(result_root_text)
    rows = []
    runs = discover_custom_model_runs(result_root)
    run_index = {}
    for run in runs:
        for seed in run.get("seeds", []) or []:
            key = (
                str(run.get("dataset")),
                str(run.get("model")),
                int(seed),
                _custom_method_population_key(str(run.get("method"))),
            )
            run_index[key] = run
    dataset_items = CUSTOM_TRAINING_DATASETS.items()
    if dataset_key is not None:
        dataset_items = [(str(dataset_key), CUSTOM_TRAINING_DATASETS[str(dataset_key)])] if str(dataset_key) in CUSTOM_TRAINING_DATASETS else []
    for display_dataset, dataset_cfg in dataset_items:
        training_dataset = str(dataset_cfg["train_dataset"])
        for population_key, population_label in DATA_POPULATION_OPTIONS:
            if population_filter is not None and str(population_key) not in population_filter:
                continue
            saved_method = DATA_POPULATION_TO_METHOD[population_key]
            for model_name in _custom_model_options_for_dataset(display_dataset):
                for seed in CUSTOM_TRAINING_SEEDS:
                    run = run_index.get((training_dataset, str(model_name), int(seed), str(population_key)))
                    run_dir = Path(str(run.get("run_dir"))) if run else None
                    json_path = run_dir / "result_json" / f"results_seed_{int(seed)}.json" if run_dir else None
                    ckpt_path = run_dir / "model_weights" / f"model_seed_{int(seed)}.pt" if run_dir else None
                    has_json = json_path is not None and json_path.is_file()
                    has_checkpoint = ckpt_path is not None and ckpt_path.is_file()
                    status = "Ready" if has_checkpoint else "Result JSON found, checkpoint missing" if has_json else "Needs training"
                    rows.append(
                        {
                            "Dataset": str(dataset_cfg["label"]),
                            "Dataset key": display_dataset,
                            "Training dataset": training_dataset,
                            "Population": population_label,
                            "Saved method": saved_method,
                            "Model": model_name,
                            "Seed": int(seed),
                            "Result JSON": "saved" if has_json else "missing",
                            "Checkpoint": "saved" if has_checkpoint else "missing",
                            "Status": status,
                            "Run directory": str(run_dir) if run_dir is not None else "-",
                        }
                    )
    return pd.DataFrame(rows)


def _render_custom_model_readiness(custom_runs: list[dict[str, object]], *, population_filter: set[str] | None = None) -> None:
    st.markdown("### Custom Model Readiness")
    status_df = _custom_training_status_rows(CUSTOM_RESULT_ROOT, population_filter=population_filter)
    if status_df.empty:
        st.info("No custom model training status is available.")
        return
    ready_count = int((status_df["Checkpoint"] == "saved").sum())
    total_count = int(len(status_df))
    st.caption(
        f"{ready_count}/{total_count} expected custom embedding checkpoints are saved. "
        "A saved checkpoint means the custom embedding model is ready for diversity computation."
    )
    for dataset_label in [cfg["label"] for cfg in CUSTOM_TRAINING_DATASETS.values()]:
        with st.expander(str(dataset_label), expanded=False):
            st.dataframe(status_df[status_df["Dataset"] == dataset_label], use_container_width=True, hide_index=True)


def _cifar10_display_name(class_idx: int) -> str:
    if int(class_idx) == 110:
        return "unknown head"
    return CIFAR10_CLASS_NAMES.get(int(class_idx), str(int(class_idx)))


def _queue_jobs_pending(slot_index: int, jobs: list[dict[str, object]], *, label: str, task_kind: str = "custom_train") -> None:
    _ensure_sim_slots()
    slots = st.session_state.get("_sim_slots", [])
    slot = slots[slot_index]
    state_path = Path(slot["state_path"])
    progress_path = Path(slot["progress_path"])
    state = _sim_slot_state(slot)
    if str(state.get("status") or "").lower() in {"launching", "running"}:
        raise RuntimeError(f"{_SIM_QUEUE_LABELS[slot_index]} is busy. Pick an idle queue or wait.")
    pending_jobs = list(state.get("pending_jobs") or [])
    def _job_key(job: dict) -> tuple[str, str]:
        payload = job.get("argv") if job.get("argv") else job.get("config")
        try:
            payload_s = json.dumps(payload, sort_keys=True, default=str)
        except Exception:
            payload_s = str(payload)
        return str(job.get("label") or ""), payload_s

    existing_keys = {_job_key(job) for job in pending_jobs if isinstance(job, dict)}
    for job in jobs:
        key = _job_key(job)
        if key not in existing_keys:
            pending_jobs.append(job)
            existing_keys.add(key)
    pending_label = str(label)[:220]
    new_state = {
        "status": "pending",
        "slot_index": int(slot_index),
        "queue_label": str(slot.get("queue_label") or _SIM_QUEUE_LABELS[slot_index]),
        "task_kind": str(task_kind),
        "label": pending_label,
        "pending_jobs": pending_jobs,
        "pending_count": int(len(pending_jobs)),
        "job_count": int(len(pending_jobs)),
        "current_job_index": 0,
        "current_job_label": None,
        "completed_jobs": [],
        "completed": [],
        "failed_jobs": [],
        "failed": [],
        "log_path": str(slot.get("log_path") or ""),
        "progress_path": str(slot.get("progress_path") or ""),
        "started_at": state.get("started_at"),
    }
    _sim_write_json(state_path, new_state)
    try:
        progress_path.write_text("", encoding="utf-8")
    except Exception:
        pass


def _launch_pending_custom_queue(slot_index: int) -> None:
    _ensure_sim_slots()
    slots = st.session_state.get("_sim_slots", [])
    slot = slots[slot_index]
    state_path = Path(slot["state_path"])
    progress_path = Path(slot["progress_path"])
    log_path = Path(slot["log_path"])
    launcher_path = Path(slot["launcher_path"])
    state = _sim_slot_state(slot)
    jobs = list(state.get("pending_jobs") or [])
    if not jobs:
        raise RuntimeError("No queued jobs were found in this queue.")
    task_kind = str(state.get("task_kind") or "custom_train")
    if task_kind not in {"custom_train", "diversity_custom_train"} and not (
        task_kind.startswith("custom_") and task_kind.endswith("_train")
    ):
        return _launch_pending_metric_queue(slot_index)
    if any(not isinstance(job, dict) or not job.get("config") for job in jobs):
        raise RuntimeError("This queue contains legacy custom-training commands. Reset the queue and queue missing custom models again.")
    cmd_display = " && ".join(str(job.get("label") or f"Job {i + 1}") for i, job in enumerate(jobs))
    log_path.write_text("", encoding="utf-8")
    progress_path.write_text("", encoding="utf-8")
    initial_state = {
        "status": "launching",
        "slot_index": int(slot_index),
        "queue_label": str(slot.get("queue_label") or f"Queue {slot_index + 1}"),
        "task_kind": task_kind,
        "label": str(state.get("label") or f"{len(jobs)} queued custom jobs")[:220],
        "cmd_display": cmd_display,
        "log_path": str(log_path),
        "progress_path": str(progress_path),
        "launcher_path": str(_sim_slot_path(slot_index, ".train.bat" if sys.platform == "win32" else ".launch.py")),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "job_count": int(len(jobs)),
        "current_index": 0,
        "current_job_index": 0,
        "current_job_label": str(jobs[0].get("label") or "Job 1") if jobs else None,
        "pending_jobs": jobs,
        "jobs": jobs,
        "completed": [],
        "completed_jobs": [],
        "failed": [],
        "failed_jobs": [],
        "cancel_requested": False,
    }
    _sim_write_json(state_path, initial_state)
    runner_cmd = [
        sys.executable,
        "-u",
        str(DIVERSITY_TRAINING_RUNNER),
        "--state_path",
        str(state_path),
        "--progress_path",
        str(progress_path),
        "--log_path",
        str(log_path),
    ]
    if sys.platform == "win32":
        bat_path = _sim_slot_path(slot_index, ".train.bat")
        bat_lines = [
            "@echo off",
            f"cd /d \"{PROJECT_ROOT}\"",
            subprocess.list2cmdline(runner_cmd),
            "if errorlevel 1 (",
            "echo.",
            "echo Data training runner stopped before a clean finish.",
            "pause",
            ")",
        ]
        bat_path.write_text("\r\n".join(bat_lines) + "\r\n", encoding="utf-8")
        subprocess.Popen(
            ["cmd", "/c", "start", f"Data Queue {slot_index + 1}", str(bat_path)],
            cwd=str(PROJECT_ROOT),
        )
    else:
        with open(log_path, "a", encoding="utf-8") as lf:
            subprocess.Popen(
                runner_cmd,
                cwd=str(PROJECT_ROOT),
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                close_fds=False,
                start_new_session=True,
            )


def _launch_pending_metric_queue(slot_index: int) -> None:
    _ensure_sim_slots()
    slots = st.session_state.get("_sim_slots", [])
    slot = slots[slot_index]
    state_path = Path(slot["state_path"])
    progress_path = Path(slot["progress_path"])
    log_path = Path(slot["log_path"])
    launcher_path = Path(slot["launcher_path"])
    state = _sim_slot_state(slot)
    jobs = list(state.get("pending_jobs") or [])
    if not jobs:
        raise RuntimeError("No queued jobs were found in this queue.")
    cmd_display = " && ".join(subprocess.list2cmdline(job["argv"]) for job in jobs)
    log_path.write_text("", encoding="utf-8")
    progress_path.write_text("", encoding="utf-8")
    initial_state = {
        "status": "launching",
        "slot_index": int(slot_index),
        "queue_label": str(slot.get("queue_label") or f"Queue {slot_index + 1}"),
        "task_kind": str(state.get("task_kind") or "custom_metrics"),
        "label": str(state.get("label") or f"{len(jobs)} queued metric jobs")[:220],
        "cmd_display": cmd_display,
        "log_path": str(log_path),
        "progress_path": str(progress_path),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "job_count": int(len(jobs)),
        "current_job_index": 0,
        "current_job_label": str(jobs[0].get("label") or "Job 1") if jobs else None,
        "pending_jobs": [],
        "completed_jobs": [],
        "failed_jobs": [],
    }
    _sim_write_json(state_path, initial_state)
    launcher_path.write_text(
        _queue_launcher_script_text(
            state_path=state_path,
            progress_path=progress_path,
            log_path=log_path,
            jobs=jobs,
            task_kind_id=str(initial_state["task_kind"]),
            queue_label=str(slot.get("queue_label") or f"Queue {slot_index + 1}"),
            launch_label=str(initial_state["label"]),
            start_index=0,
        ),
        encoding="utf-8",
    )
    if sys.platform == "win32":
        subprocess.Popen(
            ["cmd", "/c", "start", f"Data Metrics {slot_index + 1}", sys.executable, "-u", str(launcher_path)],
            cwd=str(PROJECT_ROOT),
        )
    else:
        with open(log_path, "a", encoding="utf-8") as lf:
            subprocess.Popen(
                [sys.executable, "-u", str(launcher_path)],
                cwd=str(PROJECT_ROOT),
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                close_fds=False,
                start_new_session=True,
            )


def _custom_queue_retry_failed(slot_index: int) -> None:
    _ensure_sim_slots()
    slots = st.session_state.get("_sim_slots", [])
    slot = slots[slot_index]
    state = _sim_slot_state(slot)
    failed_jobs = list(state.get("failed_jobs") or state.get("failed") or [])
    if not failed_jobs:
        raise RuntimeError("No failed jobs are available to rerun.")
    task_kind = str(state.get("task_kind") or "custom_train")
    retry_label = f"Retry failed | {len(failed_jobs)} job(s)"
    _queue_jobs_pending(slot_index, failed_jobs, label=retry_label, task_kind=task_kind)
    st.session_state["sim_queue_expanded_id"] = int(slot_index)


def _custom_queue_reset_to_idle(slot_index: int) -> None:
    _ensure_sim_slots()
    slots = st.session_state.get("_sim_slots", [])
    slot = slots[slot_index]
    state_path = Path(slot["state_path"])
    progress_path = Path(slot["progress_path"])
    state = _sim_slot_state(slot)
    if str(state.get("status") or "").lower() in {"launching", "running"}:
        _sim_queue_kill_pid(state.get("runner_pid") or state.get("pid"))
    reset_state = {
        "status": "idle",
        "slot_index": int(slot_index),
        "queue_label": str(slot.get("queue_label") or _SIM_QUEUE_LABELS[slot_index]),
        "task_kind": "custom_train",
        "label": "No job",
        "log_path": str(slot.get("log_path") or ""),
        "progress_path": str(slot.get("progress_path") or ""),
        "started_at": None,
        "ended_at": None,
        "pid": None,
        "current_job_index": 0,
        "current_job_label": None,
        "job_count": 0,
        "pending_jobs": [],
        "pending_count": 0,
        "completed": [],
        "completed_jobs": [],
        "failed": [],
        "failed_jobs": [],
        "cmd_display": None,
        "error": None,
        "exit_code": None,
    }
    _sim_write_json(state_path, reset_state)
    try:
        progress_path.write_text("", encoding="utf-8")
    except Exception:
        pass


def _missing_custom_model_specs(population_filter: set[str] | None = None) -> list[dict[str, object]]:
    status_df = _custom_training_status_rows(CUSTOM_RESULT_ROOT, population_filter=population_filter)
    if status_df.empty:
        return []
    missing = status_df[status_df["Checkpoint"] != "saved"].copy()
    specs = []
    for row in missing.to_dict("records"):
        population_key = next((k for k, label in DATA_POPULATION_OPTIONS if label == row["Population"]), "originals")
        specs.append(
            {
                "dataset_key": row["Dataset key"],
                "dataset_label": row["Dataset"],
                "training_dataset": row["Training dataset"],
                "population": population_key,
                "population_label": row["Population"],
                "method": DATA_POPULATION_TO_TRAIN_METHOD[population_key],
                "model": row["Model"],
                "seed": int(row["Seed"]),
            }
        )
    return specs


def _custom_train_job_for_spec(spec: dict[str, object]) -> dict[str, object]:
    dataset_key = str(spec.get("dataset_key") or _custom_display_dataset_for_training(str(spec.get("training_dataset") or "cifar10+cifar100")))
    dataset_cfg = CUSTOM_TRAINING_DATASETS.get(dataset_key, CUSTOM_TRAINING_DATASETS["cifar10-100"])
    is_ssl = str(spec.get("population") or "").strip().lower() == "ssl"
    return {
        "dataset": str(dataset_cfg["train_dataset"]),
        "method": str(spec["method"]),
        "method_label": str(spec.get("population_label") or ""),
        "model": str(spec["model"]),
        "seed": int(spec["seed"]),
        "known_classes": str(dataset_cfg["known_classes"]),
        "datadir": SIM_FIXED_DATADIR,
        "result_root": CUSTOM_RESULT_ROOT,
        "device": _fixed_similarity_device(),
        "epochs": int(dataset_cfg["epochs"]),
        "batch_size": int(dataset_cfg["batch_size"]),
        "pool": str(dataset_cfg.get("pool") or ""),
        "pool_version": str(dataset_cfg.get("pool_version") or ""),
        "lr": 0.01,
        "optimizer": "sgd",
        "momentum": 0.9,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "label_smoothing": 0.0,
        "sampling_mode": "uniform",
        "use_batchnorm": 1,
        "grid_size": 2,
        "neg_integration": "kplus1",
        "openmix_bank_active_augs": "0,1,2,3",
        "ssl_method": "contrastive_positive" if is_ssl else "none",
        "ssl_epochs": int(dataset_cfg.get("ssl_epochs", dataset_cfg["epochs"])),
        "ssl_lr": 1e-3,
        "ssl_weight_decay": 1e-5,
        "ssl_temperature": 0.2,
        "ssl_eval_every": 5,
        "ssl_patience": 10,
        "ssl_min_delta": 1e-4,
        "ssl_monitor": "neighborhood_purity_k10",
        "ssl_eval_max_samples": 4096,
    }


def _custom_metrics_argv_for_run(run: dict[str, object], seed: int, semantic_scopes: list[str] | None = None) -> list[str]:
    argv = [
        sys.executable,
        "-u",
        str(TASK_RUNNER),
        "--task",
        "custom_metrics",
        "--dataset",
        str(run.get("dataset") or "cifar10+cifar100"),
        "--run_dir",
        str(run.get("run_dir")),
        "--seed",
        str(int(seed)),
        "--datadir",
        SIM_FIXED_DATADIR,
        "--result_root",
        CUSTOM_RESULT_ROOT,
        "--max_images_per_class",
        "0",
        "--batch_size",
        "32",
        "--pairwise_target_samples",
        str(int(SEMANTIC_PAIRWISE_TARGET_SAMPLES)),
        "--within_pairwise_target_samples",
        str(int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES)),
        "--pairwise_rng_seed",
        str(int(SEMANTIC_PAIRWISE_RNG_SEED)),
        "--device",
        _fixed_similarity_device(),
    ]
    for scope in semantic_scopes or []:
        argv.extend(["--semantic_scope", str(scope)])
    return argv


def _queue_slug(text: str) -> str:
    s = "".join(ch if ch.isalnum() else "_" for ch in str(text or "").strip()).strip("_")
    return s[:56] if s else "task"


def _queue_launcher_script_text(
    *,
    state_path: Path,
    progress_path: Path,
    log_path: Path,
    jobs: list[dict[str, object]],
    task_kind_id: str,
    queue_label: str,
    launch_label: str,
    start_index: int = 0,
) -> str:
    jobs_blob = json.dumps(jobs, ensure_ascii=False)
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            "import json",
            "import os",
            "import subprocess",
            "import sys",
            "from datetime import datetime",
            "from pathlib import Path",
            "",
            f"STATE_PATH = Path({str(state_path)!r})",
            f"PROGRESS_PATH = Path({str(progress_path)!r})",
            f"LOG_PATH = Path({str(log_path)!r})",
            f"PROJECT_ROOT = Path({str(PROJECT_ROOT)!r})",
            f"JOBS = json.loads({jobs_blob!r})",
            f"TASK_KIND = {str(task_kind_id)!r}",
            f"QUEUE_LABEL = {str(queue_label)!r}",
            f"LAUNCH_LABEL = {str(launch_label)!r}",
            f"START_INDEX = {int(start_index)}",
            "",
            "def _read_json(path: Path) -> dict:",
            "    if not path.is_file():",
            "        return {}",
            "    try:",
            "        return json.loads(path.read_text(encoding='utf-8'))",
            "    except Exception:",
            "        return {}",
            "",
            "def _write_json(path: Path, payload) -> None:",
            "    try:",
            "        path.parent.mkdir(parents=True, exist_ok=True)",
            "        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')",
            "    except Exception:",
            "        pass",
            "",
            "def _stamp() -> str:",
            "    return datetime.now().isoformat(timespec='seconds')",
            "",
            "def _console(msg: str) -> None:",
            "    print(msg, flush=True)",
            "",
            "def _merge_state(**updates) -> dict:",
            "    state = _read_json(STATE_PATH)",
            "    state.update(updates)",
            "    _write_json(STATE_PATH, state)",
            "    return state",
            "",
            "def _progress_payload(**updates) -> None:",
            "    payload = {",
            "        'task': TASK_KIND,",
            "        'queue_label': QUEUE_LABEL,",
            "        'launch_label': LAUNCH_LABEL,",
            "    }",
            "    payload.update(updates)",
            "    _write_json(PROGRESS_PATH, payload)",
            "    _merge_state(progress=payload, stage=payload.get('stage'), stage_label=payload.get('stage_label'))",
            "",
            "def main() -> int:",
            "    total = len(JOBS)",
            "    completed = []",
            "    failed = []",
            "    start = max(0, min(int(START_INDEX), total))",
            "    state = _merge_state(",
            "        status='running',",
            "        pid=os.getpid(),",
            "        queue_label=QUEUE_LABEL,",
            "        task_kind=TASK_KIND,",
            "        label=LAUNCH_LABEL,",
            "        job_count=total,",
            "        current_job_index=start,",
            "        current_job_label=(JOBS[start]['label'] if start < total else None),",
            "        completed_jobs=[],",
            "        failed_jobs=[],",
            "        started_at=_stamp(),",
            "        ended_at=None,",
            "        error=None,",
            "        exit_code=None,",
            "    )",
            "    _console(f'Starting {LAUNCH_LABEL} ({total} job(s))')",
            "    _console(f'Log file: {LOG_PATH}')",
            "    with open(LOG_PATH, 'a', encoding='utf-8') as log_fh:",
            "        log_fh.write(f'\\n=== {LAUNCH_LABEL} started at {_stamp()} ===\\n')",
            "        log_fh.flush()",
            "        for idx in range(start, total):",
            "            job = JOBS[idx]",
            "            label = str(job.get('label') or f'Job {idx + 1}')",
            "            argv = list(job.get('argv') or [])",
            "            _console(f'[{idx + 1}/{total}] {label}')",
            "            state = _merge_state(",
            "                status='running',",
            "                current_job_index=idx,",
            "                current_job_label=label,",
            "                completed_jobs=completed,",
            "                failed_jobs=failed,",
            "                pending_jobs=[],",
            "            )",
            "            _progress_payload(",
            "                stage='running',",
            "                stage_label='Running',",
            "                job_index=idx + 1,",
            "                job_total=total,",
            "                current=idx + 1,",
            "                total=total,",
            "                current_label=label,",
            "                completed=len(completed),",
            "                failed=len(failed),",
            "            )",
            "            child_env = dict(os.environ)",
            "            child_env['OSR_SIM_JOB_STATE_PATH'] = str(STATE_PATH)",
            "            child_env['OSR_SIM_JOB_PROGRESS_PATH'] = str(PROGRESS_PATH)",
            "            child_env['PYTHONUNBUFFERED'] = '1'",
            "            child_env.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')",
            "            rc = subprocess.run(argv, cwd=str(PROJECT_ROOT), stdout=log_fh, stderr=log_fh, stdin=subprocess.DEVNULL, env=child_env).returncode",
            "            if rc != 0:",
            "                _console(f'Job failed: {label} (exit {rc})')",
            "                failed_job = dict(job)",
            "                failed_job['returncode'] = int(rc)",
            "                failed.append(failed_job)",
            "                state = _merge_state(",
            "                    status='failed',",
            "                    current_job_index=idx,",
            "                    current_job_label=label,",
            "                    completed_jobs=completed,",
            "                    failed_jobs=failed,",
            "                    pending_jobs=[],",
            "                    ended_at=_stamp(),",
            "                    exit_code=int(rc),",
            "                    error=f'Job {idx + 1}/{total} failed with exit code {rc}.',",
            "                )",
            "                _progress_payload(",
            "                    stage='failed',",
            "                    stage_label='Failed',",
            "                    job_index=idx + 1,",
            "                    job_total=total,",
            "                    current=idx + 1,",
            "                    total=total,",
            "                    current_label=label,",
            "                    completed=len(completed),",
            "                    failed=len(failed),",
            "                )",
            "                return int(rc)",
            "            completed.append(job)",
            "            _console(f'Job completed: {label}')",
            "        state = _merge_state(",
            "            status='completed',",
            "            current_job_index=total,",
            "            current_job_label=None if not JOBS else str(JOBS[-1].get('label') or f'Job {total}') if total else None,",
            "            completed_jobs=completed,",
            "            failed_jobs=failed,",
            "            pending_jobs=[],",
            "            ended_at=_stamp(),",
            "            exit_code=0,",
            "            error=None,",
            "        )",
            "        _progress_payload(",
            "            stage='completed',",
            "            stage_label='Completed',",
            "            job_index=total,",
            "            job_total=total,",
            "            current=total,",
            "            total=total,",
            "            current_label=state.get('current_job_label'),",
            "            completed=len(completed),",
            "            failed=len(failed),",
            "        )",
            "        _console(f'Completed {LAUNCH_LABEL}')",
            "        return 0",
            "",
            "if __name__ == '__main__':",
            "    raise SystemExit(main())",
            "",
        ]
    )


def _sidebar_single_choice(label: str, options: list, key: str, *, format_func=None, default_index: int = 0, horizontal: bool = True):
    options = list(options)
    if not options:
        return None
    default_index = max(0, min(int(default_index), len(options) - 1))
    default_value = options[default_index]
    if _HAS_ST_PILLS:
        st.pills(label, options=options, selection_mode="single", key=key, format_func=format_func)
        value = st.session_state.get(key, default_value)
        return value if value in options else default_value
    return st.radio(label, options=options, horizontal=horizontal, key=key, format_func=format_func)


def _sidebar_multi_choice(label: str, options: list, key: str, *, default: list | None = None, format_func=None):
    options = list(options)
    if not options:
        st.session_state[key] = []
        return []
    default = list(default if default is not None else options)
    valid = set(options)
    cur = st.session_state.get(key)
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = list(default)
    cur = [x for x in cur if x in valid]
    if not cur:
        cur = [x for x in default if x in valid] or list(options)
    st.session_state[key] = cur
    if _HAS_ST_PILLS:
        selected = st.pills(
            label,
            options=options,
            selection_mode="multi",
            key=key,
            format_func=format_func,
        )
        if isinstance(selected, list) and selected:
            return selected
        return st.session_state.get(key, cur) or cur
    selected = st.multiselect(label, options=options, default=cur, key=key, format_func=format_func)
    return selected or cur


_sim_migrate_legacy_sidebar_keys()
_sim_init_defaults()
if st.session_state.get("class_similarity_bottom_section_v2") == "Diversity analysis":
    st.session_state["class_similarity_bottom_section_v2"] = "Data geometry analysis"

st.markdown(
    """
    <style>
    div[data-testid="stRadio"] div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        width: auto !important;
        min-width: fit-content;
        margin-right: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

section_choice = st.radio(
    "Data section",
    options=[
        "Data visualization",
        "Negative bank tools",
        "Compare class samples",
        "Data geometry analysis",
    ],
    horizontal=True,
    key="class_similarity_bottom_section_v2",
)


# ----- Sidebar -----
with st.sidebar:
    launch_clicked = False
    launch_argv = []
    launch_jobs = []
    launch_label = ""
    queue_slot_idx = 0
    sidebar_view = _sidebar_single_choice("Sidebar view", list(SIDEBAR_VIEW_OPTIONS), "sim_sidebar_view", default_index=0)
    if sidebar_view == "Task launcher":
        st.caption(
            "Queue metric recomputes or fixed custom-model training jobs. "
            f"Data: `{SIM_FIXED_DATADIR}`. Device when launched: **{_fixed_similarity_device()}**."
        )
        if _HAS_ST_PILLS:
            st.pills(
                "Task",
                options=list(TASK_KIND_OPTIONS),
                selection_mode="single",
                key="sim_task_kind",
                format_func=lambda x: TASK_KIND_LABELS.get(x, x),
            )
            task_kind = st.session_state.get("sim_task_kind", TASK_KIND_OPTIONS[0])
            if task_kind not in TASK_KIND_OPTIONS:
                task_kind = TASK_KIND_OPTIONS[0]
        else:
            task_kind = st.radio(
                "Task",
                options=list(TASK_KIND_OPTIONS),
                key="sim_task_kind",
                format_func=lambda x: TASK_KIND_LABELS.get(x, x),
            )
        queue_slot_idx = int(_SIM_FIXED_QUEUE_BY_TASK.get(str(task_kind), 0))
        st.caption(_SIM_FIXED_QUEUE_CAPTIONS.get(str(task_kind), _SIM_QUEUE_LABELS[queue_slot_idx]))

        if task_kind in ("image", "pretrained"):
            dataset_options = [key for key, _ in _DIVERSITY_DATASET_OPTIONS]
            dataset_key_task = _sidebar_single_choice(
                "Dataset",
                dataset_options,
                "sim_task_dataset_div",
                format_func=lambda key: dict(_DIVERSITY_DATASET_OPTIONS).get(key, key),
            )
            if task_kind == "image":
                split_task = _sidebar_single_choice("Split", ["test", "train"], "sim_task_split", format_func=lambda x: str(x).title())
                recompute_task = st.checkbox("Force recompute", value=False, key="sim_task_force")
                image_metric_labels = {key: label for key, label, _scope in IMAGE_TASK_METRIC_OPTIONS}
                image_metric_scope = {key: scope for key, _label, scope in IMAGE_TASK_METRIC_OPTIONS}
                image_metric_choices = _sidebar_multi_choice(
                    "Image metrics",
                    [key for key, _label, _scope in IMAGE_TASK_METRIC_OPTIONS],
                    "sim_task_image_metrics",
                    default=["pixel_l1_to_mean"],
                    format_func=lambda x: image_metric_labels.get(x, x),
                )
                selected_image_metrics = list(image_metric_choices) or ["pixel_l1_to_mean"]
                selected_image_scopes = {image_metric_scope.get(metric, "within") for metric in selected_image_metrics}
                needs_image_geometry = "geometry" in selected_image_scopes
                if {"within", "inter"}.issubset(selected_image_scopes):
                    scope_choice_task = "both"
                elif "inter" in selected_image_scopes:
                    scope_choice_task = "inter"
                else:
                    scope_choice_task = "within"
                max_images_task = _sidebar_single_choice(
                    "Images / class",
                    [0, 128, 256, 512],
                    "sim_task_max_imgs_image",
                    format_func=lambda x: "Full" if int(x) <= 0 else str(x),
                    default_index=0,
                )
                fourier_size_task = _sidebar_single_choice("Fourier low-freq size", [2, 4, 8], "sim_task_fft", default_index=1)
                lab_bins_task = _sidebar_single_choice("LAB bins / channel", [4, 8, 12], "sim_task_lab_bins", default_index=1)
                lab_pairs_task = _sidebar_single_choice(
                    "Within-class LAB pairs",
                    [0, 512, 2048, 8192],
                    "sim_task_lab_pairs",
                    format_func=lambda x: "Full" if int(x) <= 0 else str(x),
                    default_index=0,
                )
                rng_seed_task = _sidebar_single_choice("Random seed", [0, 1, 2], "sim_task_rng", default_index=0)
                preview_kind = "image_geometry" if needs_image_geometry else ("image_within" if scope_choice_task == "within" else "image_inter")
                preview_key = (
                    {
                        "dataset_key": dataset_key_task,
                        "use_train": str(split_task).lower() == "train",
                        "max_images_per_class": int(max_images_task),
                        "source_kind": "image",
                        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
                        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
                        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
                        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
                        "margin_rng_seed": int(rng_seed_task),
                        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
                    }
                    if preview_kind == "image_geometry"
                    else
                    {
                        "dataset_keys": [dataset_key_task],
                        "use_train": str(split_task).lower() == "train",
                        "max_images_per_class": int(max_images_task),
                        "fourier_low_freq_size": int(fourier_size_task),
                        "lab_bins_per_channel": int(lab_bins_task),
                        "lab_pair_samples": int(lab_pairs_task),
                        "rng_seed": int(rng_seed_task),
                    }
                    if preview_kind == "image_within"
                    else {
                        "dataset_key": dataset_key_task,
                        "use_train": str(split_task).lower() == "train",
                        "max_images_per_class": int(max_images_task),
                        "fourier_low_freq_size": int(fourier_size_task),
                        "lab_bins_per_channel": int(lab_bins_task),
                    }
                )
                cache_preview = class_similarity_cache_path(preview_kind, preview_key)
                st.caption(f"Cache target: `{cache_preview}`")
                launch_clicked = st.button("Queue image-space recompute", type="primary", key="sim_queue_image")
                launch_argv = [
                    sys.executable,
                    "-u",
                    str(TASK_RUNNER),
                    "--task",
                    "image_space",
                    "--scope",
                    str(scope_choice_task),
                    "--dataset",
                    dataset_key_task,
                    "--split",
                    str(split_task),
                    "--datadir",
                    SIM_FIXED_DATADIR,
                    "--max_images_per_class",
                    str(int(max_images_task)),
                    "--fourier_low_freq_size",
                    str(int(fourier_size_task)),
                    "--lab_bins_per_channel",
                    str(int(lab_bins_task)),
                    "--lab_pair_samples",
                    str(int(lab_pairs_task)),
                    "--rng_seed",
                    str(int(rng_seed_task)),
                    "--device",
                    _fixed_similarity_device(),
                ]
                if recompute_task:
                    launch_argv.append("--recompute")
                image_count_label = "all images" if int(max_images_task) <= 0 else f"{int(max_images_task)} images/class"
                lab_pair_label = "all LAB pairs" if int(lab_pairs_task) <= 0 else f"{int(lab_pairs_task)} LAB pairs/class"
                image_scope_labels = {
                    "within": "intra spread",
                    "inter": "inter distance",
                    "geometry": "geometry",
                    "both": "all",
                }
                launch_jobs = []
                for metric_key in selected_image_metrics:
                    image_scope = image_metric_scope.get(str(metric_key), "within")
                    job_argv = list(launch_argv)
                    scope_pos = job_argv.index("--scope") + 1
                    job_argv[scope_pos] = str(image_scope)
                    label_scope = image_metric_labels.get(str(metric_key), image_scope_labels.get(str(image_scope), str(image_scope)))
                    launch_jobs.append(
                        {
                            "argv": job_argv,
                            "label": f"Image space | {label_scope} | {dataset_key_task} | {split_task} | {image_count_label} | {lab_pair_label}",
                        }
                    )
                scope_label = "+".join(image_metric_labels.get(str(metric), str(metric)) for metric in selected_image_metrics)
                launch_label = f"Image space | {scope_label} | {dataset_key_task} | {split_task} | {image_count_label} | {lab_pair_label}"
            else:
                batch_size_task = 32
                max_images_task = _sidebar_single_choice(
                    "Images / class",
                    [0, 128, 256, 512],
                    "sim_task_max_imgs_dino",
                    format_func=lambda x: "Full" if int(x) <= 0 else str(x),
                    default_index=0,
                )
                semantic_metric_labels = {key: label for key, label, _scope in SEMANTIC_TASK_METRIC_OPTIONS}
                semantic_metric_scope = {key: scope for key, _label, scope in SEMANTIC_TASK_METRIC_OPTIONS}
                selected_semantic_metrics = _sidebar_multi_choice(
                    "Metrics",
                    options=[key for key, _label, _scope in SEMANTIC_TASK_METRIC_OPTIONS],
                    default=[key for key, _label, _scope in SEMANTIC_TASK_METRIC_OPTIONS],
                    key="sim_task_dino_metric_groups",
                    format_func=lambda x: semantic_metric_labels.get(x, x),
                )
                if not selected_semantic_metrics:
                    selected_semantic_metrics = [key for key, _label, _scope in SEMANTIC_TASK_METRIC_OPTIONS]
                selected_semantic_scopes = list(dict.fromkeys(semantic_metric_scope.get(str(metric), "within") for metric in selected_semantic_metrics))
                if not selected_semantic_scopes:
                    selected_semantic_scopes = ["geometry"]
                preview_scope = "semantic_geometry" if "geometry" in selected_semantic_scopes else (
                    "semantic_inter" if "inter" in selected_semantic_scopes else "semantic_within"
                )
                if preview_scope == "semantic_geometry":
                    preview_key = {
                        "dataset_key": dataset_key_task,
                        "use_train": False,
                        "max_images_per_class": int(max_images_task),
                        "batch_size": int(batch_size_task),
                        "source_kind": "dino",
                        "density_k": int(SEMANTIC_GEOMETRY_DENSITY_K),
                        "purity_ks": list(SEMANTIC_GEOMETRY_PURITY_KS),
                        "margin_k": int(SEMANTIC_GEOMETRY_MARGIN_K),
                        "margin_anchor_samples_per_class": int(SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS),
                        "margin_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
                        "metrics_version": SEMANTIC_GEOMETRY_CACHE_VERSION,
                    }
                elif preview_scope == "semantic_inter":
                    preview_key = {
                        "dataset_key": _INTER_DATASET_TO_COMPUTE_KEY.get(str(dataset_key_task), str(dataset_key_task)),
                        "use_train": False,
                        "max_images_per_class": int(max_images_task),
                        "batch_size": int(batch_size_task),
                        "source_kind": "dino",
                        "pairwise_target_samples": int(SEMANTIC_PAIRWISE_TARGET_SAMPLES),
                        "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
                        "metrics_version": SEMANTIC_INTER_CACHE_VERSION,
                    }
                else:
                    preview_key = {
                        "dataset_key": dataset_key_task,
                        "use_train": False,
                        "max_images_per_class": int(max_images_task),
                        "batch_size": int(batch_size_task),
                        "source_kind": "dino",
                        "pairwise_target_samples": int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES),
                        "pairwise_rng_seed": int(SEMANTIC_PAIRWISE_RNG_SEED),
                        "metrics_version": SEMANTIC_WITHIN_CACHE_VERSION,
                    }
                cache_preview = class_similarity_cache_path(preview_scope, preview_key)
                st.caption(f"Cache target preview ({preview_scope}): `{cache_preview}`")
                launch_clicked = st.button("Queue pretrained recompute", type="primary", key="sim_queue_dino")
                launch_argv = [
                    sys.executable,
                    "-u",
                    str(TASK_RUNNER),
                    "--task",
                    "semantic_dino",
                    "--dataset",
                    dataset_key_task,
                    "--split",
                    "test",
                    "--datadir",
                    SIM_FIXED_DATADIR,
                    "--max_images_per_class",
                    str(int(max_images_task)),
                    "--batch_size",
                    str(int(batch_size_task)),
                    "--pairwise_target_samples",
                    str(int(SEMANTIC_PAIRWISE_TARGET_SAMPLES)),
                    "--within_pairwise_target_samples",
                    str(int(SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES)),
                    "--pairwise_rng_seed",
                    str(int(SEMANTIC_PAIRWISE_RNG_SEED)),
                    "--device",
                    _fixed_similarity_device(),
                ]
                launch_argv.append("--recompute")
                image_count_label = "full" if int(max_images_task) <= 0 else f"{int(max_images_task)}/class"
                launch_jobs = []
                for metric_key in selected_semantic_metrics:
                    metric_scope = semantic_metric_scope.get(str(metric_key), "within")
                    job_argv = list(launch_argv)
                    job_argv.extend(["--semantic_scope", str(metric_scope)])
                    metric_label = semantic_metric_labels.get(str(metric_key), str(metric_key))
                    launch_jobs.append(
                        {
                            "argv": job_argv,
                            "label": f"Pretrained emb | {metric_label} | {dataset_key_task} | test | {image_count_label} | bs=32",
                        }
                    )
                scope_label = ", ".join(semantic_metric_labels.get(str(s), str(s)) for s in selected_semantic_metrics)
                launch_label = (
                    f"Pretrained emb | {dataset_key_task} | test | {image_count_label} | bs=32 | "
                    f"{scope_label}"
                )
        else:
            selected_population_key = "ssl" if str(task_kind) == "custom_ssl" else "originals"
            selected_population_label = dict(DATA_POPULATION_OPTIONS).get(selected_population_key, selected_population_key)
            dataset_key_task = ", ".join(str(cfg["train_dataset"]) for cfg in CUSTOM_TRAINING_DATASETS.values())
            st.caption(
                f"{selected_population_label} custom embeddings only. "
                "Training datasets: CIFAR, MNIST, and ImageNet complete class spaces."
            )
            st.caption(
                "Data-geometry custom embedding models are saved separately from experiment results. "
                f"Output root: `{CUSTOM_RESULT_ROOT}`."
            )
            missing_specs = _missing_custom_model_specs({selected_population_key})
            st.caption(f"Missing checkpoints: **{len(missing_specs)}**")
            with st.expander("Custom model availability", expanded=False):
                _render_custom_model_readiness(
                    _cached_custom_model_runs(CUSTOM_RESULT_ROOT),
                    population_filter={selected_population_key},
                )
            queue_missing_clicked = st.button(
                f"Queue missing {selected_population_label.lower()} models",
                type="primary",
                key=f"sim_queue_missing_custom_{selected_population_key}",
            )
            if queue_missing_clicked:
                if not missing_specs:
                    st.info(f"All expected {selected_population_label.lower()} custom embedding checkpoints are already saved.")
                else:
                    _ensure_sim_slots()
                    slots_now = st.session_state.get("_sim_slots", [])
                    state_now = _sim_slot_state(slots_now[queue_slot_idx])
                    if str(state_now.get("status") or "").lower() in {"launching", "running"}:
                        st.error(f"{_SIM_QUEUE_LABELS[queue_slot_idx]} is busy. Pick an idle queue or wait.")
                    else:
                        jobs = []
                        for spec in missing_specs:
                            label = (
                                f"Custom {str(spec['population_label']).lower()} emb | {spec['dataset_label']} | {spec['model']} | "
                                f"seed {int(spec['seed'])}"
                            )
                            jobs.append({"config": _custom_train_job_for_spec(spec), "label": label})
                        queue_label = f"Custom {selected_population_label.lower()} training | {len(jobs)} queued jobs"
                        _queue_jobs_pending(
                            queue_slot_idx,
                            jobs,
                            label=queue_label,
                            task_kind=f"custom_{selected_population_key}_train",
                        )
                        st.session_state["sim_queue_expanded_id"] = int(queue_slot_idx)
                        st.success(f"Queued {len(jobs)} missing custom model job(s) into {_SIM_QUEUE_LABELS[queue_slot_idx]}.")
                    st.rerun()
            custom_runs_for_metrics = [
                r for r in _cached_custom_model_runs(CUSTOM_RESULT_ROOT)
                if _custom_method_population_key(str(r.get("method"))) == selected_population_key
            ]
            custom_scope_labels = {key: label for key, label, _scope in SEMANTIC_TASK_METRIC_OPTIONS}
            custom_metric_scope = {key: scope for key, _label, scope in SEMANTIC_TASK_METRIC_OPTIONS}
            selected_custom_scopes = _sidebar_multi_choice(
                "Custom metrics",
                options=[key for key, _label, _scope in SEMANTIC_TASK_METRIC_OPTIONS],
                default=[key for key, _label, _scope in SEMANTIC_TASK_METRIC_OPTIONS],
                key="sim_task_custom_metric_groups",
                format_func=lambda x: custom_scope_labels.get(x, x),
            )
            if not selected_custom_scopes:
                selected_custom_scopes = [key for key, _label, _scope in SEMANTIC_TASK_METRIC_OPTIONS]
            metric_jobs = []
            for run in custom_runs_for_metrics:
                for seed in run.get("seeds", []) or []:
                    for metric_key in selected_custom_scopes:
                        metric_scope = custom_metric_scope.get(str(metric_key), "within")
                        metric_label = custom_scope_labels.get(str(metric_key), str(metric_key))
                        pop_label = dict(DATA_POPULATION_OPTIONS).get(_custom_method_population_key(str(run.get("method"))), str(run.get("method")))
                        label = f"Custom {pop_label.lower()} metrics ({metric_label}) | {run.get('dataset')} | {run.get('model')} | seed {int(seed)}"
                        metric_jobs.append({"argv": _custom_metrics_argv_for_run(run, int(seed), [metric_scope]), "label": label})
            compute_metrics_clicked = st.button(
                f"Compute {selected_population_label.lower()} geometry metrics",
                key=f"sim_queue_custom_metrics_{selected_population_key}",
                disabled=not metric_jobs,
            )
            if compute_metrics_clicked:
                _ensure_sim_slots()
                slots_now = st.session_state.get("_sim_slots", [])
                state_now = _sim_slot_state(slots_now[queue_slot_idx])
                if str(state_now.get("status") or "").lower() in {"launching", "running"}:
                    st.error(f"{_SIM_QUEUE_LABELS[queue_slot_idx]} is busy. Pick an idle queue or wait.")
                else:
                    queue_label = f"Custom {selected_population_label.lower()} metrics | {len(metric_jobs)} queued jobs"
                    _queue_jobs_pending(
                        queue_slot_idx,
                        metric_jobs,
                        label=queue_label,
                        task_kind=f"custom_{selected_population_key}_metrics",
                    )
                    st.session_state["sim_queue_expanded_id"] = int(queue_slot_idx)
                    st.success(f"Queued {len(metric_jobs)} custom metric job(s) into {_SIM_QUEUE_LABELS[queue_slot_idx]}.")
                st.rerun()
    else:
        st.caption("Filter the result views. Filters apply where the selected fields exist.")
        pool_summary = _cached_pool_result_summary()
        custom_runs = _cached_custom_model_runs(CUSTOM_RESULT_ROOT)
        custom_model_opts = sorted(
            set(pool_summary.get("Model", pd.Series(dtype=object)).dropna().astype(str).tolist())
            | {str(r.get("model")) for r in custom_runs if str(r.get("model") or "").strip()}
        )
        pool_opts = sorted(
            {str(p) for p in pool_summary.get("Pool", pd.Series(dtype=object)).dropna().astype(str).tolist()},
            key=lambda v: (0, v) if v == "A" else (1, str(v)),
        )
        pool_variant_opts = sorted(
            {str(pv) for pv in pool_summary.get("Pool variant", pd.Series(dtype=object)).dropna().astype(str).tolist()},
            key=lambda v: int(v) if str(v).isdigit() else 999,
        )
        method_opts = sorted({str(m) for m in pool_summary.get("Method", pd.Series(dtype=object)).dropna().astype(str).tolist()})
        score_labels = POSTHOC_SCORE_LABELS
        if pool_opts:
            if _HAS_ST_PILLS:
                _dd_clamp_multi_pills("sim_filter_pools", pool_opts, pool_opts)
                st.pills("Pool", options=pool_opts, selection_mode="multi", key="sim_filter_pools")
            else:
                st.write("**Pool**")
                _dd_clamp_multi_pills("sim_filter_pools", pool_opts, pool_opts)
                _pool_cols = st.columns(min(4, max(1, len(pool_opts))))
                for _i, _p in enumerate(pool_opts):
                    with _pool_cols[_i % len(_pool_cols)]:
                        st.checkbox(_p, key=f"sim_filter_pool_{_p}")
        if pool_variant_opts:
            if _HAS_ST_PILLS:
                _dd_clamp_multi_pills("sim_filter_pool_variants", pool_variant_opts, pool_variant_opts)
                st.pills("Pool variant", options=pool_variant_opts, selection_mode="multi", key="sim_filter_pool_variants")
            else:
                st.write("**Pool variant**")
                _dd_clamp_multi_pills("sim_filter_pool_variants", pool_variant_opts, pool_variant_opts)
                _pv_cols = st.columns(min(4, max(1, len(pool_variant_opts))))
                for _i, _pv in enumerate(pool_variant_opts):
                    with _pv_cols[_i % len(_pv_cols)]:
                        st.checkbox(_pv, key=f"sim_filter_pool_variant_{_pv}")
        if method_opts:
            if _HAS_ST_PILLS:
                _dd_clamp_multi_pills("sim_filter_methods", method_opts, method_opts)
                st.pills("Method", options=method_opts, selection_mode="multi", key="sim_filter_methods")
            else:
                st.write("**Method**")
                _dd_clamp_multi_pills("sim_filter_methods", method_opts, method_opts)
                _method_cols = st.columns(min(4, max(1, len(method_opts))))
                for _i, _m in enumerate(method_opts):
                    with _method_cols[_i % len(_method_cols)]:
                        st.checkbox(_m, key=f"sim_filter_method_{_m}")
        if custom_model_opts:
            st.write("**Model**")
            st.caption("Overall averages across all models by default.")
            model_scope_opts = ["Overall"] + list(custom_model_opts)
            st.radio(
                " ",
                options=model_scope_opts,
                index=0,
                key="sim_filter_model_scope",
                horizontal=True,
            )
        if _HAS_ST_PILLS:
            _dd_clamp_multi_pills(
                "sim_filter_knownness_scores",
                list(POSTHOC_SCORE_NAMES),
                [s for s in POSTHOC_SCORE_NAMES if POSTHOC_SCORE_DEFAULTS.get(s, True)],
            )
            st.pills(
                "Knownness Score",
                options=list(POSTHOC_SCORE_NAMES),
                selection_mode="multi",
                key="sim_filter_knownness_scores",
                format_func=lambda s: score_labels.get(str(s), str(s)),
            )
        else:
            st.write("**Knownness Score**")
            _dd_clamp_multi_pills(
                "sim_filter_knownness_scores",
                list(POSTHOC_SCORE_NAMES),
                [s for s in POSTHOC_SCORE_NAMES if POSTHOC_SCORE_DEFAULTS.get(s, True)],
            )
            _score_cols = st.columns(min(4, max(1, len(POSTHOC_SCORE_NAMES))))
            for _i, _s in enumerate(POSTHOC_SCORE_NAMES):
                with _score_cols[_i % len(_score_cols)]:
                    st.checkbox(score_labels.get(_s, _s), key=f"sim_filter_knownness_score_{_s}")
            st.session_state["sim_filter_knownness_scores"] = [
                s for s in POSTHOC_SCORE_NAMES if st.session_state.get(f"sim_filter_knownness_score_{s}", POSTHOC_SCORE_DEFAULTS.get(s, True))
            ]
        if st.button("Reset filters", key="sim_filter_reset"):
            st.session_state["sim_filter_model_scope"] = "Overall"
            st.session_state["sim_filter_knownness_scores"] = [s for s in POSTHOC_SCORE_NAMES if POSTHOC_SCORE_DEFAULTS.get(s, True)]
            st.session_state["sim_filter_pools"] = list(pool_opts)
            st.session_state["sim_filter_pool_variants"] = list(pool_variant_opts)
            st.session_state["sim_filter_methods"] = list(method_opts)
            st.rerun()

if section_choice == "Data geometry analysis":
    if launch_clicked:
        _ensure_sim_slots()
        slots = st.session_state.get("_sim_slots", [])
        state_now = _sim_slot_state(slots[queue_slot_idx])
        status_now = str(state_now.get("status") or "").lower()
        if status_now in {"launching", "running"}:
            st.error(f"{_SIM_QUEUE_LABELS[queue_slot_idx]} is busy. Pick an idle queue or wait.")
        elif not launch_argv and not launch_jobs:
            st.error("No command was built for this task.")
        else:
            try:
                task_kind_id = {
                    "image": "image_space",
                    "pretrained": "semantic_dino",
                    "custom": "custom_metrics",
                }.get(str(task_kind), str(task_kind))
                jobs_to_queue = launch_jobs or [{"argv": list(launch_argv), "label": launch_label}]
                _queue_jobs_pending(
                    queue_slot_idx,
                    jobs_to_queue,
                    label=launch_label or _sim_task_kind_display(task_kind_id),
                    task_kind=task_kind_id,
                )
                st.session_state["sim_queue_expanded_id"] = int(queue_slot_idx)
                job_count_msg = f"{len(jobs_to_queue)} job(s)" if len(jobs_to_queue) > 1 else str(launch_label)
                st.success(f"Queued {job_count_msg} into {_SIM_QUEUE_LABELS[queue_slot_idx]}.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    # ----- Queue cards (home-page style: 4 boxes in one row) -----
    _poll_running_job()
    st.subheader("Queues")
    queue_head_col1, queue_head_col2 = st.columns([3, 1])
    with queue_head_col1:
        st.caption("Each queue runs one background task; metric recomputes and custom-training jobs share the same four local slots.")
    with queue_head_col2:
        if st.button("Refresh", key="dataset_analysis_queue_refresh"):
            st.rerun()

    _ensure_sim_slots()
    slots = st.session_state.get("_sim_slots", [])
    if "sim_queue_expanded_id" not in st.session_state:
        st.session_state["sim_queue_expanded_id"] = None
    expanded_id = st.session_state.get("sim_queue_expanded_id")
    queue_cols = st.columns(4)
    for idx, slot in enumerate(slots):
        with queue_cols[idx]:
            state = _sim_slot_state(slot)
            progress = _sim_read_json(Path(slot.get("progress_path") or "")) or state.get("progress") or {}
            status = str(state.get("status") or "idle").strip().lower()
            if status not in {"idle", "pending", "launching", "running", "completed", "completed_with_failures", "failed", "cancelled"}:
                status = "idle"
            bg, border, accent = _sim_queue_status_color(status)
            summary_line = str(state.get("label") or slot.get("label") or "").strip() or "No job"
            progress_label, progress_current, progress_total, progress_stage, progress_text = _sim_queue_progress_values(state, progress)
            progress_pct = _sim_queue_progress_pct(state, progress)
            jobs_total = int(state.get("job_count") or len(state.get("pending_jobs") or []) or len(state.get("completed_jobs") or []) or len(state.get("failed_jobs") or []) or 0)
            jobs_done = int(len(state.get("completed_jobs") or state.get("completed") or []) + len(state.get("failed_jobs") or state.get("failed") or []))
            current_line = str(state.get("current_job_label") or progress_text or "No progress yet")
            progress_bar = _sim_bar_html(
                progress_label,
                progress_current or 0,
                progress_total or 0,
                fill=accent,
                text=progress_text,
                height=7,
            )
            current_pid = state.get("pid")
            is_expanded = expanded_id == idx

            st.markdown(
                (
                    f"<div style='background:{bg};border:1px solid {border};border-radius:10px;padding:12px 14px;"
                    f"margin-bottom:8px;position:relative;overflow:hidden;'>"
                    f"<div style='position:absolute;left:0;top:0;bottom:0;width:{progress_pct}%;background:{accent};opacity:0.18;'></div>"
                    f"<div style='position:relative;z-index:1;'>"
                    f"<div style='display:flex;justify-content:space-between;gap:8px;align-items:center;'>"
                    f"<div style='font-weight:700'>{html_escape.escape(_SIM_QUEUE_LABELS[idx])}</div>"
                    f"<div style='font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:{accent};"
                    "background:rgba(0,0,0,0.24);padding:2px 8px;border-radius:999px;'>"
                    f"{html_escape.escape(status.replace('_', ' ').title())}</div>"
                    "</div>"
                    f"<div style='margin-top:6px;font-size:0.82rem;color:rgba(255,255,255,0.92);'>{html_escape.escape(summary_line)}</div>"
                    f"<div style='font-size:0.8rem;color:rgba(255,255,255,0.9);margin-top:4px;'>Jobs: {jobs_done}/{jobs_total or '-'}</div>"
                    f"<div style='font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;'>Current: {html_escape.escape(current_line)}</div>"
                    f"{progress_bar}"
                    "</div></div>"
                ),
                unsafe_allow_html=True,
            )

            toggle_label = "Collapse" if is_expanded else "Expand"
            if st.button(toggle_label, key=f"sim_queue_toggle_{idx}", use_container_width=True):
                st.session_state["sim_queue_expanded_id"] = None if is_expanded else idx
                st.rerun()

            if status == "pending" and state.get("pending_jobs"):
                if st.button("Play", key=f"sim_queue_play_{idx}", use_container_width=True, type="primary"):
                    _launch_pending_custom_queue(idx)
                    st.rerun()
            elif status in {"launching", "running"} and current_pid:
                if st.button("Pause", key=f"sim_queue_pause_{idx}", use_container_width=True, type="primary"):
                    _sim_queue_kill_pid(current_pid)
                    updated = dict(state)
                    updated["status"] = "cancelled"
                    updated["ended_at"] = datetime.now().isoformat(timespec="seconds")
                    updated["exit_code"] = -1
                    updated["error"] = "Cancelled from dashboard."
                    _sim_write_json(Path(slot.get("state_path") or ""), updated)
                    st.rerun()

    expanded_slot = slots[expanded_id] if isinstance(expanded_id, int) and 0 <= expanded_id < len(slots) else None
    if expanded_slot is not None:
        expanded_state = _sim_slot_state(expanded_slot)
        expanded_progress = _sim_read_json(Path(expanded_slot.get("progress_path") or "")) or expanded_state.get("progress") or {}
        expanded_status = str(expanded_state.get("status") or "idle").strip().lower()
        expanded_status_disp = expanded_status.replace("_", " ").title()
        expanded_label = str(expanded_state.get("label") or expanded_slot.get("label") or "").strip() or "No job"
        expanded_pid = expanded_state.get("pid")
        exp_label, exp_current, exp_total, exp_stage, exp_text = _sim_queue_progress_values(expanded_state, expanded_progress)
        exp_progress_pct = _sim_queue_progress_pct(expanded_state, expanded_progress)
        bg, border, accent = _sim_queue_status_color(expanded_status)
        details = st.container(border=True)
        with details:
            head_cols = st.columns([4, 1, 1, 1, 1])
            with head_cols[0]:
                st.markdown(f"**{_SIM_QUEUE_LABELS[expanded_id]}**")
                st.caption(expanded_label)
            with head_cols[1]:
                st.caption(f"Status: {expanded_status_disp}")
            with head_cols[2]:
                if st.button("Collapse", key=f"sim_queue_collapse_{expanded_id}", use_container_width=True):
                    st.session_state["sim_queue_expanded_id"] = None
                    st.rerun()
            with head_cols[3]:
                if expanded_status == "pending" and expanded_state.get("pending_jobs"):
                    if st.button("Play", key=f"sim_queue_play_detail_{expanded_id}", use_container_width=True, type="primary"):
                        _launch_pending_custom_queue(expanded_id)
                        st.rerun()
                elif expanded_status in {"failed", "completed_with_failures"} and (expanded_state.get("failed_jobs") or expanded_state.get("failed")):
                    if st.button("Rerun failed", key=f"sim_queue_rerun_failed_detail_{expanded_id}", use_container_width=True, type="primary"):
                        _custom_queue_retry_failed(expanded_id)
                        st.rerun()
                elif expanded_status in {"launching", "running"} and expanded_pid:
                    if st.button("Pause", key=f"sim_queue_pause_detail_{expanded_id}", use_container_width=True, type="primary"):
                        _sim_queue_kill_pid(expanded_pid)
                        updated = dict(expanded_state)
                        updated["status"] = "cancelled"
                        updated["ended_at"] = datetime.now().isoformat(timespec="seconds")
                        updated["exit_code"] = -1
                        updated["error"] = "Cancelled from dashboard."
                        _sim_write_json(Path(expanded_slot.get("state_path") or ""), updated)
                        st.rerun()
            with head_cols[4]:
                if expanded_status != "idle":
                    if st.button("Reset queue", key=f"sim_queue_reset_detail_{expanded_id}", use_container_width=True):
                        _custom_queue_reset_to_idle(expanded_id)
                        st.rerun()

            tab_running, tab_completed = st.tabs(["Running jobs", "Completed runs"])

            with tab_running:
                top_cols = st.columns(2)
                with top_cols[0]:
                    st.caption(f"Task: {_sim_task_kind_display(expanded_state.get('task_kind'))}")
                    st.caption(f"Stage: {html_escape.escape(str(expanded_state.get('stage_label') or expanded_progress.get('stage_label') or '-'))}")
                    st.caption(f"Started: {html_escape.escape(str(expanded_state.get('started_at') or '-'))}")
                    st.caption(f"PID: {html_escape.escape(str(expanded_pid or '-'))}")
                with top_cols[1]:
                    st.caption(f"Log: {html_escape.escape(str(expanded_slot.get('log_path') or '-'))}")
                    st.caption(f"Progress: {html_escape.escape(str(expanded_slot.get('progress_path') or '-'))}")
                    st.caption(f"Launcher: {html_escape.escape(str(expanded_slot.get('launcher_path') or '-'))}")
                    if expanded_state.get("ended_at"):
                        st.caption(f"Ended: {html_escape.escape(str(expanded_state.get('ended_at')))}")
                    if expanded_state.get("exit_code") is not None:
                        st.caption(f"Exit code: {html_escape.escape(str(expanded_state.get('exit_code')))}")
                if expanded_state.get("error"):
                    st.error(str(expanded_state.get("error")))
                st.caption(f"Current: {expanded_label}")
                if expanded_state.get("cmd_display"):
                    with st.expander("Command", expanded=False):
                        st.code(expanded_state["cmd_display"])

            with tab_completed:
                completed_rows = list(expanded_state.get("completed_jobs") or expanded_state.get("completed") or [])
                failed_rows = list(expanded_state.get("failed_jobs") or expanded_state.get("failed") or [])
                if not completed_rows and not failed_rows:
                    st.caption("No completed or failed jobs yet.")
                else:
                    if completed_rows:
                        st.caption(f"Completed: {len(completed_rows)}")
                        for i, job in enumerate(completed_rows, 1):
                            st.caption(f"{i}. {html_escape.escape(str(job.get('label') or f'Job {i}'))}")
                    if failed_rows:
                        st.caption(f"Failed: {len(failed_rows)}")
                        for i, job in enumerate(failed_rows, 1):
                            st.caption(f"{i}. {html_escape.escape(str(job.get('label') or f'Job {i}'))}")

st.markdown("---")

if section_choice == "Data visualization":
    st.caption(
        "Augmentation preview: each row uses the same deterministic training sample. "
        "Positive uses the dataloader's paired curated RandAugment v2 path; Negative samples from the saved `.pt` bank by global train index."
    )

    datadir_path = resolve_result_path(SIM_FIXED_DATADIR)
    VIZ_DATASETS = ["cifar10", "cifar100", "mnist", "emnist", "imagenet"]
    VIZ_DATASET_LABELS = {
        "mnist": "MNIST",
        "emnist": "EMNIST Letters",
        "cifar10": "CIFAR-10",
        "cifar100": "CIFAR-100",
        "imagenet": "ImageNet-64",
    }

    def _parse_known_classes_csv(s: str) -> list[int]:
        s = (s or "").strip()
        if not s:
            return [0, 1, 2, 3, 4]
        return [int(p.strip()) for p in s.split(",") if p.strip()]

    def _row_three(x0, cap0, x1, cap1, x2, cap2, dataset_key):
        n0 = int(x0.size(0))
        for i in range(n0):
            w0 = white_panel_like_tensor(x0[i])
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(aug_to_display(x0[i], dataset_key), caption=f"{cap0} {i + 1}", use_container_width=True)
            with c2:
                if x1 is None or i >= int(x1.size(0)):
                    st.image(w0, caption=f"{cap1} {i + 1}", use_container_width=True)
                else:
                    st.image(aug_to_display(x1[i], dataset_key), caption=f"{cap1} {i + 1}", use_container_width=True)
            with c3:
                if x2 is None or i >= int(x2.size(0)):
                    st.image(w0, caption=f"{cap2} {i + 1}", use_container_width=True)
                else:
                    st.image(aug_to_display(x2[i], dataset_key), caption=f"{cap2} {i + 1}", use_container_width=True)

    cache_col, clear_col = st.columns([3, 1])
    with cache_col:
        keep_viz_bank_cached = st.checkbox(
            "Keep OpenMix bank cached after preview",
            value=False,
            key="data_viz_keep_openmix_bank_cached",
            help="Off by default so Streamlit does not keep a large bank tensor in RAM after rendering.",
        )
    skip_viz_bank_load = False
    with clear_col:
        if st.button("Clear preview memory", key="data_viz_clear_bank_cache"):
            did_clear = clear_viz_bank_cache()
            skip_viz_bank_load = True
            st.success("Cleared." if did_clear else "No cache.")

    ctrl_a, ctrl_b, ctrl_c = st.columns([2, 1, 2])
    with ctrl_a:
        if st.session_state.get("data_viz_aug_ds") not in VIZ_DATASETS:
            st.session_state["data_viz_aug_ds"] = VIZ_DATASETS[0]
        ds_aug = st.selectbox(
            "Dataset",
            options=VIZ_DATASETS,
            key="data_viz_aug_ds",
            format_func=lambda x: VIZ_DATASET_LABELS.get(x, x),
        )
    with ctrl_b:
        n_aug_show = st.number_input("Samples", min_value=1, max_value=5000, value=4, step=1, key="data_viz_n_aug")
    with ctrl_c:
        known_csv = st.text_input(
            "Known classes",
            value="0,1,2,3,4",
            key="data_viz_known_csv",
            help="Comma-separated training classes. Bank lookup uses each row's global train index.",
        )
    try:
        known_classes = _parse_known_classes_csv(known_csv)
    except ValueError:
        known_classes = [0, 1, 2, 3, 4]
        st.warning("Invalid known-classes field; using `0,1,2,3,4`.")

    bank_candidates = discover_openmix_bank_paths(ds_aug, datadir_path)
    if bank_candidates:
        opt_paths = [str(p.resolve()) for p in bank_candidates]
        bank_pick_key = "data_viz_bank_pick_path"
        if st.session_state.get(bank_pick_key) not in opt_paths:
            st.session_state[bank_pick_key] = opt_paths[0]

        def _bank_pick_label(path_str: str):
            p = Path(path_str)
            return f"{p.name} ({openmix_bank_dataset_stem(ds_aug)} bank)"

        bank_path = Path(
            st.selectbox(
                "OpenMix bank file",
                options=opt_paths,
                format_func=_bank_pick_label,
                key=bank_pick_key,
                help="Full training-set bank; rows are addressed by global training index.",
            )
        )
    else:
        st.warning(
            f"No bank found under `{datadir_path / 'openmix_neg_banks'}` for `{ds_aug}`. "
            "Use a manual path or precompute the bank."
        )
        manual_bank = st.text_input("Manual bank `.pt` path", value="", key="data_viz_manual_bank_path").strip()
        bank_path = Path(manual_bank) if manual_bank else resolve_openmix_bank_path(ds_aug, 32, 5, datadir_path, "")

    if ds_aug in {"mnist", "emnist"}:
        BANK_AUG_NAMES = ("openmixup", "shuffle", "noise", "black", "white")
    else:
        BANK_AUG_NAMES = ("openmixup", "opencutout", "opencutmix", "shuffle", "smoothshuffle", "cutpaste")
    BANK_NEG_VIZ_LABELS = {"bank_random": "Random bank mix"}
    BANK_NEG_VIZ_LABELS.update({f"bank_slot:{i}": f"{name} (slot {i})" for i, name in enumerate(BANK_AUG_NAMES)})

    neg_mode = st.selectbox(
        "Negative type",
        options=list(BANK_NEG_VIZ_LABELS.keys()),
        format_func=lambda m: BANK_NEG_VIZ_LABELS.get(m, m),
        key="data_viz_neg_mode",
    )

    random_pool = list(range(len(BANK_AUG_NAMES)))
    if neg_mode == "bank_random":
        selected_names = st.multiselect(
            "Random bank mix pool",
            options=list(BANK_AUG_NAMES),
            default=list(BANK_AUG_NAMES),
            key="data_viz_random_bank_pool",
            help="Only used for Random bank mix. Matches `--openmix_bank_active_augs` style slot selection.",
        )
        random_pool = [BANK_AUG_NAMES.index(name) for name in selected_names if name in BANK_AUG_NAMES]

    try:
        from dataloading.dataloader import get_osr_centralized_loaders
        from torch.utils.data import DataLoader

        train_bs = max(int(n_aug_show), 32)
        preview_args = SimpleNamespace(dataset=ds_aug, sampling_mode="uniform", num_workers=0, device="cpu")
        loader_pos, _, _ = get_osr_centralized_loaders(
            ds_aug,
            str(datadir_path),
            known_classes=known_classes,
            train_bs=train_bs,
            test_bs=256,
            drop_last=False,
            positive_aug="pair:rand-augment-v2",
            args=preview_args,
            return_train_sample_index=True,
            train_shuffle=False,
        )
        loader_pos = DataLoader(loader_pos.dataset, batch_size=train_bs, shuffle=False, drop_last=False)
        batch = next(iter(loader_pos))
        if len(batch) == 4:
            X_no_aug, X_pos_ra, y_batch, sample_idx_batch = batch
        else:
            X_no_aug, y_batch, sample_idx_batch = batch
            X_pos_ra = None
        X_no_aug = X_no_aug[: int(n_aug_show)].clone()
        X_pos_ra = X_pos_ra[: int(n_aug_show)].clone() if X_pos_ra is not None else None
        sample_idx_batch = sample_idx_batch[: int(n_aug_show)].clone()
    except Exception as exc:
        X_no_aug = X_pos_ra = sample_idx_batch = None
        st.error(f"Could not build preview batch: {exc}")

    bank_tensor = None
    bank_err = None
    if X_no_aug is not None:
        if skip_viz_bank_load:
            bank_err = "Preview bank load skipped after clearing memory. Rerun or change a control to load again."
        else:
            if not keep_viz_bank_cached:
                clear_viz_bank_cache()
            bank_tensor, bank_err = load_openmix_bank_tensor(st.session_state, bank_path, False)
        if bank_err:
            st.error(bank_err)
        elif bank_tensor is not None:
            st.caption(f"Using bank: `{bank_path}` with shape `{tuple(bank_tensor.shape)}` on CPU.")

    X_neg_col = None
    if X_no_aug is not None and bank_tensor is not None and sample_idx_batch is not None:
        pool_arg = random_pool if neg_mode == "bank_random" else None
        X_neg_col, err = negatives_from_openmix_bank_tensor(
            sample_idx_batch.cpu(),
            bank_tensor,
            neg_mode,
            random_aug_indices=pool_arg,
        )
        if err:
            st.error(err)
            X_neg_col = None

    if X_no_aug is not None:
        aug_subtabs = st.tabs(["Basic", "Positive", "Negative", "Combined"])
        with aug_subtabs[0]:
            st.caption("Basic: normalized training tensor only.")
            _row_three(X_no_aug, "Original", None, "Positive (n/a)", None, "Negative (n/a)", ds_aug)
        with aug_subtabs[1]:
            st.caption("Positive: actual paired curated RandAugment v2 output from the dataloader.")
            _row_three(X_no_aug, "Original", X_pos_ra, "RandAugment v2", None, "Negative (n/a)", ds_aug)
        with aug_subtabs[2]:
            st.caption("Negative: sampled from the selected saved bank slot or random bank pool.")
            _row_three(X_no_aug, "Original", None, "Positive (n/a)", X_neg_col, BANK_NEG_VIZ_LABELS.get(neg_mode, neg_mode), ds_aug)
        with aug_subtabs[3]:
            st.caption("Combined: paired RandAugment plus the same bank-backed negative selection.")
            n_common = int(X_no_aug.size(0))
            if X_pos_ra is not None:
                n_common = min(n_common, int(X_pos_ra.size(0)))
            if X_neg_col is not None:
                n_common = min(n_common, int(X_neg_col.size(0)))
            _row_three(
                X_no_aug[:n_common],
                "Original",
                X_pos_ra[:n_common] if X_pos_ra is not None else None,
                "RandAugment",
                X_neg_col[:n_common] if X_neg_col is not None else None,
                BANK_NEG_VIZ_LABELS.get(neg_mode, neg_mode),
                ds_aug,
            )

    if not keep_viz_bank_cached:
        bank_tensor = None
        X_neg_col = None
        clear_viz_bank_cache()

elif section_choice == "Negative bank tools":
    st.caption("Create a new OpenMix negative bank or recompute an existing one for a selected dataset.")
    dataset_key = st.radio(
        "Dataset",
        options=[k for k, _ in NEGATIVE_BANK_DATASET_OPTIONS],
        horizontal=True,
        key="negative_bank_dataset_key",
        format_func=lambda x: dict(NEGATIVE_BANK_DATASET_OPTIONS).get(x, x),
    )
    data_dir = Path(SIM_FIXED_DATADIR)
    bank_options = discover_openmix_bank_paths(dataset_key, data_dir)
    default_bank_path = resolve_openmix_bank_path(dataset_key, 32, 5, data_dir, "")
    action_col, params_col = st.columns([1.4, 1.6])
    with action_col:
        action_label = st.radio(
            "Action",
            options=["Create if missing", "Recompute now"],
            horizontal=True,
            key="negative_bank_action",
        )
        max_grabcut = st.slider("Max GrabCut", min_value=1, max_value=64, value=32, key="negative_bank_gc")
        num_versions = st.slider("Versions per augmentation", min_value=1, max_value=10, value=5, key="negative_bank_nv")
        grid_size = st.selectbox("Grid size", options=[1, 2, 3, 4], index=1, key="negative_bank_grid")
        launch_btn = st.button("Launch bank job", type="primary", use_container_width=True, key="negative_bank_launch")
    with params_col:
        st.markdown("### Current files")
        if bank_options:
            st.caption(f"{len(bank_options)} bank file(s) found for this dataset.")
            st.code("\n".join(str(p) for p in bank_options[:8]), language="text")
            if len(bank_options) > 8:
                st.caption(f"Showing first 8 of {len(bank_options)} files.")
        else:
            st.info("No precomputed bank files found yet for this dataset.")
        st.markdown("### Selected target")
        st.code(str(default_bank_path), language="text")
        last_launch = st.session_state.get("negative_bank_last_launch")
        if isinstance(last_launch, dict) and last_launch.get("dataset") == dataset_key:
            st.caption(f"Last launch: {last_launch.get('action')} | PID {last_launch.get('pid')} | {last_launch.get('timestamp')}")
            st.caption(f"Log: {last_launch.get('log_path')}")
    if launch_btn:
        action = "recompute" if action_label == "Recompute now" else "create"
        with st.spinner("Starting negative bank job..."):
            log_path, cmd = _launch_negative_bank_job(
                dataset_key,
                action=action,
                max_grabcut=int(max_grabcut),
                num_versions=int(num_versions),
                grid_size=int(grid_size),
            )
        st.success(f"Started {action_label.lower()} for {dataset_key}. Log: {log_path}")
        st.code(subprocess.list2cmdline(cmd), language="bash")

elif section_choice == "Data geometry analysis":
    st.caption(
        "Queue input-data geometry jobs, rerun evaluations, and inspect within-known or known-unknown geometry metrics. "
        "DINO and custom embeddings here are fixed data-manifold views, not trained OSR method representations."
    )
    legacy_kind = st.session_state.get("results_analysis_kind_v2")
    if legacy_kind in {"Train test diversity", "Pool diversity"}:
        st.session_state["results_analysis_kind_v2"] = "Known-unknown inter-class diversity"
    elif legacy_kind == "Inter class diversity":
        st.session_state["results_analysis_kind_v2"] = "Within-known inter-class diversity"
    elif legacy_kind == "Intra class diversity":
        st.session_state["results_analysis_kind_v2"] = "Within-known global spread"
    elif legacy_kind == "Known-unknown intra-class/pool diversity":
        st.session_state["results_analysis_kind_v2"] = "Known-unknown inter-class diversity"
    elif legacy_kind == "Neighborhood purity":
        st.session_state["results_analysis_kind_v2"] = "Within-known neighborhood purity"
    elif legacy_kind == "Mean class margin":
        st.session_state["results_analysis_kind_v2"] = "Within-known mean class margin"
    analysis_groups = {
        "Intra-class": [
            "Within-known global spread",
            "Within-known local spread",
            "Within-known neighborhood density",
            "Within-known intrinsic dimension",
        ],
        "Inter-class": [
            "Within-known inter-class diversity",
            "Known-unknown inter-class diversity",
            "Within-known neighborhood purity",
            "Within-known mean class margin",
            "Known-unknown neighborhood purity",
            "Known-unknown mean class margin",
        ],
    }
    current_kind = st.session_state.get("results_analysis_kind_v2") or "Within-known global spread"
    current_group = next(
        (group for group, options in analysis_groups.items() if current_kind in options),
        "Intra-class",
    )
    if st.session_state.get("results_analysis_group_v2") not in analysis_groups:
        st.session_state["results_analysis_group_v2"] = current_group
    analysis_group = st.radio(
        "Metric category",
        list(analysis_groups.keys()),
        horizontal=True,
        index=list(analysis_groups.keys()).index(current_group),
        key="results_analysis_group_v2",
    )
    group_options = analysis_groups[analysis_group]
    if current_kind not in group_options:
        st.session_state["results_analysis_kind_v2"] = group_options[0]
    result_kind = st.radio(
        "Analysis type",
        group_options,
        horizontal=True,
        key="results_analysis_kind_v2",
    )
    dataset_labels = [label for _, label in _DIVERSITY_DATASET_OPTIONS]
    dataset_label_to_key = {label: key for key, label in _DIVERSITY_DATASET_OPTIONS}
    selected_dataset_label = st.radio(
        "Dataset",
        options=dataset_labels,
        horizontal=True,
        key="data_diversity_dataset_selector_v2",
    )
    selected_dataset_key = dataset_label_to_key[selected_dataset_label]
    population_labels = [label for _key, label in DATA_POPULATION_OPTIONS]
    selected_population_label = st.radio(
        "Custom embedding",
        options=population_labels,
        horizontal=True,
        key="data_custom_embedding_population_v2",
    )
    selected_population_key = next(
        (key for key, label in DATA_POPULATION_OPTIONS if label == selected_population_label),
        "originals",
    )
    geometry_analysis = result_kind in {
        "Within-known neighborhood density",
        "Within-known intrinsic dimension",
        "Within-known neighborhood purity",
        "Within-known mean class margin",
        "Known-unknown neighborhood purity",
        "Known-unknown mean class margin",
    }
    known_unknown_geometry = result_kind in {"Known-unknown neighborhood purity", "Known-unknown mean class margin"}
    intra_global_analysis = result_kind == "Within-known global spread"
    intra_local_analysis = result_kind == "Within-known local spread"
    intra_density_analysis = result_kind == "Within-known neighborhood density"
    intra_id_analysis = result_kind == "Within-known intrinsic dimension"
    within_analysis = (
        intra_global_analysis
        or intra_local_analysis
        or intra_density_analysis
        or intra_id_analysis
        or (geometry_analysis and not known_unknown_geometry)
    )
    if result_kind in {"Within-known inter-class diversity", "Known-unknown inter-class diversity"}:
        metric_family = "Custom embedding metrics"
        st.caption("Known-known and known-unknown inter-class diversity tables use custom embeddings.")
    else:
        metric_family = st.radio(
            "Metric family",
            ["Custom embedding metrics", "Pretrained embedding metrics", "Image space metrics"],
            horizontal=True,
            key="results_metric_family_v2",
        )

    if within_analysis or known_unknown_geometry:
        dataset_key = _known_unknown_dataset_key(selected_dataset_key) if known_unknown_geometry else _known_side_dataset_key(selected_dataset_key)
        st.markdown(f"### {dict(_DIVERSITY_DATASET_OPTIONS).get(dataset_key, dataset_key)}")
        geometry_prefixes = ()
        geometry_metric_kind = "purity" if "purity" in result_kind.lower() else "margin"
        geometry_relation = "known_unknown" if known_unknown_geometry else "within"
        if intra_density_analysis:
            geometry_prefixes = ("neighborhood_density",)
        elif intra_id_analysis:
            geometry_prefixes = ("intrinsic_dimension",)
        elif "purity" in result_kind.lower():
            geometry_prefixes = ("neighborhood_purity", "neighborhood_neighbor_share")
        elif "margin" in result_kind.lower():
            geometry_prefixes = ("class_margin_other_minus_same", "class_margin_same_minus_other")
        if geometry_analysis and metric_family == "Image space metrics":
            geometry_payload = _cached_image_geometry(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
            )
            if intra_density_analysis or intra_id_analysis:
                _render_semantic_geometry_tables(
                    _filter_geometry_payload(geometry_payload, geometry_prefixes),
                    key_prefix=f"image_geometry_{dataset_key}_{result_kind}",
                    title=f"Image Space {result_kind}",
                    dataset_key=selected_dataset_key,
                )
            else:
                _render_geometry_metric_scope_tables(
                    _filter_geometry_payload(geometry_payload, geometry_prefixes),
                    dataset_key=selected_dataset_key,
                    metric_kind=geometry_metric_kind,
                    relation=geometry_relation,
                    key_prefix=f"image_geometry_{dataset_key}_{result_kind}",
                    title=f"Image Space {result_kind}",
                )
        elif metric_family == "Image space metrics":
            rows = _cached_within_class_diversity(
                SIM_FIXED_DATADIR,
                (dataset_key,),
                False,
                128,
                4,
                8,
                512,
                0,
            )
            df = pd.DataFrame(rows)
            if df.empty:
                st.info("No image-space diversity rows available.")
            else:
                metric_filter = None
                if intra_global_analysis:
                    metric_filter = "Global intra-class spread"
                elif intra_local_analysis:
                    metric_filter = "Local intra-class spread"
                if metric_filter is not None:
                    df = df[df["metric_label"].astype(str) == metric_filter].copy()
                if dataset_key == "cifar10-100":
                    _render_pool_intra_diversity(df, key_prefix=f"image_pool_intra_{dataset_key}")
                    df = _cifar10_class_only(df)
                st.markdown(f"### {result_kind}")
                _render_metric_pivot_table(
                    df,
                    row_col="class_label",
                    metric_col="metric_label",
                    value_col="value_mean",
                    title="Classes in rows, image-space metrics in columns.",
                )
        elif geometry_analysis and metric_family == "Pretrained embedding metrics":
            geometry_payload = _cached_semantic_geometry(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
                32,
            )
            if intra_density_analysis or intra_id_analysis:
                _render_semantic_geometry_tables(
                    _filter_geometry_payload(geometry_payload, geometry_prefixes),
                    key_prefix=f"dino_geometry_{dataset_key}_{result_kind}",
                    title=f"DINO {result_kind}",
                    dataset_key=selected_dataset_key,
                )
            else:
                _render_geometry_metric_scope_tables(
                    _filter_geometry_payload(geometry_payload, geometry_prefixes),
                    dataset_key=selected_dataset_key,
                    metric_kind=geometry_metric_kind,
                    relation=geometry_relation,
                    key_prefix=f"dino_geometry_{dataset_key}_{result_kind}",
                    title=f"DINO {result_kind}",
                )
        elif metric_family == "Pretrained embedding metrics":
            rows = _cached_semantic_within_class(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
                32,
                "dino",
                "",
                0,
            )
            df = pd.DataFrame(rows)
            if df.empty:
                st.info("No pretrained embedding rows available.")
            else:
                metric_filter = None
                if intra_global_analysis:
                    metric_filter = "Global intra-class spread"
                elif intra_local_analysis:
                    metric_filter = "Local intra-class spread"
                if metric_filter is not None:
                    df = df[df["metric_label"].astype(str) == metric_filter].copy()
                if dataset_key == "cifar10-100":
                    _render_pool_intra_diversity(df, key_prefix=f"dino_pool_intra_{dataset_key}")
                    df = _cifar10_class_only(df)
                st.markdown(f"### {result_kind}")
                _render_metric_pivot_table(
                    df,
                    row_col="class_label",
                    metric_col="metric_label",
                    value_col="value_mean",
                    title="Classes in rows, pretrained embedding metrics in columns.",
                )
        elif geometry_analysis:
            custom_runs = _cached_custom_model_runs(CUSTOM_RESULT_ROOT)
            custom_model_opts = _custom_result_model_options(custom_runs)
            selected_model_scope = _selected_model_scope(custom_model_opts)
            custom_training_dataset = _custom_training_dataset_for_display(selected_dataset_key)
            dataset_runs = [
                r
                for r in custom_runs
                if str(r.get("dataset")) == custom_training_dataset
                and _custom_method_population_key(str(r.get("method"))) == selected_population_key
            ]
            if selected_model_scope != "Overall":
                dataset_runs = [r for r in dataset_runs if str(r.get("model")) == selected_model_scope]
            if not dataset_runs:
                st.info(f"No custom runs found for {selected_population_label}. Queue missing custom models from the sidebar.")
            else:
                model_names = sorted({str(r.get("model")) for r in dataset_runs})
                model_tabs = st.tabs(model_names)
                for model_name, model_tab in zip(model_names, model_tabs):
                    with model_tab:
                        runs_for_model = [r for r in dataset_runs if str(r.get("model")) == model_name]
                        merged = {"summary_rows": [], "class_rows": [], "pair_rows": []}
                        for run_info in runs_for_model:
                            for seed in run_info.get("seeds", []):
                                payload = _cached_custom_semantic_geometry(
                                    SIM_FIXED_DATADIR,
                                    dataset_key,
                                    False,
                                    128,
                                    32,
                                    str(run_info["run_dir"]),
                                    int(seed),
                                )
                                filtered = _filter_geometry_payload(payload, geometry_prefixes)
                                for key in merged:
                                    merged[key].extend(filtered.get(key) or [])
                        if intra_density_analysis or intra_id_analysis:
                            _render_semantic_geometry_tables(
                                merged,
                                key_prefix=f"custom_geometry_{dataset_key}_{model_name}_{result_kind}",
                                title=f"Custom {selected_population_label} Penultimate {result_kind}",
                                dataset_key=selected_dataset_key,
                            )
                        else:
                            _render_geometry_metric_scope_tables(
                                merged,
                                dataset_key=selected_dataset_key,
                                metric_kind=geometry_metric_kind,
                                relation=geometry_relation,
                                key_prefix=f"custom_geometry_{dataset_key}_{model_name}_{result_kind}",
                                title=f"Custom {selected_population_label} Penultimate {result_kind}",
                            )
        else:
            custom_runs = _cached_custom_model_runs(CUSTOM_RESULT_ROOT)
            custom_model_opts = _custom_result_model_options(custom_runs)
            selected_model_scope = _selected_model_scope(custom_model_opts)
            custom_training_dataset = _custom_training_dataset_for_display(selected_dataset_key)
            dataset_runs = [
                r
                for r in custom_runs
                if str(r.get("dataset")) == custom_training_dataset
                and _custom_method_population_key(str(r.get("method"))) == selected_population_key
            ]
            if selected_model_scope != "Overall":
                dataset_runs = [r for r in dataset_runs if str(r.get("model")) == selected_model_scope]
            if not dataset_runs:
                st.info(f"No custom runs found for {selected_population_label}. Queue missing custom models from the sidebar.")
            else:
                model_names = sorted({str(r.get("model")) for r in dataset_runs})
                model_tabs = st.tabs(model_names)
                for model_name, model_tab in zip(model_names, model_tabs):
                    with model_tab:
                        runs_for_model = [r for r in dataset_runs if str(r.get("model")) == model_name]
                        avg_rows = []
                        for run_info in runs_for_model:
                            for seed in run_info.get("seeds", []):
                                rows = _cached_semantic_within_class(
                                    SIM_FIXED_DATADIR,
                                    dataset_key,
                                    False,
                                    0,
                                    32,
                                    "custom",
                                    str(run_info["run_dir"]),
                                    int(seed),
                                )
                                avg_rows.extend(rows)
                        df = pd.DataFrame(avg_rows)
                        if df.empty:
                            st.info("No custom embedding rows available.")
                        else:
                            metric_filter = None
                            if intra_global_analysis:
                                metric_filter = "Global intra-class spread"
                            elif intra_local_analysis:
                                metric_filter = "Local intra-class spread"
                            if metric_filter is not None:
                                df = df[df["metric_label"].astype(str) == metric_filter].copy()
                            st.caption("Average scores are shown across the selected model runs.")
                            if dataset_key == "cifar10-100":
                                _render_pool_intra_diversity(
                                    df.groupby(["class_label", "metric_label"], as_index=False)["value_mean"].mean(),
                                    key_prefix=f"custom_pool_intra_{dataset_key}_{model_name}",
                                )
                                df = _cifar10_class_only(df)
                            st.markdown(f"### {result_kind}")
                            _render_metric_pivot_table(
                                df.groupby(["class_label", "metric_label"], as_index=False)["value_mean"].mean(),
                                row_col="class_label",
                                metric_col="metric_label",
                                value_col="value_mean",
                                title=f"Average scores for {model_name}.",
                            )
    elif result_kind == "Within-known inter-class diversity":
        dataset_key = _known_side_dataset_key(selected_dataset_key)
        known_side_label = {
            "cifar10-100": "CIFAR known side (CIFAR-10)",
            "mnist-emnist": "MNIST known side (digits)",
            "imagenet": "ImageNet known side",
        }.get(selected_dataset_key, f"{selected_dataset_key} known side")
        st.markdown(f"### {known_side_label}")
        st.caption("Anchors and matches stay within the known-side training classes.")
        if metric_family == "Image space metrics":
            inter = _cached_inter_class_image_diversity(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
                4,
                8,
            )
            pair_df = pd.DataFrame(inter.get("pair_rows") or [])
            if pair_df.empty:
                st.info("No image-space inter-class pair rows available.")
            else:
                st.markdown("### Within-Known Inter-Class Diversity")
                _render_inter_class_rankings(
                    pair_df,
                    dataset_key=dataset_key,
                    metric_specs=_IMAGE_INTER_METRIC_SPECS,
                    key_prefix=f"image_inter_{dataset_key}",
                )
        elif metric_family == "Pretrained embedding metrics":
            inter = _cached_semantic_inter_class(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
                32,
                "dino",
                "",
                0,
            )
            pair_df = pd.DataFrame(inter.get("pair_rows") or [])
            if pair_df.empty:
                st.info("No pretrained embedding inter-class pair rows available.")
            else:
                st.markdown("### Within-Known Inter-Class Diversity")
                _render_inter_class_rankings(
                    pair_df,
                    dataset_key=dataset_key,
                    metric_specs=_SEMANTIC_INTER_METRIC_SPECS,
                    key_prefix=f"dino_inter_{dataset_key}",
                )
        else:
            custom_runs = _cached_custom_model_runs(CUSTOM_RESULT_ROOT)
            custom_model_opts = _custom_result_model_options(custom_runs)
            selected_model_scope = _selected_model_scope(custom_model_opts)
            custom_training_dataset = _custom_training_dataset_for_display(selected_dataset_key)
            dataset_runs = [
                r
                for r in custom_runs
                if str(r.get("dataset")) == custom_training_dataset
                and _custom_method_population_key(str(r.get("method"))) == selected_population_key
            ]
            if selected_model_scope != "Overall":
                dataset_runs = [r for r in dataset_runs if str(r.get("model")) == selected_model_scope]
            if not dataset_runs:
                st.info(f"No custom runs found for {selected_population_label}. Queue missing custom models from the sidebar.")
            else:
                model_names = sorted({str(r.get("model")) for r in dataset_runs})
                model_tabs = st.tabs(model_names)
                for model_name, model_tab in zip(model_names, model_tabs):
                    with model_tab:
                        runs_for_model = [r for r in dataset_runs if str(r.get("model")) == model_name]
                        avg_rows = []
                        rank_rows = []
                        for run_info in runs_for_model:
                            for seed in run_info.get("seeds", []):
                                inter = _cached_semantic_inter_class(
                                    SIM_FIXED_DATADIR,
                                    dataset_key,
                                    False,
                                    0,
                                    32,
                                    "custom",
                                    str(run_info["run_dir"]),
                                    int(seed),
                                )
                                avg_rows.extend(inter.get("summary_rows") or [])
                                rank_rows.extend(inter.get("pair_rows") or [])
                        avg_df = pd.DataFrame(avg_rows)
                        rank_df = pd.DataFrame(rank_rows)
                        if not avg_df.empty:
                            st.caption("Average scores across runs.")
                            if dataset_key == "cifar10-100":
                                avg_df = _with_class_index(avg_df)
                                avg_df = avg_df[avg_df["class_index_int"].between(0, 9, inclusive="both")].copy()
                            st.markdown("### Within-Known Inter-Class Diversity")
                            _render_metric_pivot_table(
                                avg_df.groupby(["class_label", "metric_label"], as_index=False)["value_mean"].mean(),
                                row_col="class_label",
                                metric_col="metric_label",
                                value_col="value_mean",
                                title=f"Average scores for {model_name}.",
                            )
                        if not rank_df.empty:
                            pair_group_cols = [
                                "class_index",
                                "class_name",
                                "class_label",
                                "other_class_index",
                                "other_class_name",
                                "other_class_label",
                            ]
                            pair_value_cols = [
                                col
                                for col in [
                                    "euclidean_distance",
                                    "angular_distance",
                                    "centroid_projection_score",
                                    "classifier_weight_projection_score",
                                    "pairwise_euclidean_distance",
                                    "pairwise_angular_distance",
                                    "pairwise_projection_score",
                                ]
                                if col in rank_df.columns
                            ]
                            rank_df = rank_df.groupby(pair_group_cols, as_index=False)[pair_value_cols].mean()
                            st.markdown("### Class-Level Rankings")
                            _render_inter_class_rankings(
                                rank_df,
                                dataset_key=dataset_key,
                                metric_specs=_SEMANTIC_INTER_METRIC_SPECS,
                                key_prefix=f"custom_inter_{dataset_key}_{model_name}",
                            )

    else:
        dataset_key = _known_unknown_dataset_key(selected_dataset_key)
        st.caption("Known-unknown diversity ranks how close known-side classes are to the selected dataset's unknown-side classes.")
        variant_options = _selected_pool_variants()
        use_pool_tables = selected_dataset_key in {"cifar10-100", "imagenet"}
        if metric_family == "Image space metrics":
            inter = _cached_inter_class_image_diversity(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
                4,
                8,
            )
            pair_df = pd.DataFrame(inter.get("pair_rows") or [])
            if pair_df.empty:
                st.info("No known-unknown image-space distance rows available.")
            elif result_kind == "Known-unknown inter-class diversity" or not use_pool_tables:
                if not use_pool_tables and result_kind != "Known-unknown inter-class diversity":
                    st.info("Pool tables are CIFAR-specific; showing class-level known-unknown rankings for this dataset.")
                st.markdown("### Known-Unknown Inter-Class Rankings")
                _render_inter_class_rankings(
                    pair_df,
                    dataset_key=dataset_key,
                    metric_specs=_IMAGE_INTER_METRIC_SPECS,
                    key_prefix="image_known_unknown_inter",
                )
            else:
                control_cols = st.columns(4)
                with control_cols[0]:
                    n_closest = st.selectbox("Closest N", [3, 5, 10, 20], index=1, key="image_pool_closest_n")
                with control_cols[1]:
                    n_furthest = st.selectbox("Furthest N", [3, 5, 10, 20], index=1, key="image_pool_furthest_n")
                with control_cols[2]:
                    n_global_closest = st.selectbox("Global closest N", [3, 5, 10, 20], index=1, key="image_pool_global_closest_n")
                with control_cols[3]:
                    n_global_furthest = st.selectbox("Global furthest N", [3, 5, 10, 20], index=1, key="image_pool_global_furthest_n")
                sort_mode = st.selectbox(
                    "Sort rows",
                    ["Pool order", "Most ambiguous", "Most isolated", "Widest range"],
                    key="image_pool_sort",
                )
                metric_tabs = st.tabs([str(spec["label"]) for spec in _IMAGE_INTER_METRIC_SPECS])
                for spec, metric_tab in zip(_IMAGE_INTER_METRIC_SPECS, metric_tabs):
                    with metric_tab:
                        closeness_rule = "lower score means closer" if bool(spec.get("lower_is_closer", True)) else "higher score means closer"
                        st.caption(f"Each row anchors one known pool and ranks unknown classes; {closeness_rule}.")
                        variant_tabs = st.tabs([_pool_variant_label(v) for v in variant_options])
                        for variant, tab in zip(variant_options, variant_tabs):
                            with tab:
                                _render_pool_metric_table(
                                    pair_df,
                                    metric_spec=spec,
                                    n_closest=int(n_closest),
                                    n_furthest=int(n_furthest),
                                    n_global_closest=int(n_global_closest),
                                    n_global_furthest=int(n_global_furthest),
                                    sort_mode=str(sort_mode),
                                    dataset_key=selected_dataset_key,
                                )
        elif metric_family == "Pretrained embedding metrics":
            inter = _cached_semantic_inter_class(
                SIM_FIXED_DATADIR,
                dataset_key,
                False,
                128,
                32,
                "dino",
                "",
                0,
            )
            pair_df = pd.DataFrame(inter.get("pair_rows") or [])
            if pair_df.empty:
                st.info("No known-unknown pretrained embedding distance rows available.")
            elif result_kind == "Known-unknown inter-class diversity" or not use_pool_tables:
                if not use_pool_tables and result_kind != "Known-unknown inter-class diversity":
                    st.info("Pool tables are CIFAR-specific; showing class-level known-unknown rankings for this dataset.")
                st.markdown("### Known-Unknown Inter-Class Rankings")
                _render_inter_class_rankings(
                    pair_df,
                    dataset_key=dataset_key,
                    metric_specs=_available_metric_specs(pair_df, _SEMANTIC_INTER_METRIC_SPECS),
                    key_prefix="dino_known_unknown_inter",
                    allow_unknown_head=False,
                )
            else:
                control_cols = st.columns(4)
                with control_cols[0]:
                    n_closest = st.selectbox("Closest N", [3, 5, 10, 20], index=1, key="dino_pool_closest_n")
                with control_cols[1]:
                    n_furthest = st.selectbox("Furthest N", [3, 5, 10, 20], index=1, key="dino_pool_furthest_n")
                with control_cols[2]:
                    n_global_closest = st.selectbox("Global closest N", [3, 5, 10, 20], index=1, key="dino_pool_global_closest_n")
                with control_cols[3]:
                    n_global_furthest = st.selectbox("Global furthest N", [3, 5, 10, 20], index=1, key="dino_pool_global_furthest_n")
                sort_mode = st.selectbox(
                    "Sort rows",
                    ["Pool order", "Most ambiguous", "Most isolated", "Widest range"],
                    key="dino_pool_sort",
                )
                metric_specs = _available_metric_specs(pair_df, _SEMANTIC_INTER_METRIC_SPECS)
                metric_tabs = st.tabs([str(spec["label"]) for spec in metric_specs])
                for spec, metric_tab in zip(metric_specs, metric_tabs):
                    with metric_tab:
                        closeness_rule = "lower score means closer" if bool(spec.get("lower_is_closer", True)) else "higher score means closer"
                        st.caption(f"Each row anchors one known pool and ranks unknown classes; {closeness_rule}.")
                        variant_tabs = st.tabs([_pool_variant_label(v) for v in variant_options])
                        for variant, tab in zip(variant_options, variant_tabs):
                            with tab:
                                _render_pool_metric_table(
                                    pair_df,
                                    metric_spec=spec,
                                    n_closest=int(n_closest),
                                    n_furthest=int(n_furthest),
                                    n_global_closest=int(n_global_closest),
                                    n_global_furthest=int(n_global_furthest),
                                    sort_mode=str(sort_mode),
                                    allow_unknown_head=False,
                                    dataset_key=selected_dataset_key,
                                )
        else:
            custom_runs = _cached_custom_model_runs(CUSTOM_RESULT_ROOT)
            custom_model_opts = _custom_result_model_options(custom_runs)
            selected_model_scope = _selected_model_scope(custom_model_opts)
            custom_training_dataset = _custom_training_dataset_for_display(selected_dataset_key)
            dataset_runs = [
                r
                for r in custom_runs
                if str(r.get("dataset")) == custom_training_dataset
                and _custom_method_population_key(str(r.get("method"))) == selected_population_key
            ]
            if selected_model_scope != "Overall":
                dataset_runs = [r for r in dataset_runs if str(r.get("model")) == selected_model_scope]
            if not dataset_runs:
                st.info(f"No custom runs found for {dict(_DIVERSITY_DATASET_OPTIONS).get(selected_dataset_key, selected_dataset_key)}.")
            else:
                model_names = sorted({str(r.get("model")) for r in dataset_runs})
                model_tabs = st.tabs(model_names)
                for model_name, model_tab in zip(model_names, model_tabs):
                    with model_tab:
                        runs_for_model = [r for r in dataset_runs if str(r.get("model")) == model_name]
                        avg_pair_rows = []
                        for run_info in runs_for_model:
                            for seed in run_info.get("seeds", []):
                                inter = _cached_semantic_inter_class(
                                    SIM_FIXED_DATADIR,
                                    dataset_key,
                                    False,
                                    128,
                                    32,
                                    "custom",
                                    str(run_info["run_dir"]),
                                    int(seed),
                                )
                                avg_pair_rows.extend(inter.get("pair_rows") or [])
                        pair_df = pd.DataFrame(avg_pair_rows)
                        if pair_df.empty:
                            st.info("No custom embedding pair rows available.")
                            continue
                        if result_kind == "Known-unknown inter-class diversity" or not use_pool_tables:
                            if not use_pool_tables and result_kind != "Known-unknown inter-class diversity":
                                st.info("Pool tables are CIFAR-specific; showing class-level known-unknown rankings for this dataset.")
                            pair_group_cols = [
                                "class_index",
                                "class_name",
                                "class_label",
                                "other_class_index",
                                "other_class_name",
                                "other_class_label",
                            ]
                            pair_value_cols = [
                                col
                                for col in [
                                    "euclidean_distance",
                                    "angular_distance",
                                    "centroid_projection_score",
                                    "classifier_weight_projection_score",
                                    "pairwise_euclidean_distance",
                                    "pairwise_angular_distance",
                                    "pairwise_projection_score",
                                ]
                                if col in pair_df.columns
                            ]
                            rank_df = pair_df.groupby(pair_group_cols, as_index=False)[pair_value_cols].mean()
                            st.markdown("### Known-Unknown Inter-Class Rankings")
                            _render_inter_class_rankings(
                                rank_df,
                                dataset_key=dataset_key,
                                metric_specs=_available_metric_specs(rank_df, _SEMANTIC_INTER_METRIC_SPECS),
                                key_prefix=f"custom_known_unknown_inter_{model_name}",
                                allow_unknown_head=selected_population_key in {"negative", "combined"},
                            )
                            continue
                        control_cols = st.columns(4)
                        with control_cols[0]:
                            n_closest = st.selectbox("Closest N", [3, 5, 10, 20], index=1, key=f"custom_pool_{model_name}_closest_n")
                        with control_cols[1]:
                            n_furthest = st.selectbox("Furthest N", [3, 5, 10, 20], index=1, key=f"custom_pool_{model_name}_furthest_n")
                        with control_cols[2]:
                            n_global_closest = st.selectbox("Global closest N", [3, 5, 10, 20], index=1, key=f"custom_pool_{model_name}_global_closest_n")
                        with control_cols[3]:
                            n_global_furthest = st.selectbox("Global furthest N", [3, 5, 10, 20], index=1, key=f"custom_pool_{model_name}_global_furthest_n")
                        sort_mode = st.selectbox(
                            "Sort rows",
                            ["Pool order", "Most ambiguous", "Most isolated", "Widest range"],
                            key=f"custom_pool_{model_name}_sort",
                        )
                        metric_specs = _available_metric_specs(pair_df, _SEMANTIC_INTER_METRIC_SPECS)
                        metric_tabs = st.tabs([str(spec["label"]) for spec in metric_specs])
                        for spec, metric_tab in zip(metric_specs, metric_tabs):
                            with metric_tab:
                                closeness_rule = "lower score means closer" if bool(spec.get("lower_is_closer", True)) else "higher score means closer"
                                st.caption(f"Each row anchors one known pool and ranks unknown classes; {closeness_rule}.")
                                variant_tabs = st.tabs([_pool_variant_label(v) for v in variant_options])
                                for variant, tab in zip(variant_options, variant_tabs):
                                    with tab:
                                        _render_pool_metric_table(
                                            pair_df,
                                            metric_spec=spec,
                                            n_closest=int(n_closest),
                                            n_furthest=int(n_furthest),
                                            n_global_closest=int(n_global_closest),
                                            n_global_furthest=int(n_global_furthest),
                                            sort_mode=str(sort_mode),
                                            allow_unknown_head=selected_population_key in {"negative", "combined"},
                                            dataset_key=selected_dataset_key,
                                        )

elif section_choice == "Compare class samples":
    st.caption(
        f"Images load from **`{SIM_FIXED_DATADIR}`** under the project root (`{resolve_result_path(SIM_FIXED_DATADIR)}`). "
        "Use the form below; values apply only when you click **Load images**."
    )
    cmp_root = resolve_result_path(SIM_FIXED_DATADIR)

    with st.form("compare_classes_form_v2", clear_on_submit=False):
        family = st.selectbox("Dataset family", ["CIFAR", "MNIST", "ImageNet"], key="cmp_family_v2")
        if family == "MNIST":
            mode_options = [
                "MNIST vs MNIST",
                "EMNIST letters vs EMNIST letters",
                "MNIST (left) vs EMNIST letters (right)",
            ]
        elif family == "ImageNet":
            mode_options = [
                "ImageNet-64 vs ImageNet-64",
            ]
        else:
            mode_options = [
                "CIFAR-10 vs CIFAR-10",
                "CIFAR-100 vs CIFAR-100",
                "CIFAR-10 (left) vs CIFAR-100 (right)",
            ]
        mode = st.selectbox("Comparison mode", mode_options, key=f"cmp_mode_v2_{family.lower()}")
        mode_key = {
            "CIFAR-10 vs CIFAR-10": "c10_vs_c10",
            "CIFAR-100 vs CIFAR-100": "c100_vs_c100",
            "CIFAR-10 (left) vs CIFAR-100 (right)": "c10_vs_c100",
            "MNIST vs MNIST": "mnist_vs_mnist",
            "EMNIST letters vs EMNIST letters": "emnist_vs_emnist",
            "MNIST (left) vs EMNIST letters (right)": "mnist_vs_emnist",
            "ImageNet-64 vs ImageNet-64": "imagenet_vs_imagenet",
        }[mode]
        c10_labels, c100_labels = get_compare_options_compare_mode()
        mnist_labels, emnist_labels = get_mnist_compare_options()
        imagenet_labels = get_imagenet_compare_options()
        col_a, col_b, col_n = st.columns([2, 2, 1])
        with col_a:
            if mode == "ImageNet-64 vs ImageNet-64":
                left = st.selectbox("Left class", imagenet_labels, key=f"cmp_left_v2_{mode_key}")
            elif mode == "CIFAR-100 vs CIFAR-100":
                left = st.selectbox("Left class", c100_labels, key=f"cmp_left_v2_{mode_key}")
            elif mode == "EMNIST letters vs EMNIST letters":
                left = st.selectbox("Left class", emnist_labels, key=f"cmp_left_v2_{mode_key}")
            elif mode == "MNIST vs MNIST" or mode == "MNIST (left) vs EMNIST letters (right)":
                left = st.selectbox("Left class", mnist_labels, key=f"cmp_left_v2_{mode_key}")
            else:
                left = st.selectbox("Left class", c10_labels, key=f"cmp_left_v2_{mode_key}")
        with col_b:
            if mode == "ImageNet-64 vs ImageNet-64":
                right = st.selectbox("Right class", imagenet_labels, index=min(1, len(imagenet_labels) - 1), key=f"cmp_right_v2_{mode_key}")
            elif mode == "CIFAR-100 vs CIFAR-100":
                right = st.selectbox("Right class", c100_labels, index=min(1, len(c100_labels) - 1), key=f"cmp_right_v2_{mode_key}")
            elif mode == "CIFAR-10 vs CIFAR-10":
                right = st.selectbox("Right class", c10_labels, index=min(1, len(c10_labels) - 1), key=f"cmp_right_v2_{mode_key}")
            elif mode == "EMNIST letters vs EMNIST letters":
                right = st.selectbox("Right class", emnist_labels, index=min(1, len(emnist_labels) - 1), key=f"cmp_right_v2_{mode_key}")
            elif mode == "MNIST vs MNIST":
                right = st.selectbox("Right class", mnist_labels, index=min(1, len(mnist_labels) - 1), key=f"cmp_right_v2_{mode_key}")
            elif mode == "MNIST (left) vs EMNIST letters (right)":
                right = st.selectbox("Right class", emnist_labels, key=f"cmp_right_v2_{mode_key}")
            else:
                right = st.selectbox("Right class", c100_labels, key=f"cmp_right_v2_{mode_key}")
        with col_n:
            n_samples = st.number_input("Samples per column", min_value=1, max_value=100, value=5, key="cmp_samples_v2")
        use_train = st.checkbox("Use training split (default is test)", value=False, key="cmp_use_train_v2")
        load_go = st.form_submit_button("Load images")

    if load_go:
        try:
            imgs_l, imgs_r = load_comparison_images(mode, left, right, int(n_samples), cmp_root, use_train=use_train)
            st.session_state["_cmp_snap_v2"] = {
                "imgs_l": imgs_l,
                "imgs_r": imgs_r,
                "left_lbl": left,
                "right_lbl": right,
                "n_req": int(n_samples),
            }
        except Exception as exc:
            st.session_state["_cmp_snap_v2"] = None
            st.error(str(exc))

    snap = st.session_state.get("_cmp_snap_v2")
    if isinstance(snap, dict) and snap.get("imgs_l") and snap.get("imgs_r"):
        if st.button("Clear preview", key="cmp_clear_preview_v2"):
            st.session_state["_cmp_snap_v2"] = None
            st.rerun()
        n_req = int(snap.get("n_req") or 0)
        imgs_l = snap["imgs_l"]
        imgs_r = snap["imgs_r"]
        if len(imgs_l) < n_req or len(imgs_r) < n_req:
            st.warning(
                f"Only found {len(imgs_l)} / {len(imgs_r)} images "
                f"(requested {n_req} per side). Try training split or fewer samples."
            )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Left** â€” `{snap.get('left_lbl', '')}`")
            st.image(imgs_l, width=min(96, 640 // max(1, min(len(imgs_l), 10))))
        with c2:
            st.markdown(f"**Right** â€” `{snap.get('right_lbl', '')}`")
            st.image(imgs_r, width=min(96, 640 // max(1, min(len(imgs_r), 10))))


