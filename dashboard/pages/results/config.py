"""Results page constants and shared imports."""

import json
import hashlib
import re
import sys
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from study.known_layouts import describe_known_classes as _describe_known_classes
    from study.known_layouts import describe_class_name as _describe_class_name
except ImportError:
    _describe_known_classes = None
    _describe_class_name = None

from dashboard.analytics_common import (
    DATASET_DISPLAY_NAMES,
    LARGE_DATASETS_FIXED,
    METHOD_DISPLAY_ORDER as SHARED_METHOD_DISPLAY_ORDER,
    MODEL_DISPLAY_ORDER,
    format_lr_value,
    format_metric_value,
    format_run_cell_mean_std,
    metric_direction_word,
    metric_is_lower_better,
    sort_key_for_order,
)
from study.workspaces import MAIN_ABLATION_TO_TRAIN_METHOD, MAIN_METHOD_ALIAS_TO_ABLATION
from geometric.data_metrics import (
    CLASS_SIMILARITY_CACHE_ROOT,
    discover_custom_model_runs,
    load_class_similarity_cache,
)

RESULT_DIR_DEFAULT = "results/main_experiments/large"
LARGE_WORKSPACE_CONFIGS = {
    "main_experiments": {
        "label": "Main Experiments",
        "result_dirs": [RESULT_DIR_DEFAULT],
    },
    "hp_ablation": {
        "label": "HP Ablation",
        "result_dirs": ["results/hp_ablation/large"],
    },
    "negative_ablation": {
        "label": "Negative Ablation",
        "result_dirs": ["results/negative_ablation/large"],
    },
    "positive_ablation": {
        "label": "Positive Ablation",
        "result_dirs": ["results/positive_ablation/large"],
    },
}

METRIC_SPECS = [
    ("auroc", "AUROC"),
    ("cs_accuracy", "CS accuracy"),
    ("os_accuracy", "OS accuracy"),
    ("unknown_accuracy", "Unknown accuracy"),
    ("aupr_in", "AUPR In"),
    ("aupr_out", "AUPR Out"),
    ("oscr", "OSCR"),
    ("fpr95", "FPR95"),
    ("os_accuracy_bls", "OS accuracy BLS"),
    ("os_accuracy_evt", "OS accuracy EVT"),
    ("unknown_accuracy_bls", "Unknown accuracy BLS"),
    ("unknown_accuracy_evt", "Unknown accuracy EVT"),
    ("wall_time_seconds", "Wall time"),
]
METRIC_LABELS = {k: v for k, v in METRIC_SPECS}
POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")
POSTHOC_SCORE_LABELS = {"mls": "MLS", "msp": "MSP", "energy": "Energy", "mds": "MDS"}
POSTHOC_SCORE_DEFAULTS = {"mls": True, "msp": True, "energy": True, "mds": False}
POSTHOC_METRIC_KEYS = [f"{base}_{score}" for base in ("auroc", "fpr95", "aupr_in", "aupr_out") for score in POSTHOC_SCORE_NAMES]
CUSTOM_DIVERSITY_RESULT_ROOT = PROJECT_ROOT / "geometry_results" / "diversity"
RESULTS_CACHE_ROOT = PROJECT_ROOT / "dashboard" / "cache" / "results"
RESULTS_AVERAGE_GRAPH_CACHE_VERSION = "results_average_graphs_v3"
RESULTS_AVERAGE_GRAPH_CACHE_ROOT = RESULTS_CACHE_ROOT / "average_graphs"
RESULTS_INSIGHT_CACHE_ROOT = RESULTS_CACHE_ROOT / "insights"
LARGE_POOL_INSIGHT_CACHE_VERSION = "large_pool_insights_v1"
LARGE_POOL_INSIGHT_CACHE_ROOT = RESULTS_INSIGHT_CACHE_ROOT / "large_pool_insights"
SEMANTIC_INTER_CACHE_VERSION = "classifier_weight_projection_v3"
SEMANTIC_WITHIN_CACHE_VERSION = "within_pairwise_local_v2"
SEMANTIC_GEOMETRY_CACHE_VERSION = "twonn_density_purity_margin_positive_v3"
SEMANTIC_PAIRWISE_TARGET_SAMPLES = 250
SEMANTIC_WITHIN_PAIRWISE_TARGET_SAMPLES = 500
SEMANTIC_PAIRWISE_RNG_SEED = 0
SEMANTIC_GEOMETRY_DENSITY_K = 10
SEMANTIC_GEOMETRY_PURITY_KS = (5, 10, 20)
SEMANTIC_GEOMETRY_MARGIN_K = 10
SEMANTIC_GEOMETRY_MARGIN_ANCHOR_SAMPLES_PER_CLASS = 128
INTER_CLASS_DIVERSITY_METRICS = {
    "Centroid Euclidean": {"score_col": "euclidean_distance", "lower_is_closer": True, "column": "centroid Euclidean"},
    "Centroid angular": {"score_col": "angular_distance", "lower_is_closer": True, "column": "centroid angular"},
    "Centroid projection score": {"score_col": "centroid_projection_score", "lower_is_closer": False, "column": "centroid projection"},
    "Classifier weight projection": {"score_col": "classifier_weight_projection_score", "lower_is_closer": False, "column": "classifier weight projection"},
}
INTRA_POOL_DINO_METRICS = {
    "Pairwise projection": {"score_col": "pairwise_projection_score", "column": "Within-known inter-class pairwise projection"},
    "Pairwise Euclidean": {"score_col": "pairwise_euclidean_distance", "column": "Within-known inter-class pairwise Euclidean"},
    "Pairwise angular": {"score_col": "pairwise_angular_distance", "column": "Within-known inter-class pairwise angular"},
}
WITHIN_CLASS_DINO_METRICS = {
    "Pairwise projection": {"metric_key": "semantic_pairwise_projection", "column": "Within-known intra-class/pool pairwise projection"},
    "Global intra-class spread": {"metric_key": "semantic_pairwise_euclidean", "column": "Within-known global intra-class spread"},
    "Local intra-class spread": {"metric_key": "semantic_local_nn_euclidean", "column": "Within-known local intra-class spread"},
    "Pairwise angular": {"metric_key": "semantic_pairwise_angular", "column": "Within-known intra-class/pool pairwise angular"},
    "Centroid Euclidean": {"metric_key": "semantic_euclidean_to_centroid", "column": "Within-known intra-class/pool centroid Euclidean"},
    "Centroid angular": {"metric_key": "semantic_angular_to_centroid", "column": "Within-known intra-class/pool centroid angular"},
    "Neighborhood purity k10": {"metric_key": "neighborhood_purity_k10", "column": "Within-known neighborhood purity k10", "cache_kind": "semantic_geometry"},
    "Mean class margin k10": {"metric_key": "class_margin_other_minus_same_k10", "column": "Within-known mean class margin k10", "cache_kind": "semantic_geometry"},
}

CIFAR10_100_POOL_CLASSES = {
    "A": {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "B": {2, 3, 4, 5, 6, 7},
    "C": {0, 1, 8, 9},
    "D": {1, 5, 9},
    "E": {0, 1, 5},
    "F": {3, 5, 9},
    "G": {4, 7, 9},
    "H": {3, 5},
    "I": {4, 7},
    "J": {0, 5},
    "K": {6, 8},
    "L": {1, 9},
    "M": {0, 1},
    "N": {1, 4},
    "O": {2, 3, 5},
    "P": {2, 4, 7},
    "Q": {0, 2, 5},
    "R": {2, 6, 8},
    "S": {1, 3, 5},
    "T": {1, 4, 7},
    "U": {1, 6, 8},
}
CIFAR10_100_POOL_FAMILIES = {
    "All pools": tuple(CIFAR10_100_POOL_CLASSES.keys()),
    "Vehicle-heavy": ("C", "L", "M", "N", "S", "T", "U"),
    "Animal-heavy": ("B", "H", "I", "O", "P"),
    "Mixed dog": ("D", "E", "F", "J", "O", "Q", "S"),
    "Bird-added": ("O", "P", "Q", "R"),
    "Automobile-added": ("S", "T", "E", "U"),
}
POOL_EFFECT_COMPARISONS = [
    ("L", "D", "add dog", "dog", "{automobile, truck} -> {automobile, dog, truck}"),
    ("M", "E", "add dog", "dog", "{airplane, automobile} -> {airplane, automobile, dog}"),
    ("H", "F", "add truck", "truck", "{cat, dog} -> {cat, dog, truck}"),
    ("I", "G", "add truck", "truck", "{deer, horse} -> {deer, horse, truck}"),
    ("J", "E", "add automobile", "automobile", "{airplane, dog} -> {airplane, automobile, dog}"),
    ("H", "O", "add bird", "bird", "{cat, dog} -> {bird, cat, dog}"),
    ("I", "P", "add bird", "bird", "{deer, horse} -> {bird, deer, horse}"),
    ("J", "Q", "add bird", "bird", "{airplane, dog} -> {airplane, bird, dog}"),
    ("K", "R", "add bird", "bird", "{frog, ship} -> {bird, frog, ship}"),
    ("H", "S", "add automobile", "automobile", "{cat, dog} -> {automobile, cat, dog}"),
    ("I", "T", "add automobile", "automobile", "{deer, horse} -> {automobile, deer, horse}"),
    ("K", "U", "add automobile", "automobile", "{frog, ship} -> {automobile, frog, ship}"),
]

POOL_SWAP_COMPARISONS = [
]
EFFECT_OVERVIEW_GROUPS = [
    ("add dog", (("L", "D"), ("M", "E"))),
    ("add truck", (("H", "F"), ("I", "G"))),
    ("add bird", (("H", "O"), ("I", "P"), ("J", "Q"), ("K", "R"))),
    ("add automobile", (("H", "S"), ("I", "T"), ("J", "E"), ("K", "U"))),
]

MODEL_DISPLAY_NAMES = {
    "SimpleCNN": "SCNN",
    "SimpleCNN2": "SCNN2",
    "SimpleCNN3": "SCNN3",
    "SimpleCNN4": "SCNN4",
    "SimpleCNN5": "SCNN5",
    "SimpleCNNImageNet": "SCNN-128",
    "SimpleCNN2ImageNet": "SCNN2-128",
    "SimpleCNN3ImageNet": "SCNN3-128",
    "SimpleCNN4ImageNet": "SCNN4-128",
    "SimpleCNN5ImageNet": "SCNN5-128",
    "VGG11BN": "VGG11",
    "VGG13BN": "VGG13",
    "VGG16BN": "VGG16",
    "ResNet18Custom": "RNet18",
    "ResNet34Custom": "RNet34",
    "ResNet50Custom": "RNet50",
}
MODEL_DISPLAY_TO_CANONICAL = {v: k for k, v in MODEL_DISPLAY_NAMES.items()}
CLI_MODEL_FOLDER_TO_CANONICAL = {
    "vgg11": "VGG11BN",
    "vgg13": "VGG13BN",
    "vgg16": "VGG16BN",
    "resnet18": "ResNet18Custom",
    "resnet34": "ResNet34Custom",
    "resnet50": "ResNet50Custom",
    "simplecnnimagenet": "SimpleCNNImageNet",
    "simplecnn2imagenet": "SimpleCNN2ImageNet",
    "simplecnn3imagenet": "SimpleCNN3ImageNet",
    "simplecnn4imagenet": "SimpleCNN4ImageNet",
    "simplecnn5imagenet": "SimpleCNN5ImageNet",
}

METHOD_DISPLAY_ORDER = list(SHARED_METHOD_DISPLAY_ORDER)
METHOD_ALIAS_TO_ABLATION = MAIN_METHOD_ALIAS_TO_ABLATION
ABLATION_TO_TRAIN_METHOD = MAIN_ABLATION_TO_TRAIN_METHOD

TABLE_DIMS = [
    ("dataset", "Dataset"),
    ("method_display", "Method"),
    ("pool_base", "Pool"),
    ("pool_variant", "Pool variant"),
    ("model_display", "Model"),
    ("optimizer_display", "Optimizer"),
    ("batch_size", "BS"),
    ("cd_lr", "LR"),
    ("weight_decay", "WD"),
]
HP_ABLATION_ONLY_TABLE_DIMS = [
    ("epochs", "Epochs"),
]
TABLE_DIM_LABELS = {k: v for k, v in TABLE_DIMS + HP_ABLATION_ONLY_TABLE_DIMS}

GRAPH_FACTOR_DIMS = [
    ("dataset", "Dataset"),
    ("method_display", "Method"),
    ("pool_base", "Pool"),
    ("pool_variant", "Pool variant"),
    ("model_display", "Model"),
    ("optimizer_display", "Optimizer"),
    ("batch_size", "BS"),
    ("cd_lr", "LR"),
    ("weight_decay", "WD"),
    ("momentum", "Momentum"),
    ("seed", "Seed"),
]
HP_ABLATION_ONLY_GRAPH_FACTOR_DIMS = [
    ("epochs", "Epochs"),
]
GRAPH_DIM_LABELS = {k: v for k, v in GRAPH_FACTOR_DIMS + HP_ABLATION_ONLY_GRAPH_FACTOR_DIMS}
_HAS_ST_PILLS = getattr(st, "pills", None) is not None


