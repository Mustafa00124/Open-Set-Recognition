"""Workspace definitions shared by dashboard pages and experiment config."""

from experiments.negative_ablation import NEGATIVE_ABLATION_METHODS, NEGATIVE_INTEGRATION_MODES
from experiments.ssl_ablation import SSL_ABLATION_METHODS


MAIN_METHOD_ALIAS_TO_ABLATION = {
    "neg": "neg_ra",
    "both": "both_ra",
}

MAIN_ABLATION_TO_TRAIN_METHOD = {
    "neg_ra": "n_ra",
    "both_ra": "b_ra",
}

RESULT_ROOT_MAIN = "results/main_experiments"
RESULT_ROOT_HP = "results/hp_ablation"
RESULT_ROOT_NEGATIVE = "results/negative_ablation"
RESULT_ROOT_SSL = "results/ssl_ablation"

WORKSPACE_CONFIGS = {
    "main_experiments": {
        "label": "Main",
        "result_dir": RESULT_ROOT_MAIN,
        "available_methods": ["none", "pos", "neg", "both"],
        "default_methods": ["none", "pos", "neg", "both"],
        "method_alias_to_ablation": MAIN_METHOD_ALIAS_TO_ABLATION,
        "ablation_to_train_method": MAIN_ABLATION_TO_TRAIN_METHOD,
    },
    "hp_ablation": {
        "label": "HP Ablation",
        "result_dir": RESULT_ROOT_HP,
        "available_methods": ["none", "pos", "neg", "both"],
        "default_methods": ["none", "pos", "neg", "both"],
        "method_alias_to_ablation": MAIN_METHOD_ALIAS_TO_ABLATION,
        "ablation_to_train_method": MAIN_ABLATION_TO_TRAIN_METHOD,
    },
    "negative_ablation": {
        "label": "Neg Ablation",
        "result_dir": RESULT_ROOT_NEGATIVE,
        "available_methods": NEGATIVE_ABLATION_METHODS,
        "default_methods": ["n_sh"],
        "default_neg_integration": NEGATIVE_INTEGRATION_MODES,
    },
    "ssl_ablation": {
        "label": "SSL Ablation",
        "result_dir": RESULT_ROOT_SSL,
        "available_methods": SSL_ABLATION_METHODS,
        "default_methods": SSL_ABLATION_METHODS[:1] if SSL_ABLATION_METHODS else [],
    },
}

LEGACY_RESULT_DIR_MAP = {
    "results": RESULT_ROOT_MAIN,
    "ablation_results": RESULT_ROOT_NEGATIVE,
}


def workspace_keys():
    return list(WORKSPACE_CONFIGS.keys())


def normalize_result_dir(path: str) -> str:
    if path in LEGACY_RESULT_DIR_MAP:
        return LEGACY_RESULT_DIR_MAP[path]
    return path


def workspace_for_result_dir(path: str) -> str:
    path = normalize_result_dir(path)
    for key, cfg in WORKSPACE_CONFIGS.items():
        if cfg["result_dir"] == path:
            return key
    return "main_experiments"
