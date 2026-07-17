"""Workspace definitions shared by dashboard pages and experiment config."""

from methods.negative_ablation import NEGATIVE_ABLATION_METHODS, NEGATIVE_INTEGRATION_MODES
from methods.positive_ablation import POSITIVE_ABLATION_METHODS


MAIN_METHOD_ALIAS_TO_ABLATION = {
    "Basic": "none",
    "Positive": "pos",
    "Negative": "openmix_bank",
    "Combined": "openmix_bank_ra",
    # Legacy aliases (older queues / configs still resolve)
    "MLS": "pos",
    "OpenMix": "openmix",
    "neg1": "neg1_shuffle",
    "neg": "neg_ra",
    "both": "both_ra",
}

MAIN_ABLATION_TO_TRAIN_METHOD = {
    "neg1_shuffle": "n_sh",
    "neg_ra": "n_ra",
    "both_ra": "b_ra",
}

RESULT_ROOT_MAIN = "results/main_experiments/large"
RESULT_ROOT_MAIN_LARGE = "results/main_experiments/large"
RESULT_ROOT_HP = "results/hp_ablation/large"
RESULT_ROOT_HP_LARGE = "results/hp_ablation/large"
RESULT_ROOT_NEGATIVE = "results/negative_ablation/large"
RESULT_ROOT_NEGATIVE_LARGE = "results/negative_ablation/large"
RESULT_ROOT_POSITIVE = "results/positive_ablation/large"
RESULT_ROOT_POSITIVE_LARGE = "results/positive_ablation/large"

# rglob scan roots (include both small/ and large/ trees)
RESULT_SCAN_MAIN = "results/main_experiments"
RESULT_SCAN_HP = "results/hp_ablation"
RESULT_SCAN_NEGATIVE = "results/negative_ablation"
RESULT_SCAN_POSITIVE = "results/positive_ablation"

WORKSPACE_CONFIGS = {
    "main_experiments": {
        "label": "Main Experiments",
        "result_dir": RESULT_ROOT_MAIN,
        "result_scan_dir": RESULT_SCAN_MAIN,
        "extra_result_roots": [RESULT_ROOT_MAIN_LARGE],
        "available_methods": ["Basic", "Positive", "Negative", "Combined"],
        "default_methods": ["Basic", "Positive", "Negative"],
        "method_alias_to_ablation": MAIN_METHOD_ALIAS_TO_ABLATION,
        "ablation_to_train_method": MAIN_ABLATION_TO_TRAIN_METHOD,
    },
    "hp_ablation": {
        "label": "HP Ablation",
        "result_dir": RESULT_ROOT_HP,
        "result_scan_dir": RESULT_SCAN_HP,
        "extra_result_roots": [RESULT_ROOT_HP_LARGE, "results/hp_ablation"],
        "available_methods": ["Basic", "Positive", "Negative", "Combined"],
        "default_methods": ["Basic", "Positive", "Negative"],
        "method_alias_to_ablation": MAIN_METHOD_ALIAS_TO_ABLATION,
        "ablation_to_train_method": MAIN_ABLATION_TO_TRAIN_METHOD,
    },
    "negative_ablation": {
        "label": "Neg Ablation",
        "result_dir": RESULT_ROOT_NEGATIVE,
        "result_scan_dir": RESULT_SCAN_NEGATIVE,
        "extra_result_roots": [RESULT_ROOT_NEGATIVE_LARGE, "results/negative_ablation"],
        "available_methods": NEGATIVE_ABLATION_METHODS,
        "default_methods": ["Basic", "n_shuffle"],
        "method_alias_to_ablation": {"Basic": "none"},
        "default_neg_integration": ["kplus1"],
    },
    "positive_ablation": {
        "label": "Pos Ablation",
        "result_dir": RESULT_ROOT_POSITIVE,
        "result_scan_dir": RESULT_SCAN_POSITIVE,
        "extra_result_roots": [RESULT_ROOT_POSITIVE_LARGE, "results/positive_ablation"],
        "available_methods": POSITIVE_ABLATION_METHODS,
        "default_methods": ["Basic", "p_legacy", "p_ra", "p_duplicate"],
        "method_alias_to_ablation": {"Basic": "none"},
    },
}

LEGACY_RESULT_DIR_MAP = {
    "results": RESULT_ROOT_MAIN,
    "results/main_experiments": RESULT_ROOT_MAIN,
    "results/large_experiments": RESULT_ROOT_MAIN_LARGE,
    "ablation_results": RESULT_ROOT_NEGATIVE,
    # Pre–small/large split: treat as small bucket
    "results/hp_ablation": RESULT_ROOT_HP,
    "results/negative_ablation": RESULT_ROOT_NEGATIVE,
    "results/positive_ablation": RESULT_ROOT_POSITIVE,
}


def workspace_keys():
    return list(WORKSPACE_CONFIGS.keys())


def normalize_result_dir(path: str) -> str:
    if path in LEGACY_RESULT_DIR_MAP:
        return LEGACY_RESULT_DIR_MAP[path]
    return path


def workspace_for_result_dir(path: str) -> str:
    path = normalize_result_dir(path)
    p = path.replace("\\", "/").rstrip("/").lower()
    if p.startswith("results/main_experiments"):
        return "main_experiments"
    if p.startswith("results/hp_ablation"):
        return "hp_ablation"
    if p.startswith("results/negative_ablation"):
        return "negative_ablation"
    if p.startswith("results/positive_ablation"):
        return "positive_ablation"
    if p.startswith("results/ssl_ablation"):
        return "ssl_ablation"
    for key, cfg in WORKSPACE_CONFIGS.items():
        if cfg["result_dir"].replace("\\", "/").rstrip("/").lower() == p:
            return key
    return "main_experiments"


def iter_workspace_eval_roots(project_root):
    """
    All filesystem directories used to resolve --run_dir for eval_only (most specific paths first).
    """
    roots: list = []
    seen: set = set()
    for cfg in WORKSPACE_CONFIGS.values():
        for rel in (
            [cfg["result_dir"]]
            + list(cfg.get("extra_result_roots", []))
            + ([cfg["result_scan_dir"]] if cfg.get("result_scan_dir") else [])
        ):
            if not rel:
                continue
            p = (project_root / rel).resolve()
            if p not in seen:
                seen.add(p)
                roots.append(p)
    roots.sort(key=lambda x: len(x.parts), reverse=True)
    return roots
