"""Legacy grouped known-class presets and token helpers.

This module keeps the built-in preset tables and config-file overrides separate
from the path/label helpers in ``study.known_layouts``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _config_path() -> Path:
    return Path(__file__).resolve().parent / "known_class_config.json"


def _deep_tuples(obj):
    if isinstance(obj, dict):
        return {k: _deep_tuples(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return tuple(int(x) for x in obj)
    return obj


def _load_grouped_known_layouts() -> Dict[str, Dict[str, Dict[str, Tuple[int, ...]]]]:
    result = copy.deepcopy(_BUILTIN_LAYOUTS)
    path = _config_path()
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            data = _deep_tuples(data)
            for dataset in data:
                for count_folder in data[dataset]:
                    for variant in data[dataset][count_folder]:
                        result.setdefault(dataset, {}).setdefault(count_folder, {})[variant] = data[dataset][count_folder][variant]
        except (json.JSONDecodeError, OSError, TypeError):
            pass
    return _normalize_layout_counts(result)


def _allowed_counts_for_dataset(dataset: str, max_classes: int) -> set:
    base = set(range(1, 10)) | {50, 100}
    if str(dataset).lower() in ("cifar10-100", "mnist-emnist"):
        base.add(10)
    return {k for k in base if k <= int(max_classes)}


def _normalize_layout_counts(layouts: Dict[str, Dict[str, Dict[str, Tuple[int, ...]]]]):
    normalized = copy.deepcopy(layouts)
    dataset_class_budget = {
        "mnist": 10,
        "mnist-emnist": 10,
        "fashion-mnist": 10,
        "cifar10": 10,
        "cifar10-100": 10,
        "svhn": 10,
        "cifar100": 100,
        "tiny-imagenet": 200,
    }
    for ds_name, by_count in list(normalized.items()):
        ds_key = str(ds_name).lower()
        class_budget = int(dataset_class_budget.get(ds_key, 0))
        if class_budget <= 0:
            continue
        allowed = _allowed_counts_for_dataset(ds_key, class_budget)
        keep_counts = {f"{k}_known" for k in allowed}
        for count_folder in list(by_count.keys()):
            if count_folder not in keep_counts:
                del by_count[count_folder]
    return normalized


_BUILTIN_LAYOUTS: Dict[str, Dict[str, Dict[str, Tuple[int, ...]]]] = {
    "mnist": {
        "1_known": {"variant1": (1,), "variant2": (3,)},
        "2_known": {"variant1": (0, 5), "variant2": (2, 7)},
        "3_known": {"variant1": (1, 4, 8), "variant2": (2, 5, 9)},
        "4_known": {"variant1": (1, 4, 7, 8), "variant2": (3, 4, 5, 9)},
        "5_known": {"variant1": (0, 2, 4, 6, 8), "variant2": (1, 3, 5, 7, 9)},
        "6_known": {"variant1": (0, 2, 3, 5, 6, 9), "variant2": (0, 1, 2, 6, 7, 8)},
        "7_known": {"variant1": (0, 1, 2, 4, 5, 7, 9), "variant2": (0, 2, 3, 5, 6, 8, 9)},
        "8_known": {"variant1": (0, 1, 2, 3, 5, 6, 7, 8), "variant2": (0, 1, 2, 4, 5, 6, 7, 9)},
        "9_known": {"variant1": (0, 2, 3, 4, 5, 6, 7, 8, 9), "variant2": (0, 1, 2, 4, 5, 6, 7, 8, 9)},
    },
    "fashion-mnist": {
        "1_known": {"variant1": (1,), "variant2": (6,)},
        "2_known": {"variant1": (0, 5), "variant2": (3, 8)},
        "3_known": {"variant1": (2, 4, 9), "variant2": (1, 6, 7)},
        "4_known": {"variant1": (1, 5, 7, 8), "variant2": (2, 4, 6, 9)},
        "5_known": {"variant1": (0, 2, 4, 6, 8), "variant2": (1, 3, 5, 7, 9)},
        "6_known": {"variant1": (0, 1, 3, 5, 7, 8), "variant2": (0, 2, 4, 6, 8, 9)},
        "7_known": {"variant1": (0, 1, 2, 4, 6, 7, 9), "variant2": (1, 3, 4, 5, 6, 8, 9)},
        "8_known": {"variant1": (0, 1, 2, 3, 5, 6, 7, 8), "variant2": (0, 2, 3, 4, 5, 7, 8, 9)},
        "9_known": {"variant1": (0, 1, 2, 3, 4, 5, 7, 8, 9), "variant2": (0, 1, 2, 3, 4, 5, 6, 7, 9)},
    },
    "cifar10": {
        "1_known": {"variant1": (6,), "variant2": (3,)},
        "2_known": {"variant1": (0, 7), "variant2": (2, 9)},
        "3_known": {"variant1": (1, 4, 8), "variant2": (3, 5, 6)},
        "4_known": {"variant1": (1, 3, 5, 9), "variant2": (0, 1, 4, 6)},
        "5_known": {"variant1": (0, 2, 4, 6, 8), "variant2": (1, 3, 5, 7, 9)},
        "6_known": {"variant1": (0, 2, 4, 6, 7, 8), "variant2": (2, 3, 5, 7, 8, 9)},
        "7_known": {"variant1": (0, 1, 2, 4, 5, 7, 9), "variant2": (1, 2, 3, 5, 6, 8, 9)},
        "8_known": {"variant1": (0, 1, 2, 3, 5, 6, 7, 8), "variant2": (0, 1, 2, 4, 5, 6, 7, 9)},
        "9_known": {"variant1": (0, 1, 2, 3, 4, 5, 7, 8, 9), "variant2": (0, 1, 2, 4, 5, 6, 7, 8, 9)},
    },
    "svhn": {
        "1_known": {"variant1": (6,), "variant2": (3,)},
        "2_known": {"variant1": (0, 7), "variant2": (2, 9)},
        "3_known": {"variant1": (1, 4, 8), "variant2": (3, 5, 6)},
        "4_known": {"variant1": (1, 3, 5, 9), "variant2": (0, 1, 4, 6)},
        "5_known": {"variant1": (0, 2, 4, 6, 8), "variant2": (1, 3, 5, 7, 9)},
        "6_known": {"variant1": (0, 2, 4, 6, 7, 8), "variant2": (2, 3, 5, 7, 8, 9)},
        "7_known": {"variant1": (0, 1, 2, 4, 5, 7, 9), "variant2": (1, 2, 3, 5, 6, 8, 9)},
        "8_known": {"variant1": (0, 1, 2, 3, 5, 6, 7, 8), "variant2": (0, 1, 2, 4, 5, 6, 7, 9)},
        "9_known": {"variant1": (0, 1, 2, 3, 4, 5, 7, 8, 9), "variant2": (0, 1, 2, 4, 5, 6, 7, 8, 9)},
    },
}


def _large_class_dataset_known_layouts(num_classes: int) -> Dict[str, Dict[str, Tuple[int, ...]]]:
    out: Dict[str, Dict[str, Tuple[int, ...]]] = {}
    for k in range(1, 10):
        out[f"{k}_known"] = {
            "variant1": tuple(range(k)),
            "variant2": tuple(range(num_classes - k, num_classes)),
        }
    for k in (50, 100):
        if k > num_classes:
            continue
        out[f"{k}_known"] = {
            "variant1": tuple(range(k)),
            "variant2": tuple(range(num_classes - k, num_classes)),
        }
    return out


_BUILTIN_LAYOUTS["cifar100"] = _large_class_dataset_known_layouts(100)
_BUILTIN_LAYOUTS["tiny-imagenet"] = _large_class_dataset_known_layouts(200)
_BUILTIN_LAYOUTS["cifar10-100"] = copy.deepcopy(_BUILTIN_LAYOUTS["cifar10"])
_BUILTIN_LAYOUTS["cifar10-100"]["10_known"] = {"variant1": tuple(range(10))}
_BUILTIN_LAYOUTS["mnist-emnist"] = copy.deepcopy(_BUILTIN_LAYOUTS["mnist"])
_BUILTIN_LAYOUTS["mnist-emnist"]["10_known"] = {"variant1": tuple(range(10))}

GROUPED_KNOWN_LAYOUTS: Dict[str, Dict[str, Dict[str, Tuple[int, ...]]]] = _load_grouped_known_layouts()


def grouped_known_token(count_folder: str, variant: str) -> str:
    return f"{count_folder}/{variant}"


def grouped_known_tokens_for_dataset(dataset: str):
    dataset_key = str(dataset).lower()
    out = []
    for count_folder, by_variant in GROUPED_KNOWN_LAYOUTS.get(dataset_key, {}).items():
        for variant in by_variant.keys():
            out.append(grouped_known_token(count_folder, variant))
    return out


def resolve_grouped_known_token(dataset: str, token: str) -> Optional[Tuple[int, ...]]:
    dataset_key = str(dataset).lower()
    if "/" not in str(token):
        return None
    count_folder, variant = str(token).split("/", 1)
    return GROUPED_KNOWN_LAYOUTS.get(dataset_key, {}).get(count_folder, {}).get(variant)


def get_grouped_known_layout(dataset: str, known_classes: Iterable[int]) -> Optional[Tuple[str, str]]:
    dataset_key = str(dataset).lower()
    known_key = tuple(int(c) for c in known_classes)
    for count_folder, by_variant in GROUPED_KNOWN_LAYOUTS.get(dataset_key, {}).items():
        for variant, classes in by_variant.items():
            if tuple(classes) == known_key:
                return count_folder, variant
    return None


def iter_grouped_known_layouts(dataset: str):
    dataset_key = str(dataset).lower()
    for count_folder, by_variant in GROUPED_KNOWN_LAYOUTS.get(dataset_key, {}).items():
        for variant, classes in by_variant.items():
            yield count_folder, variant, tuple(classes)

