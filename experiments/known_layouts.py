"""
Central definitions for grouped known-class layouts used in saved result paths.

Structure:
  GROUPED_KNOWN_LAYOUTS[dataset][count_folder][variant] -> tuple of class indices

Layouts are loaded from experiments/known_class_config.json when present; edit that
file to change which classes are known/unknown for each preset (1_known..9_known,
variant1 and variant2 per dataset).
"""

import copy
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _config_path() -> Path:
    return Path(__file__).resolve().parent / "known_class_config.json"


def _deep_tuples(obj):
    """Convert nested dicts with list values to tuple values for class indices."""
    if isinstance(obj, dict):
        return {k: _deep_tuples(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return tuple(int(x) for x in obj)
    return obj


def _load_grouped_known_layouts() -> Dict[str, Dict[str, Dict[str, Tuple[int, ...]]]]:
    """Start from built-in (all 1–9 presets); merge in known_class_config.json when present so config overrides only what it defines."""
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
    return result


DATASET_CLASS_NAMES = {
    "mnist": {
        0: "0",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "5",
        6: "6",
        7: "7",
        8: "8",
        9: "9",
    },
    "fashion-mnist": {
        0: "tshirt_top",
        1: "trouser",
        2: "pullover",
        3: "dress",
        4: "coat",
        5: "sandal",
        6: "shirt",
        7: "sneaker",
        8: "bag",
        9: "ankle_boot",
    },
    "cifar10": {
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
    },
}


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
}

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


def get_known_path_parts(dataset: str, known_classes: Iterable[int]) -> List[str]:
    known_classes = [int(c) for c in known_classes]
    known_folder = "Known_" + "_".join(str(c) for c in known_classes)
    layout = get_grouped_known_layout(dataset, known_classes)
    if layout is None:
        return [known_folder]
    count_folder, variant = layout
    return [count_folder, variant, known_folder]


def describe_known_classes(dataset: str, known_classes: Iterable[int]) -> str:
    dataset_key = str(dataset).lower()
    names = DATASET_CLASS_NAMES.get(dataset_key, {})
    out = []
    for c in known_classes:
        c = int(c)
        out.append(names.get(c, str(c)))
    return ", ".join(out)


def describe_grouped_known_token(dataset: str, token: str) -> Optional[str]:
    classes = resolve_grouped_known_token(dataset, token)
    if classes is None:
        return None
    return describe_known_classes(dataset, classes)


def resolve_known_classes_value(dataset: str, value: str) -> Optional[str]:
    s = str(value).strip()
    grouped = resolve_grouped_known_token(dataset, s)
    if grouped is not None:
        return ",".join(str(x) for x in grouped)
    if "/" in s:
        return None
    if "_" in s and "/" not in s:
        return s.replace("_", ",")
    try:
        n = int(s)
        return ",".join(str(i) for i in range(n))
    except ValueError:
        return s


def iter_grouped_known_layouts(dataset: str):
    dataset_key = str(dataset).lower()
    for count_folder, by_variant in GROUPED_KNOWN_LAYOUTS.get(dataset_key, {}).items():
        for variant, classes in by_variant.items():
            yield count_folder, variant, tuple(classes)
