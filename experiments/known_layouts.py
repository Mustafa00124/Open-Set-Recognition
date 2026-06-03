"""
Central definitions for grouped known-class layouts used in saved result paths.

Grouped presets save under ``<dataset>/<N_known>/<variantX>/`` (no ``Known_*`` segment).
Class indices are stored in result JSON ``known_classes``. Legacy trees may still use
``<N_known>/<variantX>/<Known_i_j_...>/``; readers try the new path first, then legacy.

Layouts are loaded from experiments/known_class_config.json when present; edit that
file to change which classes are known/unknown for each preset (1_known..9_known,
variant1 and variant2 per dataset). CIFAR-100 and Tiny ImageNet define 50_known and
100_known in addition to 1..9; other datasets omit those larger presets.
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
    return _normalize_layout_counts(result)


def _allowed_counts_for_dataset(dataset: str, max_classes: int) -> set:
    # Requested preset family: 1..9 plus 50 and 100.
    # Keep only counts that are valid for the dataset class budget.
    base = set(range(1, 10)) | {50, 100}
    # Hybrid CIFAR-10-vs-100 uses a fixed 10-known setup in practice.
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
        class_names = DATASET_CLASS_NAMES.get(ds_key, {})
        class_budget = len(class_names) if class_names else int(dataset_class_budget.get(ds_key, 0))
        if class_budget <= 0:
            continue
        allowed = _allowed_counts_for_dataset(ds_key, class_budget)
        keep_counts = {f"{k}_known" for k in allowed}
        for count_folder in list(by_count.keys()):
            if count_folder not in keep_counts:
                del by_count[count_folder]
    return normalized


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
    "mnist-emnist": {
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
    # Known labels are CIFAR-10 IDs only; CIFAR-100 side uses disjoint eval labels (see dataloader).
    "cifar10-100": {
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
    # SVHN: digit classes 0–9 (same indices as MNIST-style labels).
    "svhn": {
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
}

CIFAR100_CLASS_NAMES = [
    "apple",
    "aquarium_fish",
    "baby",
    "bear",
    "beaver",
    "bed",
    "bee",
    "beetle",
    "bicycle",
    "bottle",
    "bowl",
    "boy",
    "bridge",
    "bus",
    "butterfly",
    "camel",
    "can",
    "castle",
    "caterpillar",
    "cattle",
    "chair",
    "chimpanzee",
    "clock",
    "cloud",
    "cockroach",
    "couch",
    "crab",
    "crocodile",
    "cup",
    "dinosaur",
    "dolphin",
    "elephant",
    "flatfish",
    "forest",
    "fox",
    "girl",
    "hamster",
    "house",
    "kangaroo",
    "keyboard",
    "lamp",
    "lawn_mower",
    "leopard",
    "lion",
    "lizard",
    "lobster",
    "man",
    "maple_tree",
    "motorcycle",
    "mountain",
    "mouse",
    "mushroom",
    "oak_tree",
    "orange",
    "orchid",
    "otter",
    "palm_tree",
    "pear",
    "pickup_truck",
    "pine_tree",
    "plain",
    "plate",
    "poppy",
    "porcupine",
    "possum",
    "rabbit",
    "raccoon",
    "ray",
    "road",
    "rocket",
    "rose",
    "sea",
    "seal",
    "shark",
    "shrew",
    "skunk",
    "skyscraper",
    "snail",
    "snake",
    "spider",
    "squirrel",
    "streetcar",
    "sunflower",
    "sweet_pepper",
    "table",
    "tank",
    "telephone",
    "television",
    "tiger",
    "tractor",
    "train",
    "trout",
    "tulip",
    "turtle",
    "wardrobe",
    "whale",
    "willow_tree",
    "wolf",
    "woman",
    "worm",
]

EMNIST_LETTER_NAMES = [chr(ord("A") + i) for i in range(26)]


def describe_class_name(dataset: str, class_id: int) -> str:
    """Return a human-readable class name for a dataset-specific class id."""
    dataset_key = str(dataset).lower()
    cls = int(class_id)
    if dataset_key == "cifar10-100":
        if 0 <= cls < 10:
            return DATASET_CLASS_NAMES["cifar10"].get(cls, str(cls))
        if 10 <= cls < 110:
            idx = cls - 10
            if 0 <= idx < len(CIFAR100_CLASS_NAMES):
                return CIFAR100_CLASS_NAMES[idx]
            return str(cls)
    if dataset_key == "mnist-emnist":
        if 0 <= cls < 10:
            return DATASET_CLASS_NAMES["mnist"].get(cls, str(cls))
        if 10 <= cls < 36:
            idx = cls - 10
            if 0 <= idx < len(EMNIST_LETTER_NAMES):
                return EMNIST_LETTER_NAMES[idx]
            return str(cls)
    if dataset_key == "cifar100":
        if 0 <= cls < len(CIFAR100_CLASS_NAMES):
            return CIFAR100_CLASS_NAMES[cls]
        return str(cls)
    names = DATASET_CLASS_NAMES.get(dataset_key, {})
    return names.get(cls, str(cls))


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
    # Same 1–9_known structure as CIFAR-10 (10 classes); SVHN uses digit labels 0–9.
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
    """
    Presets for datasets with many classes: 1..9 known plus 50 and 100 where
    ``num_classes`` allows. variant1 = lowest-index classes; variant2 = highest-index.
    """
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


def get_known_path_parts(dataset: str, known_classes: Iterable[int]) -> List[str]:
    """
    Path segments under result_dir/<method>/<dataset>/ for saving runs.

    - Grouped presets (``N_known/variantX``): 1..9 on all built-in datasets; 20 and 50
      only on cifar100 and tiny-imagenet. Uses ``N_known/variantX`` only (no ``Known_*`` folder).
      Exact class indices remain in results JSON ``known_classes`` (no redundant ``Known_*`` folder).
    - Ungrouped / ad-hoc class lists: single segment ``Known_i_j_...`` (unchanged).
    """
    known_classes = [int(c) for c in known_classes]
    dataset_key = str(dataset).lower()
    if dataset_key in ("cifar10+cifar100", "cifar10-100") and len(known_classes) == 110:
        return ["Known_110"]
    known_folder = "Known_" + "_".join(str(c) for c in known_classes)
    layout = get_grouped_known_layout(dataset, known_classes)
    if layout is None:
        return [known_folder]
    count_folder, variant = layout
    return [count_folder, variant]


def iter_known_rel_paths_for_results(dataset: str, known_classes: Iterable[int]) -> List[str]:
    """
    Relative paths under <dataset>/ when resolving saved runs (new layout first, then legacy).

    Legacy grouped runs used ``N_known/variantX/Known_i_j_...``; readers should try
    ``iter_known_rel_paths_for_results`` in order until a file is found.
    """
    kc = [int(c) for c in known_classes]
    primary = "/".join(get_known_path_parts(dataset, kc))
    layout = get_grouped_known_layout(dataset, kc)
    if layout is None:
        return [primary]
    known_leaf = "Known_" + "_".join(str(c) for c in kc)
    cf, var = layout
    legacy = f"{cf}/{var}/{known_leaf}"
    if legacy == primary:
        return [primary]
    return [primary, legacy]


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
