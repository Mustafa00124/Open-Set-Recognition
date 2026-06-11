"""
Central definitions for grouped known-class layouts used in saved result paths.

Grouped presets save under ``<dataset>/<N_known>/<variantX>/`` (no ``Known_*`` segment).
Class indices are stored in result JSON ``known_classes``. Legacy trees may still use
``<N_known>/<variantX>/<Known_i_j_...>/``; readers try the new path first, then legacy.

This module now focuses on class-name labels and path helpers. Legacy grouped
known-class presets live in ``study.known_presets``.
"""

from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from study.known_presets import (
    GROUPED_KNOWN_LAYOUTS,
    get_grouped_known_layout,
    grouped_known_token,
    grouped_known_tokens_for_dataset,
    iter_grouped_known_layouts,
    resolve_grouped_known_token,
)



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
    if dataset_key in ("mnist+emnist", "mnist-emnist") and len(known_classes) == 36:
        return ["Known_36"]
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



