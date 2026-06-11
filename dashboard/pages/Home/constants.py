"""Home page option constants and large-experiment preset definitions."""

# Options
DATASET_SCALE_OPTIONS = ("large",)
SMALL_DATASETS = []
LARGE_DATASETS = ["cifar10-100", "mnist-emnist"]
HP_LARGE_DATASETS = ["cifar10-100", "mnist-emnist"]
AVAILABLE_DATASETS = list(LARGE_DATASETS)
MAIN_DEFAULT_EPOCHS = [100]
MAIN_DEFAULT_LR = [0.05]
MAIN_DEFAULT_OPTIMIZER = ["sgd"]
MAIN_DEFAULT_MOMENTUM = [0.9]

LARGE_VARIANT_OPTIONS = ("1", "2", "3", "4")
LARGE_VARIANT_LABELS = {
    "1": "1 (4800/class)",
    "2": "2 (2000/class)",
    "3": "3 (800/class)",
    "4": "4 (100/class)",
}
LARGE_POOL_DEFS = {
    "cifar10-100": {
        "a": {"label": "A", "token": "pool_a", "summary": "airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck"},
        "b": {"label": "B", "token": "pool_b", "summary": "bird, cat, deer, dog, frog, horse"},
        "c": {"label": "C", "token": "pool_c", "summary": "airplane, automobile, ship, truck"},
        "d": {"label": "D", "token": "pool_d", "summary": "automobile, dog, truck"},
        "e": {"label": "E", "token": "pool_e", "summary": "airplane, automobile, dog"},
        "f": {"label": "F", "token": "pool_f", "summary": "cat, dog, truck"},
        "g": {"label": "G", "token": "pool_g", "summary": "deer, horse, truck"},
        "h": {"label": "H", "token": "pool_h", "summary": "cat, dog"},
        "i": {"label": "I", "token": "pool_i", "summary": "deer, horse"},
        "j": {"label": "J", "token": "pool_j", "summary": "dog, airplane"},
        "k": {"label": "K", "token": "pool_k", "summary": "frog, ship"},
        "l": {"label": "L", "token": "pool_l", "summary": "automobile, truck"},
        "m": {"label": "M", "token": "pool_m", "summary": "automobile, airplane"},
    },
    "cifar10+cifar100": {
        "x": {"label": "X", "token": "x", "summary": "CIFAR-10 all classes + 10 fixed CIFAR-100 classes"},
        "y": {"label": "Y", "token": "y", "summary": "CIFAR-10 all classes + 50 fixed CIFAR-100 classes"},
    },
    "mnist-emnist": {
        "a": {"label": "A", "token": "pool_a", "summary": "full digit pool: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9"},
        "b": {"label": "B", "token": "pool_b", "summary": "loop/curved digits: 0, 3, 6, 8, 9"},
        "c": {"label": "C", "token": "pool_c", "summary": "open/angular digits: 1, 2, 4, 5, 7"},
        "d": {"label": "D", "token": "pool_d", "summary": "pair: 3, 8"},
        "e": {"label": "E", "token": "pool_e", "summary": "add 9 to pair 3, 8"},
        "f": {"label": "F", "token": "pool_f", "summary": "pair: 1, 7"},
        "g": {"label": "G", "token": "pool_g", "summary": "add 4 to pair 1, 7"},
        "h": {"label": "H", "token": "pool_h", "summary": "pair: 0, 6"},
        "i": {"label": "I", "token": "pool_i", "summary": "swap 6 for 9 in pair 0, 6"},
        "j": {"label": "J", "token": "pool_j", "summary": "trio: 1, 4, 7"},
        "k": {"label": "K", "token": "pool_k", "summary": "swap 7 for 2 in trio 1, 4, 7"},
    },
}


def _large_preset_id(dataset, pool_key, variant):
    if dataset == "cifar10-100":
        prefix = "c10"
    elif dataset == "cifar10+cifar100":
        prefix = "c10c100"
    elif dataset == "mnist-emnist":
        prefix = "mnistemnist"
    else:
        prefix = "tiny"
    return f"{prefix}_{pool_key}_{variant}"


def _large_known_spec(dataset, pool_key, variant):
    pool_def = LARGE_POOL_DEFS[dataset][pool_key]
    if dataset == "cifar10-100":
        return f"preset:c10p100_{pool_def['token']}_v{variant}"
    if dataset == "cifar10+cifar100":
        return f"preset:hp_c10c100_pool_{pool_def['token']}"
    if dataset == "mnist-emnist":
        return f"preset:mnistemnist_{pool_def['token']}_v{variant}"
    return f"preset:tiny_random_{pool_def['token']}_v{variant}"


LARGE_EXPERIMENT_PRESETS = {
    _large_preset_id(dataset, pool_key, variant): {
        "label": pool_def["label"] if dataset == "cifar10+cifar100" else f"{pool_def['label']}{variant}",
        "pool_label": pool_def["label"],
        "variant": variant,
        "dataset": dataset,
        "known_spec": _large_known_spec(dataset, pool_key, variant),
        "summary": pool_def["summary"],
    }
    for dataset, pools in LARGE_POOL_DEFS.items()
    for pool_key, pool_def in pools.items()
    for variant in (("1",) if dataset == "cifar10+cifar100" else LARGE_VARIANT_OPTIONS)
}

# Fixed-width labels for balanced pill buttons (dataset key -> display label)
DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "mnist-emnist": "MNIST+Letters",
    "fashion-mnist": "FMNIST",
    "cifar10": "CIF10",
    "cifar10-100": "C10+100",
    "cifar10+cifar100": "C10+C100",
    "cifar100": "CIF100",
    "svhn": "SVHN",
    "tiny-imagenet": "TinyIm",
}

# Short labels for model pills (model key -> display label)
MODEL_DISPLAY_NAMES = {
    "SimpleCNN": "SCNN",
    "SimpleCNN2": "SCNN2",
    "SimpleCNN3": "SCNN3",
    "SimpleCNN4": "SCNN4",
    "SimpleCNN5": "SCNN5",
    "VGG11BN": "VGG11",
    "VGG13BN": "VGG13",
    "VGG16BN": "VGG16",
    "ResNet18Custom": "RNet18",
    "ResNet34Custom": "RNet34",
    "ResNet50Custom": "RNet50",
}
# All models/datasets for Data Visualization (always show every option, not just sidebar selection)
ALL_VIZ_MODELS = list(MODEL_DISPLAY_NAMES.keys())
ALL_VIZ_DATASETS = list(AVAILABLE_DATASETS)
