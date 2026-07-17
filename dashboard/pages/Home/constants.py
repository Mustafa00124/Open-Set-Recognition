"""Home page option constants and large-experiment preset definitions."""

# Options
DATASET_SCALE_OPTIONS = ("large",)
SMALL_DATASETS = []
LARGE_DATASETS = ["cifar10-100", "mnist-emnist", "imagenet"]
HP_LARGE_DATASETS = list(LARGE_DATASETS)
AVAILABLE_DATASETS = list(LARGE_DATASETS)
MAIN_DEFAULT_EPOCHS = [100]
MAIN_DEFAULT_LR = [0.05]
MAIN_DEFAULT_OPTIMIZER = ["sgd"]
MAIN_DEFAULT_MOMENTUM = [0.9]

LARGE_VARIANT_OPTIONS = ("1", "2", "3", "4")
IMAGENET_VARIANT_OPTIONS = ("v1000", "v500")
LARGE_VARIANT_LABELS = {
    "1": "1 (4800/class)",
    "2": "2 (2000/class)",
    "3": "3 (800/class)",
    "4": "4 (100/class)",
    "v1000": "v1000 (1000/class)",
    "v500": "v500 (500/class)",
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
        "n": {"label": "N", "token": "pool_n", "summary": "automobile, deer"},
        "o": {"label": "O", "token": "pool_o", "summary": "bird, cat, dog"},
        "p": {"label": "P", "token": "pool_p", "summary": "bird, deer, horse"},
        "q": {"label": "Q", "token": "pool_q", "summary": "airplane, bird, dog"},
        "r": {"label": "R", "token": "pool_r", "summary": "bird, frog, ship"},
        "s": {"label": "S", "token": "pool_s", "summary": "automobile, cat, dog"},
        "t": {"label": "T", "token": "pool_t", "summary": "automobile, deer, horse"},
        "u": {"label": "U", "token": "pool_u", "summary": "automobile, frog, ship"},
    },
    "cifar10+cifar100": {
        "x": {"label": "X", "token": "x", "summary": "CIFAR-10 all classes + 10 fixed CIFAR-100 classes"},
        "y": {"label": "Y", "token": "y", "summary": "CIFAR-10 all classes + 50 fixed CIFAR-100 classes"},
    },
    "mnist-emnist": {
        "a": {"label": "A", "token": "pool_a", "summary": "full digit pool: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9"},
        "b": {"label": "B", "token": "pool_b", "summary": "close pair: 3, 5"},
        "c": {"label": "C", "token": "pool_c", "summary": "close pair: 8, 9"},
        "d": {"label": "D", "token": "pool_d", "summary": "middle pair: 3, 9"},
        "e": {"label": "E", "token": "pool_e", "summary": "middle pair: 1, 3"},
        "f": {"label": "F", "token": "pool_f", "summary": "far pair: 6, 7"},
        "g": {"label": "G", "token": "pool_g", "summary": "far pair: 3, 4"},
        "h": {"label": "H", "token": "pool_h", "summary": "pair 3, 5 plus 7"},
        "i": {"label": "I", "token": "pool_i", "summary": "pair 8, 9 plus 7"},
        "j": {"label": "J", "token": "pool_j", "summary": "pair 3, 9 plus 7"},
        "k": {"label": "K", "token": "pool_k", "summary": "pair 1, 3 plus 7"},
        "l": {"label": "L", "token": "pool_l", "summary": "pair 3, 4 plus 7"},
        "m": {"label": "M", "token": "pool_m", "summary": "pair 3, 5 plus 4"},
        "n": {"label": "N", "token": "pool_n", "summary": "pair 8, 9 plus 4"},
        "o": {"label": "O", "token": "pool_o", "summary": "pair 3, 9 plus 4"},
        "p": {"label": "P", "token": "pool_p", "summary": "pair 1, 3 plus 4"},
        "q": {"label": "Q", "token": "pool_q", "summary": "pair 6, 7 plus 4"},
        "r": {"label": "R", "token": "pool_r", "summary": "pair 3, 5 plus 8"},
        "s": {"label": "S", "token": "pool_s", "summary": "pair 3, 9 plus 8"},
        "t": {"label": "T", "token": "pool_t", "summary": "pair 1, 3 plus 8"},
        "u": {"label": "U", "token": "pool_u", "summary": "pair 6, 7 plus 8"},
        "v": {"label": "V", "token": "pool_v", "summary": "pair 3, 4 plus 8"},
    },
    "imagenet": {
        "a": {"label": "A", "token": "pool_a", "summary": "full known pool: Tabby Cat, Red Fox, Ambulance, Fire Truck, Hammer, Screwdriver, Hotdog, Banana, Poncho, T-Shirt"},
        "b": {"label": "B", "token": "pool_b", "summary": "close pair: Hammer, Screwdriver"},
        "c": {"label": "C", "token": "pool_c", "summary": "middle pair: Tabby Cat, T-Shirt"},
        "d": {"label": "D", "token": "pool_d", "summary": "far pair: Red Fox, Ambulance"},
        "e": {"label": "E", "token": "pool_e", "summary": "close pair plus Banana: Hammer, Screwdriver, Banana"},
        "f": {"label": "F", "token": "pool_f", "summary": "middle pair plus Banana: Tabby Cat, T-Shirt, Banana"},
        "g": {"label": "G", "token": "pool_g", "summary": "far pair plus Banana: Red Fox, Ambulance, Banana"},
        "h": {"label": "H", "token": "pool_h", "summary": "close pair plus Fire Truck: Hammer, Screwdriver, Fire Truck"},
        "i": {"label": "I", "token": "pool_i", "summary": "middle pair plus Fire Truck: Tabby Cat, T-Shirt, Fire Truck"},
        "j": {"label": "J", "token": "pool_j", "summary": "far pair plus Fire Truck: Red Fox, Ambulance, Fire Truck"},
    },
}


def _large_preset_id(dataset, pool_key, variant):
    if dataset == "cifar10-100":
        prefix = "c10"
    elif dataset == "cifar10+cifar100":
        prefix = "c10c100"
    elif dataset == "mnist-emnist":
        prefix = "mnistemnist"
    elif dataset == "imagenet":
        prefix = "imagenet"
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
    if dataset == "imagenet":
        return f"preset:imagenet_{pool_def['token']}_{variant}"
    return f"preset:tiny_random_{pool_def['token']}_v{variant}"


LARGE_EXPERIMENT_PRESETS = {
    _large_preset_id(dataset, pool_key, variant): {
        "label": (
            pool_def["label"]
            if dataset == "cifar10+cifar100"
            else f"{pool_def['label']} {variant}" if dataset == "imagenet" else f"{pool_def['label']}{variant}"
        ),
        "pool_label": pool_def["label"],
        "variant": variant,
        "dataset": dataset,
        "known_spec": _large_known_spec(dataset, pool_key, variant),
        "summary": pool_def["summary"],
    }
    for dataset, pools in LARGE_POOL_DEFS.items()
    for pool_key, pool_def in pools.items()
    for variant in (
        ("1",)
        if dataset == "cifar10+cifar100"
        else (IMAGENET_VARIANT_OPTIONS if dataset == "imagenet" else LARGE_VARIANT_OPTIONS)
    )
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
    "imagenet": "ImageNet-64",
}

# Short labels for model pills (model key -> display label)
MODEL_DISPLAY_NAMES = {
    "SimpleCNN": "SCNN",
    "SimpleCNN2": "SCNN2",
    "SimpleCNN3": "SCNN3",
    "SimpleCNN4": "SCNN4",
    "SimpleCNN5": "SCNN5",
    "SimpleCNNImageNet": "SCNN-64",
    "SimpleCNN2ImageNet": "SCNN2-64",
    "SimpleCNN3ImageNet": "SCNN3-64",
    "SimpleCNN4ImageNet": "SCNN4-64",
    "SimpleCNN5ImageNet": "SCNN5-64",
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
