"""
Shared config builder: derive experiment list from sweep params (single source of truth).
Used by dashboard and runner so we don't store duplicated experiment configs.
"""
import json
import random
from collections import defaultdict

from study.known_layouts import resolve_known_classes_value
from dataloading.imagenet_manifest import IMAGENET_DUMMY_POOLS, IMAGENET_POOL_CLASSES, imagenet_known_classes_value


_DATASET_ALIASES = {
    "fashion_mnist": "fashion-mnist",
    "fmnist": "fashion-mnist",
    "cifar10_100": "cifar10-100",
    "cif10-100": "cifar10-100",
    "cifar10+100": "cifar10-100",
    "cifar10_cifar100": "cifar10+cifar100",
    "c10+c100": "cifar10+cifar100",
    "c10c100": "cifar10+cifar100",
    "mnist_emnist": "mnist-emnist",
    "mnist+emnist": "mnist-emnist",
    "mnist_letters": "mnist-emnist",
    "mnist-emnist-letters": "mnist-emnist",
    "tiny_imagenet": "tiny-imagenet",
    "tinyimagenet": "tiny-imagenet",
    "imagenet64": "imagenet",
    "imagenet-64": "imagenet",
    "imagenet128": "imagenet",
    "imagenet-128": "imagenet",
}

_LARGE_VARIANT_MAX_PER_CLASS = {"1": 4800, "2": 2000, "3": 800, "4": 100}
_CIFAR10_100_POOL_KNOWN = {
    "a": ("A", "0,1,2,3,4,5,6,7,8,9"),
    "b": ("B", "2,3,4,5,6,7"),
    "c": ("C", "0,1,8,9"),
    "d": ("D", "1,5,9"),
    "e": ("E", "0,1,5"),
    "f": ("F", "3,5,9"),
    "g": ("G", "4,7,9"),
    "h": ("H", "3,5"),
    "i": ("I", "4,7"),
    "j": ("J", "0,5"),
    "k": ("K", "6,8"),
    "l": ("L", "1,9"),
    "m": ("M", "0,1"),
    "n": ("N", "1,4"),
    "o": ("O", "2,3,5"),
    "p": ("P", "2,4,7"),
    "q": ("Q", "0,2,5"),
    "r": ("R", "2,6,8"),
    "s": ("S", "1,3,5"),
    "t": ("T", "1,4,7"),
    "u": ("U", "1,6,8"),
}
CIFAR10_100_PRESETS = {
    f"preset:c10p100_pool_{pool_key}_v{version}": {
        "known": known,
        "pool": pool_name,
        "version": version,
        "max_per_class": max_per_class,
    }
    for pool_key, (pool_name, known) in _CIFAR10_100_POOL_KNOWN.items()
    for version, max_per_class in _LARGE_VARIANT_MAX_PER_CLASS.items()
}

# Legacy alias so older configs and runs still resolve to the new A label.
CIFAR10_100_PRESETS.update({
    f"preset:c10p100_full_v{version}": {
        "known": "0,1,2,3,4,5,6,7,8,9",
        "pool": "A",
        "version": version,
        "max_per_class": max_per_class,
    }
    for version, max_per_class in _LARGE_VARIANT_MAX_PER_CLASS.items()
})

_MNIST_EMNIST_POOL_KNOWN = {
    "a": ("A", "0,1,2,3,4,5,6,7,8,9"),
    "b": ("B", "3,5"),
    "c": ("C", "8,9"),
    "d": ("D", "3,9"),
    "e": ("E", "1,3"),
    "f": ("F", "6,7"),
    "g": ("G", "3,4"),
    "h": ("H", "3,5,7"),
    "i": ("I", "7,8,9"),
    "j": ("J", "3,7,9"),
    "k": ("K", "1,3,7"),
    "l": ("L", "3,4,7"),
    "m": ("M", "3,4,5"),
    "n": ("N", "4,8,9"),
    "o": ("O", "3,4,9"),
    "p": ("P", "1,3,4"),
    "q": ("Q", "4,6,7"),
    "r": ("R", "3,5,8"),
    "s": ("S", "3,8,9"),
    "t": ("T", "1,3,8"),
    "u": ("U", "6,7,8"),
    "v": ("V", "3,4,8"),
}
MNIST_EMNIST_PRESETS = {
    f"preset:mnistemnist_pool_{pool_key}_v{version}": {
        "known": known,
        "pool": pool_name,
        "version": version,
        "max_per_class": max_per_class,
    }
    for pool_key, (pool_name, known) in _MNIST_EMNIST_POOL_KNOWN.items()
    for version, max_per_class in _LARGE_VARIANT_MAX_PER_CLASS.items()
}

_TINY_RANDOM_POOL_SEEDS = {
    "a": ("A", 1401),
    "b": ("B", 1402),
    "c": ("C", 1403),
    "d": ("D", 1404),
    "e": ("E", 1405),
    "f": ("F", 1406),
}
_TINY_RANDOM_PRESETS = {
    f"preset:tiny_random_{pool_key}_v{version}": {
        "seed": seed,
        "pool": pool_name,
        "version": version,
        "max_per_class": max_per_class,
    }
    for pool_key, (pool_name, seed) in _TINY_RANDOM_POOL_SEEDS.items()
    for version, max_per_class in _LARGE_VARIANT_MAX_PER_CLASS.items()
}

_HP_C10C100_C100_CLASSES = {
    "x": [12, 18, 32, 42, 45, 46, 57, 68, 92, 95],
    "y": [
        0, 1, 3, 5, 7, 9, 11, 12, 13, 15,
        17, 18, 19, 20, 21, 22, 23, 25, 27, 31,
        32, 35, 38, 41, 44, 45, 48, 50, 51, 53,
        54, 59, 60, 62, 64, 67, 72, 73, 75, 76,
        78, 80, 81, 83, 84, 85, 86, 87, 98, 99,
    ],
}
HP_C10C100_PRESETS = {
    f"preset:hp_c10c100_pool_{pool_key}": {
        "known": ",".join(str(x) for x in list(range(10)) + [int(c) + 10 for c in c100_classes]),
        "pool": pool_key.upper(),
        "version": "",
        "max_train_per_class": 500,
        "max_test_per_class": 100,
    }
    for pool_key, c100_classes in _HP_C10C100_C100_CLASSES.items()
}

IMAGENET_VARIANTS = {
    "v1000": {"max_train_per_class": 1000, "max_test_per_class": 300},
    "v500": {"max_train_per_class": 500, "max_test_per_class": 300},
}
IMAGENET_PRESETS = {
    f"preset:imagenet_pool_{pool_key.lower()}_{variant}": {
        "known": ",".join(str(c) for c in IMAGENET_POOL_CLASSES.get(pool_key, IMAGENET_POOL_CLASSES["A"])),
        "pool": pool_key,
        "version": variant,
        **variant_meta,
    }
    for pool_key in IMAGENET_DUMMY_POOLS
    for variant, variant_meta in IMAGENET_VARIANTS.items()
}
IMAGENET_PRESETS.update({
    "preset:imagenet_v1000": {
        "known": imagenet_known_classes_value(),
        "pool": "A",
        "version": "v1000",
        **IMAGENET_VARIANTS["v1000"],
    },
    "preset:imagenet_v500": {
        "known": imagenet_known_classes_value(),
        "pool": "A",
        "version": "v500",
        **IMAGENET_VARIANTS["v500"],
    },
})


def normalize_dataset_name(dataset):
    """Canonical dataset key used by loaders/layout resolvers."""
    ds = str(dataset).strip().lower()
    return _DATASET_ALIASES.get(ds, ds)


def parse_known_classes_list(known_classes_list_str):
    items = [x.strip() for x in str(known_classes_list_str).replace(",", " ").split() if x.strip()]
    return items


def parse_int_list(s):
    return [int(x.strip()) for x in str(s).replace(",", " ").split() if x.strip()]


def parse_float_list(s):
    return [float(x.strip()) for x in str(s).replace(",", " ").split() if x.strip()]


def parse_str_list(s):
    return [x.strip() for x in str(s).replace(",", " ").split() if x.strip()]


def _tiny_known_from_seed(seed):
    rng = random.Random(seed)
    classes = sorted(rng.sample(range(200), 20))
    return ",".join(str(x) for x in classes)


def _resolve_large_preset(dataset, known_spec):
    token = str(known_spec).strip()
    if dataset == "cifar10-100":
        meta = CIFAR10_100_PRESETS.get(token)
        if meta is not None:
            return {
                "known_classes": meta["known"],
                "max_train_samples_per_known_class": int(meta.get("max_per_class", 0) or 0),
                "pool": str(meta.get("pool", "")).strip(),
                "pool_version": str(meta.get("version", "")).strip(),
            }
        if token:
            return {"known_classes": token, "max_train_samples_per_known_class": 0, "pool": None, "pool_version": None}
        return None
    if dataset == "mnist-emnist":
        meta = MNIST_EMNIST_PRESETS.get(token)
        if meta is not None:
            return {
                "known_classes": meta["known"],
                "max_train_samples_per_known_class": int(meta.get("max_per_class", 0) or 0),
                "pool": str(meta.get("pool", "")).strip(),
                "pool_version": str(meta.get("version", "")).strip(),
            }
        if token:
            return {"known_classes": token, "max_train_samples_per_known_class": 0, "pool": None, "pool_version": None}
        return None
    if dataset == "tiny-imagenet":
        meta = _TINY_RANDOM_PRESETS.get(token)
        if meta is not None:
            return {
                "known_classes": _tiny_known_from_seed(int(meta["seed"])),
                "max_train_samples_per_known_class": int(meta.get("max_per_class", 0) or 0),
                "pool": str(meta.get("pool", "")).strip(),
                "pool_version": str(meta.get("version", "")).strip(),
            }
    if dataset == "cifar10+cifar100":
        meta = HP_C10C100_PRESETS.get(token)
        if meta is not None:
            return {
                "known_classes": meta["known"],
                "max_train_samples_per_known_class": int(meta.get("max_train_per_class", 0) or 0),
                "max_test_samples_per_known_class": int(meta.get("max_test_per_class", 0) or 0),
                "pool": str(meta.get("pool", "")).strip(),
                "pool_version": str(meta.get("version", "")).strip(),
            }
    if dataset == "imagenet":
        meta = IMAGENET_PRESETS.get(token)
        if meta is not None:
            return {
                "known_classes": meta["known"],
                "max_train_samples_per_known_class": int(meta.get("max_train_per_class", 0) or 0),
                "max_test_samples_per_known_class": int(meta.get("max_test_per_class", 0) or 0),
                "pool": str(meta.get("pool", "")).strip(),
                "pool_version": str(meta.get("version", "")).strip(),
            }
    return None


def _build_hp_candidates(
    model_list,
    batchsize_list,
    cd_lr_list,
    weight_decay_list,
    dropout_list,
    label_smoothing_list,
    sampling_mode_list,
    use_batchnorm_list,
    optimizer_list,
    momentum_list,
):
    """Return the cartesian product for the HP-only part of a sweep."""
    candidates = []
    for model in model_list:
        for batch_size in batchsize_list:
            for cd_lr in cd_lr_list:
                for weight_decay in weight_decay_list:
                    for dropout in dropout_list:
                        for label_smoothing in label_smoothing_list:
                            for sampling_mode in sampling_mode_list:
                                for use_batchnorm in use_batchnorm_list:
                                    for optimizer in optimizer_list:
                                        for momentum in momentum_list:
                                            candidates.append({
                                                "model": model,
                                                "batch_size": batch_size,
                                                "cd_lr": cd_lr,
                                                "weight_decay": weight_decay,
                                                "dropout": dropout,
                                                "label_smoothing": label_smoothing,
                                                "sampling_mode": str(sampling_mode),
                                                "use_batchnorm": int(use_batchnorm),
                                                "optimizer": optimizer,
                                                "momentum": momentum,
                                            })
    return candidates


def _balanced_level_targets(levels, sample_size, rng):
    """Split sample_size across levels as evenly as possible, with randomized remainder assignment."""
    levels = list(levels)
    if not levels:
        return {}
    base, remainder = divmod(int(sample_size), len(levels))
    targets = {lvl: base for lvl in levels}
    if remainder > 0:
        for lvl in rng.sample(levels, remainder):
            targets[lvl] += 1
    return targets


def sample_balanced_hp_pool(
    model_list,
    batchsize_list,
    cd_lr_list,
    weight_decay_list,
    dropout_list,
    label_smoothing_list,
    sampling_mode_list,
    use_batchnorm_list,
    optimizer_list,
    momentum_list,
    sample_size,
    sample_seed=0,
):
    """
    Sample a balanced subset of HP configs from the cartesian product of
    model / batch size / LR / optimizer / momentum.

    The sampler prefers configurations that keep each level of model, LR,
    optimizer, and batch size represented as evenly as possible.
    """
    candidates = _build_hp_candidates(
        model_list,
        batchsize_list,
        cd_lr_list,
        weight_decay_list,
        dropout_list,
        label_smoothing_list,
        sampling_mode_list,
        use_batchnorm_list,
        optimizer_list,
        momentum_list,
    )
    if sample_size is None:
        return candidates
    sample_size = int(sample_size)
    if sample_size <= 0 or sample_size >= len(candidates):
        return candidates

    rng = random.Random(sample_seed)
    rng.shuffle(candidates)

    balance_fields = {
        "model": "model",
        "batch_size": "batch_size",
        "cd_lr": "cd_lr",
        "optimizer": "optimizer",
    }
    targets = {
        field: _balanced_level_targets(sorted({c[key] for c in candidates}), sample_size, rng)
        for field, key in balance_fields.items()
    }
    counts = {field: defaultdict(int) for field in balance_fields}

    selected = []
    remaining = list(candidates)
    while remaining and len(selected) < sample_size:
        best_idx = None
        best_score = None
        for idx, cand in enumerate(remaining):
            score = 0.0
            for field, key in balance_fields.items():
                level = cand[key]
                score += max(0, targets[field].get(level, 0) - counts[field][level])
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is None or best_score is None or best_score <= 0:
            # All targets are already satisfied: finish with a randomized tail.
            selected.extend(remaining[: sample_size - len(selected)])
            break
        cand = remaining.pop(best_idx)
        selected.append(cand)
        for field, key in balance_fields.items():
            counts[field][cand[key]] += 1

    if len(selected) < sample_size:
        selected.extend(remaining[: sample_size - len(selected)])
    return selected


def build_configs(
    method_list,
    dataset_list,
    known_classes_list,
    init_seed_list,
    batchsize_list,
    cd_lr_list,
    weight_decay_list,
    dropout_list,
    label_smoothing_list,
    sampling_mode_list,
    use_batchnorm_list,
    epochs_classifier_list,
    model_list,
    optimizer_list,
    momentum_list,
    grid_size_list,
    device,
    datadir,
    save_results,
    save_classifier,
    result_dir,
    save_sample_images,
    hp_configs=None,
    neg_integration_list=None,
    contrastive_lambda_list=None,
    contrastive_margin_list=None,
    compute_bls_evt=True,
    ssl_method="none",
    ssl_epochs=10,
    ssl_lr=1e-3,
    ssl_weight_decay=1e-5,
    ssl_temperature=0.2,
    ssl_mask_ratio=0.4,
    ssl_mask_block_size=4,
    ssl_freeze_backbone=False,
    openmix_max_grabcut=32,
):
    known_parsed = parse_known_classes_list(known_classes_list)
    configs = []
    neg_integration_list = neg_integration_list or ["kplus1"]
    contrastive_lambda_list = contrastive_lambda_list or [0.2]
    contrastive_margin_list = contrastive_margin_list or [0.0]
    hp_configs = hp_configs or _build_hp_candidates(
        model_list,
        batchsize_list,
        cd_lr_list,
        weight_decay_list,
        dropout_list,
        label_smoothing_list,
        sampling_mode_list,
        use_batchnorm_list,
        optimizer_list,
        momentum_list,
    )
    dataset_list_norm = [normalize_dataset_name(ds) for ds in dataset_list]
    for init_seed in init_seed_list:
        for dataset in dataset_list_norm:
            resolved_known_entries = []
            for known_spec in known_parsed:
                known_spec_str = str(known_spec).strip()
                large_meta = _resolve_large_preset(dataset, known_spec_str)
                if large_meta is not None:
                    known_classes = large_meta.get("known_classes")
                    if known_classes is None:
                        continue
                    resolved_known_entries.append({
                        "known_classes": known_classes,
                        "max_train_samples_per_known_class": int(large_meta.get("max_train_samples_per_known_class", 0) or 0),
                        "max_test_samples_per_known_class": int(large_meta.get("max_test_samples_per_known_class", 0) or 0),
                        "pool": large_meta.get("pool"),
                        "pool_version": large_meta.get("pool_version"),
                    })
                    continue
                if dataset in ("cifar10-100", "mnist-emnist", "tiny-imagenet"):
                    known_classes = resolve_known_classes_value(dataset, known_spec)
                else:
                    # Grouped tokens (e.g. 50_known/variant1) exist only for datasets that define them
                    # in study.known_layouts; others are skipped here (no experiment row).
                    known_classes = resolve_known_classes_value(dataset, known_spec)
                if known_classes is None:
                    continue
                resolved_known_entries.append({
                    "known_classes": known_classes,
                    "max_train_samples_per_known_class": 0,
                    "max_test_samples_per_known_class": 0,
                    "pool": None,
                    "pool_version": None,
                })
            if dataset == "cifar10-100" and not resolved_known_entries:
                # Default hybrid setting for legacy sweeps.
                resolved_known_entries = [{
                    "known_classes": CIFAR10_100_PRESETS["preset:c10p100_pool_a_v1"]["known"],
                    "max_train_samples_per_known_class": 0,
                    "max_test_samples_per_known_class": 0,
                    "pool": "A",
                    "pool_version": "1",
                }]
            if dataset == "mnist-emnist" and not resolved_known_entries:
                resolved_known_entries = [{
                    "known_classes": MNIST_EMNIST_PRESETS["preset:mnistemnist_pool_a_v1"]["known"],
                    "max_train_samples_per_known_class": 0,
                    "max_test_samples_per_known_class": 0,
                    "pool": "A",
                    "pool_version": "1",
                }]
            if dataset == "tiny-imagenet" and not resolved_known_entries:
                resolved_known_entries = [{
                    "known_classes": _tiny_known_from_seed(_TINY_RANDOM_PRESETS["preset:tiny_random_a_v1"]["seed"]),
                    "max_train_samples_per_known_class": 0,
                    "max_test_samples_per_known_class": 0,
                    "pool": "A",
                    "pool_version": "1",
                }]
            if dataset == "imagenet" and not resolved_known_entries:
                meta = IMAGENET_PRESETS["preset:imagenet_v1000"]
                resolved_known_entries = [{
                    "known_classes": meta["known"],
                    "max_train_samples_per_known_class": int(meta["max_train_per_class"]),
                    "max_test_samples_per_known_class": int(meta["max_test_per_class"]),
                    "pool": meta["pool"],
                    "pool_version": meta["version"],
                }]
            for known_entry in resolved_known_entries:
                known_classes = known_entry["known_classes"]
                for method in method_list:
                    for neg_integration in neg_integration_list:
                        for contrastive_lambda in contrastive_lambda_list:
                            for contrastive_margin in contrastive_margin_list:
                                for epochs in epochs_classifier_list:
                                    for hp_cfg in hp_configs:
                                        for grid_size in grid_size_list:
                                            cfg = {
                                                "init_seed": init_seed,
                                                "dataset": dataset,
                                                "known_classes": known_classes,
                                                "method": method,
                                                "batch_size": hp_cfg["batch_size"],
                                                "cd_lr": hp_cfg["cd_lr"],
                                                "weight_decay": hp_cfg["weight_decay"],
                                                "dropout": hp_cfg["dropout"],
                                                "label_smoothing": hp_cfg["label_smoothing"],
                                                "sampling_mode": hp_cfg["sampling_mode"],
                                                "use_batchnorm": int(hp_cfg["use_batchnorm"]),
                                                "epochs_classifier": epochs,
                                                "model": hp_cfg["model"],
                                                "optimizer": hp_cfg["optimizer"],
                                                "momentum": hp_cfg["momentum"],
                                                "grid_size": grid_size,
                                                "device": device,
                                                "datadir": datadir,
                                                "save_results": save_results,
                                                "save_classifier": save_classifier,
                                                "result_dir": result_dir,
                                                "save_sample_images": save_sample_images,
                                                "neg_integration": neg_integration,
                                                "contrastive_lambda": contrastive_lambda,
                                                "contrastive_margin": contrastive_margin,
                                                "compute_bls_evt": compute_bls_evt,
                                                "ssl_method": ssl_method,
                                                "ssl_epochs": ssl_epochs,
                                                "ssl_lr": ssl_lr,
                                                "ssl_weight_decay": ssl_weight_decay,
                                                "ssl_temperature": ssl_temperature,
                                                "ssl_mask_ratio": ssl_mask_ratio,
                                                "ssl_mask_block_size": ssl_mask_block_size,
                                                "ssl_freeze_backbone": ssl_freeze_backbone,
                                                "openmix_max_grabcut": int(openmix_max_grabcut),
                                                "max_train_samples_per_known_class": int(known_entry.get("max_train_samples_per_known_class", 0) or 0),
                                                "max_test_samples_per_known_class": int(known_entry.get("max_test_samples_per_known_class", 0) or 0),
                                                "pool": known_entry.get("pool"),
                                                "pool_version": known_entry.get("pool_version"),
                                            }
                                            cfg["num_known_classes"] = len(known_classes.split(","))
                                            configs.append(cfg)
    return configs


def build_randomized_configs(
    method_list,
    dataset_list,
    known_classes_list,
    init_seed_list,
    batchsize_list,
    cd_lr_list,
    weight_decay_list,
    dropout_list,
    label_smoothing_list,
    sampling_mode_list,
    use_batchnorm_list,
    epochs_classifier_list,
    model_list,
    optimizer_list,
    momentum_list,
    grid_size_list,
    device,
    datadir,
    save_results,
    save_classifier,
    result_dir,
    save_sample_images,
    hp_sample_size,
    hp_sample_seed=0,
    neg_integration_list=None,
    contrastive_lambda_list=None,
    contrastive_margin_list=None,
    compute_bls_evt=True,
    ssl_method="none",
    ssl_epochs=10,
    ssl_lr=1e-3,
    ssl_weight_decay=1e-5,
    ssl_temperature=0.2,
    ssl_mask_ratio=0.4,
    ssl_mask_block_size=4,
    ssl_freeze_backbone=False,
    openmix_max_grabcut=32,
):
    """Build configs for HP ablation sweeps using one shared sampled HP pool."""
    hp_pool = sample_balanced_hp_pool(
        model_list=model_list,
        batchsize_list=batchsize_list,
        cd_lr_list=cd_lr_list,
        weight_decay_list=weight_decay_list,
        dropout_list=dropout_list,
        label_smoothing_list=label_smoothing_list,
        sampling_mode_list=sampling_mode_list,
        use_batchnorm_list=use_batchnorm_list,
        optimizer_list=optimizer_list,
        momentum_list=momentum_list,
        sample_size=hp_sample_size,
        sample_seed=hp_sample_seed,
    )
    return build_configs(
        method_list=method_list,
        dataset_list=dataset_list,
        known_classes_list=known_classes_list,
        init_seed_list=init_seed_list,
        batchsize_list=batchsize_list,
        cd_lr_list=cd_lr_list,
        weight_decay_list=weight_decay_list,
        dropout_list=dropout_list,
        label_smoothing_list=label_smoothing_list,
        sampling_mode_list=sampling_mode_list,
        use_batchnorm_list=use_batchnorm_list,
        epochs_classifier_list=epochs_classifier_list,
        model_list=model_list,
        optimizer_list=optimizer_list,
        momentum_list=momentum_list,
        grid_size_list=grid_size_list,
        device=device,
        datadir=datadir,
        save_results=save_results,
        save_classifier=save_classifier,
        result_dir=result_dir,
        save_sample_images=save_sample_images,
        hp_configs=hp_pool,
        neg_integration_list=neg_integration_list,
        contrastive_lambda_list=contrastive_lambda_list,
        contrastive_margin_list=contrastive_margin_list,
        compute_bls_evt=compute_bls_evt,
        ssl_method=ssl_method,
        ssl_epochs=ssl_epochs,
        ssl_lr=ssl_lr,
        ssl_weight_decay=ssl_weight_decay,
        ssl_temperature=ssl_temperature,
        ssl_mask_ratio=ssl_mask_ratio,
        ssl_mask_block_size=ssl_mask_block_size,
        ssl_freeze_backbone=ssl_freeze_backbone,
        openmix_max_grabcut=openmix_max_grabcut,
    )


def params_to_configs(params):
    """Build full list of experiment configs from a sweep's params dict (from DB/JSON)."""
    if not params:
        return []
    sweep_mode = str(params.get("sweep_mode", "full")).strip().lower()
    workspace = str(params.get("workspace", "main_experiments")).strip().lower()
    if sweep_mode == "explicit":
        ex = params.get("explicit_experiments")
        if isinstance(ex, str):
            try:
                ex = json.loads(ex)
            except (json.JSONDecodeError, TypeError):
                ex = []
        if not isinstance(ex, list):
            return []
        return [dict(c) for c in ex if isinstance(c, dict)]
    # Params use _str keys for list inputs; parse them
    init_seed_list = parse_int_list(params.get("init_seed_list_str", "2"))
    known_classes_list_str = params.get("known_classes_list_str", "5")
    epochs_classifier_list = parse_int_list(params.get("epochs_classifier_list_str", "20"))
    batchsize_list = parse_int_list(params.get("batchsize_list_str", "64"))
    cd_lr_list = parse_float_list(params.get("cd_lr_list_str", "0.001"))
    weight_decay_list = parse_float_list(params.get("weight_decay_list_str", "0.0"))
    dropout_list = parse_float_list(params.get("dropout_list_str", "0.0"))
    label_smoothing_list = parse_float_list(params.get("label_smoothing_list_str", "0.0"))
    sampling_mode_list = parse_str_list(params.get("sampling_mode_list_str", "uniform"))
    if workspace != "hp_ablation":
        sampling_mode_list = ["uniform"]
    use_batchnorm_list = parse_int_list(params.get("use_batchnorm_list_str", "1"))
    model_list = parse_str_list(params.get("model_list_str", "SimpleCNN2"))
    optimizer_list = parse_str_list(params.get("optimizer_list_str", "adamw"))
    momentum_list = parse_float_list(params.get("momentum_list_str", "0.1"))
    grid_size_list = parse_int_list(params.get("grid_size_list_str", "2"))
    neg_integration_list = parse_str_list(params.get("neg_integration_list_str", "kplus1"))
    contrastive_lambda_list = parse_float_list(params.get("contrastive_lambda_list_str", "0.2"))
    contrastive_margin_list = parse_float_list(params.get("contrastive_margin_list_str", "0.0"))
    compute_bls_evt = bool(params.get("compute_bls_evt", True))
    ssl_method = str(params.get("ssl_method", "none"))
    ssl_epochs = int(params.get("ssl_epochs", 10))
    ssl_lr = float(params.get("ssl_lr", 1e-3))
    ssl_weight_decay = float(params.get("ssl_weight_decay", 1e-5))
    ssl_temperature = float(params.get("ssl_temperature", 0.2))
    ssl_mask_ratio = float(params.get("ssl_mask_ratio", 0.4))
    ssl_mask_block_size = int(params.get("ssl_mask_block_size", 4))
    ssl_freeze_backbone = bool(params.get("ssl_freeze_backbone", False))
    openmix_max_grabcut = int(params.get("openmix_max_grabcut", 32))
    save_results = params.get("save_results", True)
    save_classifier = params.get("save_classifier", True) if save_results else False
    hp_sample_size = int(params.get("hp_sample_size", 0) or 0)
    hp_sample_seed = int(params.get("hp_sample_seed", 0) or 0)
    if sweep_mode == "randomized":
        return build_randomized_configs(
            method_list=params.get("method_list", ["none"]),
            dataset_list=params.get("dataset_list", ["mnist"]),
            known_classes_list=known_classes_list_str,
            init_seed_list=init_seed_list,
            batchsize_list=batchsize_list,
            cd_lr_list=cd_lr_list,
            weight_decay_list=weight_decay_list,
            dropout_list=dropout_list,
            label_smoothing_list=label_smoothing_list,
            sampling_mode_list=sampling_mode_list,
            use_batchnorm_list=use_batchnorm_list,
            epochs_classifier_list=epochs_classifier_list,
            model_list=model_list,
            optimizer_list=optimizer_list,
            momentum_list=momentum_list,
            grid_size_list=grid_size_list,
            device=params.get("device", "cuda:0"),
            datadir=params.get("datadir", "data"),
            save_results=save_results,
            save_classifier=save_classifier,
            result_dir=params.get("result_dir", "results/main_experiments/large"),
            save_sample_images=params.get("save_sample_images", False),
            hp_sample_size=hp_sample_size,
            hp_sample_seed=hp_sample_seed,
            neg_integration_list=neg_integration_list,
            contrastive_lambda_list=contrastive_lambda_list,
            contrastive_margin_list=contrastive_margin_list,
            compute_bls_evt=compute_bls_evt,
            ssl_method=ssl_method,
            ssl_epochs=ssl_epochs,
            ssl_lr=ssl_lr,
            ssl_weight_decay=ssl_weight_decay,
            ssl_temperature=ssl_temperature,
            ssl_mask_ratio=ssl_mask_ratio,
            ssl_mask_block_size=ssl_mask_block_size,
            ssl_freeze_backbone=ssl_freeze_backbone,
            openmix_max_grabcut=openmix_max_grabcut,
        )
    return build_configs(
        method_list=params.get("method_list", ["none"]),
        dataset_list=params.get("dataset_list", ["mnist"]),
        known_classes_list=known_classes_list_str,
        init_seed_list=init_seed_list,
        batchsize_list=batchsize_list,
        cd_lr_list=cd_lr_list,
        weight_decay_list=weight_decay_list,
        dropout_list=dropout_list,
        label_smoothing_list=label_smoothing_list,
        sampling_mode_list=sampling_mode_list,
        use_batchnorm_list=use_batchnorm_list,
        epochs_classifier_list=epochs_classifier_list,
        model_list=model_list,
        optimizer_list=optimizer_list,
        momentum_list=momentum_list,
        grid_size_list=grid_size_list,
        device=params.get("device", "cuda:0"),
        datadir=params.get("datadir", "data"),
        save_results=save_results,
        save_classifier=save_classifier,
        result_dir=params.get("result_dir", "results/main_experiments/large"),
        save_sample_images=params.get("save_sample_images", False),
        neg_integration_list=neg_integration_list,
        contrastive_lambda_list=contrastive_lambda_list,
        contrastive_margin_list=contrastive_margin_list,
        compute_bls_evt=compute_bls_evt,
        ssl_method=ssl_method,
        ssl_epochs=ssl_epochs,
        ssl_lr=ssl_lr,
        ssl_weight_decay=ssl_weight_decay,
        ssl_temperature=ssl_temperature,
        ssl_mask_ratio=ssl_mask_ratio,
        ssl_mask_block_size=ssl_mask_block_size,
        ssl_freeze_backbone=ssl_freeze_backbone,
        openmix_max_grabcut=openmix_max_grabcut,
    )

