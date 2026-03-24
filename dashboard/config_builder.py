"""
Shared config builder: derive experiment list from sweep params (single source of truth).
Used by dashboard and runner so we don't store duplicated experiment configs.
"""
import json
import random
from collections import defaultdict

from experiments.known_layouts import resolve_known_classes_value


def parse_known_classes_list(known_classes_list_str):
    items = [x.strip() for x in str(known_classes_list_str).replace(",", " ").split() if x.strip()]
    return items


def parse_int_list(s):
    return [int(x.strip()) for x in str(s).replace(",", " ").split() if x.strip()]


def parse_float_list(s):
    return [float(x.strip()) for x in str(s).replace(",", " ").split() if x.strip()]


def parse_str_list(s):
    return [x.strip() for x in str(s).replace(",", " ").split() if x.strip()]


def _build_hp_candidates(model_list, batchsize_list, cd_lr_list, optimizer_list, momentum_list):
    """Return the cartesian product for the HP-only part of a sweep."""
    candidates = []
    for model in model_list:
        for batch_size in batchsize_list:
            for cd_lr in cd_lr_list:
                for optimizer in optimizer_list:
                    for momentum in momentum_list:
                        candidates.append({
                            "model": model,
                            "batch_size": batch_size,
                            "cd_lr": cd_lr,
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
    candidates = _build_hp_candidates(model_list, batchsize_list, cd_lr_list, optimizer_list, momentum_list)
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
):
    known_parsed = parse_known_classes_list(known_classes_list)
    configs = []
    neg_integration_list = neg_integration_list or ["kplus1"]
    contrastive_lambda_list = contrastive_lambda_list or [0.2]
    contrastive_margin_list = contrastive_margin_list or [0.0]
    hp_configs = hp_configs or _build_hp_candidates(model_list, batchsize_list, cd_lr_list, optimizer_list, momentum_list)
    for init_seed in init_seed_list:
        for dataset in dataset_list:
            for known_spec in known_parsed:
                known_classes = resolve_known_classes_value(dataset, known_spec)
                if known_classes is None:
                    continue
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
):
    """Build configs for HP ablation sweeps using one shared sampled HP pool."""
    hp_pool = sample_balanced_hp_pool(
        model_list=model_list,
        batchsize_list=batchsize_list,
        cd_lr_list=cd_lr_list,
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
    )


def params_to_configs(params):
    """Build full list of experiment configs from a sweep's params dict (from DB/JSON)."""
    if not params:
        return []
    # Params use _str keys for list inputs; parse them
    init_seed_list = parse_int_list(params.get("init_seed_list_str", "2"))
    known_classes_list_str = params.get("known_classes_list_str", "5")
    epochs_classifier_list = parse_int_list(params.get("epochs_classifier_list_str", "20"))
    batchsize_list = parse_int_list(params.get("batchsize_list_str", "64"))
    cd_lr_list = parse_float_list(params.get("cd_lr_list_str", "0.001"))
    model_list = parse_str_list(params.get("model_list_str", "SimpleCNN2"))
    optimizer_list = parse_str_list(params.get("optimizer_list_str", "adam"))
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
    save_results = params.get("save_results", True)
    save_classifier = params.get("save_classifier", True) if save_results else False
    sweep_mode = str(params.get("sweep_mode", "full")).strip().lower()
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
            epochs_classifier_list=epochs_classifier_list,
            model_list=model_list,
            optimizer_list=optimizer_list,
            momentum_list=momentum_list,
            grid_size_list=grid_size_list,
            device=params.get("device", "cuda:0"),
            datadir=params.get("datadir", "data"),
            save_results=save_results,
            save_classifier=save_classifier,
            result_dir=params.get("result_dir", "results/main_experiments"),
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
        )
    return build_configs(
        method_list=params.get("method_list", ["none"]),
        dataset_list=params.get("dataset_list", ["mnist"]),
        known_classes_list=known_classes_list_str,
        init_seed_list=init_seed_list,
        batchsize_list=batchsize_list,
        cd_lr_list=cd_lr_list,
        epochs_classifier_list=epochs_classifier_list,
        model_list=model_list,
        optimizer_list=optimizer_list,
        momentum_list=momentum_list,
        grid_size_list=grid_size_list,
        device=params.get("device", "cuda:0"),
        datadir=params.get("datadir", "data"),
        save_results=save_results,
        save_classifier=save_classifier,
        result_dir=params.get("result_dir", "results/main_experiments"),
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
    )
