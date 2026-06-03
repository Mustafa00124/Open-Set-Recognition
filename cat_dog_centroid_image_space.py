"""Compute CIFAR-10 cat/dog/ship centroid differences.

The script builds raw-pixel centroids:
  * cat centroid: mean RGB image over all selected CIFAR-10 cat samples
  * dog centroid: mean RGB image over all selected CIFAR-10 dog samples
  * ship centroid: mean RGB image over all selected CIFAR-10 ship samples

It then measures every selected cat, dog, and ship image against all centroids in
both raw image space and DINOv2 embedding space, and writes rankings, spread
metrics, percent differences, and aggregate summaries to an Excel workbook.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.datasets import CIFAR10


CIFAR10_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CIFAR10_NAMES)}
DEFAULT_CLASSES = ("cat", "dog", "ship")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure selected CIFAR-10 samples against selected raw-pixel class centroids."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing CIFAR-10 files. Default: ./data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cat_dog_centroid_image_space.xlsx"),
        help="Excel workbook path. Default: ./cat_dog_centroid_image_space.xlsx",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        choices=CIFAR10_NAMES,
        default=DEFAULT_CLASSES,
        help="CIFAR-10 classes to include. Default: cat dog ship",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "test"),
        default=("train", "test"),
        help="CIFAR-10 splits to include in the centroids and comparisons.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download CIFAR-10 if it is not already present.",
    )
    parser.add_argument(
        "--skip-dino",
        action="store_true",
        help="Only compute raw image-space metrics.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device for DINOv2. Default: cuda:0 if available, otherwise cpu.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for DINOv2 embedding extraction. Default: 64",
    )
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path("cat_dog_ship_dinov2_embeddings.npz"),
        help="NPZ cache for DINOv2 embeddings. Default: ./cat_dog_ship_dinov2_embeddings.npz",
    )
    parser.add_argument(
        "--recompute-embeddings",
        action="store_true",
        help="Ignore any existing DINOv2 embedding cache and recompute embeddings.",
    )
    return parser.parse_args()


def load_class_images(data_dir: Path, splits: list[str], class_name: str, download: bool) -> tuple[np.ndarray, list[dict]]:
    class_idx = CLASS_TO_INDEX[class_name]
    arrays: list[np.ndarray] = []
    rows: list[dict] = []

    for split in splits:
        dataset = CIFAR10(root=str(data_dir), train=(split == "train"), download=download)
        targets = np.asarray(dataset.targets)
        positions = np.flatnonzero(targets == class_idx)
        data = dataset.data[positions].astype(np.float32) / 255.0
        arrays.append(data)
        for local_pos, dataset_index in enumerate(positions.tolist()):
            rows.append(
                {
                    "sample_id": f"{split}_{class_name}_{local_pos:05d}",
                    "split": split,
                    "dataset_index": int(dataset_index),
                    "sample_class": class_name,
                    "sample_class_index": int(class_idx),
                }
            )

    if not arrays:
        raise RuntimeError(f"No arrays loaded for class {class_name!r}.")
    images = np.concatenate(arrays, axis=0)
    if images.shape[0] != len(rows):
        raise RuntimeError(f"Loaded image/metadata mismatch for class {class_name!r}.")
    return images, rows


def metric_rows(images: np.ndarray, metadata: list[dict], centroid: np.ndarray, centroid_class: str) -> list[dict]:
    diff = images - centroid[None, :, :, :]
    abs_diff = np.abs(diff)
    flat = diff.reshape(diff.shape[0], -1)
    centroid_flat = centroid.reshape(-1)
    per_sample_mae = abs_diff.mean(axis=(1, 2, 3))
    per_sample_rmse = np.sqrt((diff * diff).mean(axis=(1, 2, 3)))
    per_sample_l2 = np.linalg.norm(flat, axis=1)
    per_sample_max_abs = abs_diff.max(axis=(1, 2, 3))
    centroid_norm = max(float(np.linalg.norm(centroid_flat)), 1e-12)
    flat_norm = np.linalg.norm(flat, axis=1)
    cosine = np.sum(flat * centroid_flat[None, :], axis=1) / np.maximum(flat_norm * centroid_norm, 1e-12)
    cosine = np.clip(cosine, -1.0, 1.0)
    angular = np.arccos(cosine)

    rows: list[dict] = []
    for idx, base in enumerate(metadata):
        row = dict(base)
        row.update(
            {
                "centroid_class": centroid_class,
                "mae_pixel_diff": float(per_sample_mae[idx]),
                "rmse_pixel_diff": float(per_sample_rmse[idx]),
                "l2_pixel_diff": float(per_sample_l2[idx]),
                "max_abs_pixel_diff": float(per_sample_max_abs[idx]),
                "angular_pixel_diff_radians": float(angular[idx]),
                "cosine_similarity_to_centroid": float(cosine[idx]),
            }
        )
        rows.append(row)
    return rows


def summarize(per_sample: pd.DataFrame) -> pd.DataFrame:
    grouped = per_sample.groupby(["centroid_class", "sample_class"], sort=True)
    return grouped.agg(
        sample_count=("mae_pixel_diff", "size"),
        avg_mae_pixel_diff=("mae_pixel_diff", "mean"),
        std_mae_pixel_diff=("mae_pixel_diff", "std"),
        min_mae_pixel_diff=("mae_pixel_diff", "min"),
        max_mae_pixel_diff=("mae_pixel_diff", "max"),
        avg_rmse_pixel_diff=("rmse_pixel_diff", "mean"),
        avg_l2_pixel_diff=("l2_pixel_diff", "mean"),
        avg_max_abs_pixel_diff=("max_abs_pixel_diff", "mean"),
        avg_angular_pixel_diff_radians=("angular_pixel_diff_radians", "mean"),
        std_angular_pixel_diff_radians=("angular_pixel_diff_radians", "std"),
        min_angular_pixel_diff_radians=("angular_pixel_diff_radians", "min"),
        max_angular_pixel_diff_radians=("angular_pixel_diff_radians", "max"),
        avg_cosine_similarity_to_centroid=("cosine_similarity_to_centroid", "mean"),
    ).reset_index()


def add_rank_and_closeness(summary: pd.DataFrame, metric_col: str, out_col_prefix: str) -> pd.DataFrame:
    ranked = summary.copy()
    ranked[f"{out_col_prefix}_rank_within_centroid"] = (
        ranked.groupby("centroid_class")[metric_col].rank(method="min", ascending=True).astype(int)
    )
    own = ranked.loc[
        ranked["centroid_class"] == ranked["sample_class"],
        ["centroid_class", metric_col],
    ].rename(columns={metric_col: f"{out_col_prefix}_own_class_avg"})
    ranked = ranked.merge(own, on="centroid_class", how="left")
    own_col = f"{out_col_prefix}_own_class_avg"
    ranked[f"{out_col_prefix}_pct_farther_than_own_class"] = np.where(
        ranked[own_col] > 0,
        ((ranked[metric_col] - ranked[own_col]) / ranked[own_col]) * 100.0,
        0.0,
    )
    ranked[f"{out_col_prefix}_own_class_closeness_advantage_pct"] = np.where(
        ranked[metric_col] > 0,
        ((ranked[metric_col] - ranked[own_col]) / ranked[metric_col]) * 100.0,
        0.0,
    )
    return ranked


def make_centroid_distance_rows(centroids: dict[str, np.ndarray], class_names: list[str], metric_space: str) -> pd.DataFrame:
    rows: list[dict] = []
    for left_pos, class_a in enumerate(class_names):
        for class_b in class_names[left_pos + 1 :]:
            diff = centroids[class_a] - centroids[class_b]
            row = {
                "metric_space": metric_space,
                "class_a": class_a,
                "class_b": class_b,
                "euclidean_diff": float(np.linalg.norm(diff.reshape(-1))),
            }
            if metric_space == "image":
                denom = max(float(np.linalg.norm(centroids[class_a]) * np.linalg.norm(centroids[class_b])), 1e-12)
                cos = float(np.sum(centroids[class_a] * centroids[class_b]) / denom)
                row.update(
                    {
                        "mae_diff": float(np.abs(diff).mean()),
                        "rmse_diff": float(np.sqrt((diff * diff).mean())),
                        "cosine_similarity": float(np.clip(cos, -1.0, 1.0)),
                        "angular_diff_radians": float(np.arccos(np.clip(cos, -1.0, 1.0))),
                    }
                )
            else:
                denom = max(float(np.linalg.norm(centroids[class_a]) * np.linalg.norm(centroids[class_b])), 1e-12)
                cos = float(np.sum(centroids[class_a] * centroids[class_b]) / denom)
                row.update(
                    {
                        "cosine_similarity": float(np.clip(cos, -1.0, 1.0)),
                        "angular_diff_radians": float(np.arccos(np.clip(cos, -1.0, 1.0))),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def load_dino_backend(device: str | None) -> dict:
    import timm

    model_name = "vit_base_patch14_dinov2.lvd142m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    use_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(use_device)
    model.eval()
    return {
        "model_name": model_name,
        "model": model,
        "transform": transform,
        "device": use_device,
    }


def encode_with_dino(
    images_by_class: dict[str, np.ndarray],
    class_names: list[str],
    backend: dict,
    batch_size: int,
) -> dict[str, np.ndarray]:
    model = backend["model"]
    transform = backend["transform"]
    device = backend["device"]
    batch_size = max(1, int(batch_size))
    out: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for class_name in class_names:
            arr = images_by_class[class_name]
            chunks = []
            print(f"Encoding {class_name} with DINOv2 ({arr.shape[0]} images)...")
            for start in range(0, int(arr.shape[0]), batch_size):
                batch_arr = arr[start : start + batch_size]
                batch = torch.stack(
                    [transform(Image.fromarray((img * 255.0).astype(np.uint8)).convert("RGB")) for img in batch_arr],
                    dim=0,
                )
                emb = model(batch.to(device))
                chunks.append(emb.detach().cpu().numpy().astype(np.float32))
            out[class_name] = np.concatenate(chunks, axis=0)
    return out


def embedding_cache_matches(cache_path: Path, class_names: list[str], splits: list[str], model_name: str) -> bool:
    if not cache_path.exists():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            cached_classes = str(cache["classes"].tolist()).split(",")
            cached_splits = str(cache["splits"].tolist()).split(",")
            cached_model = str(cache["model_name"].tolist())
            return cached_classes == class_names and cached_splits == splits and cached_model == model_name
    except Exception:
        return False


def load_embedding_cache(cache_path: Path, class_names: list[str]) -> dict[str, np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as cache:
        return {class_name: cache[f"embeddings_{class_name}"].astype(np.float32) for class_name in class_names}


def save_embedding_cache(
    cache_path: Path,
    embeddings_by_class: dict[str, np.ndarray],
    class_names: list[str],
    splits: list[str],
    model_name: str,
) -> None:
    payload = {
        "classes": np.asarray(",".join(class_names)),
        "splits": np.asarray(",".join(splits)),
        "model_name": np.asarray(model_name),
    }
    for class_name in class_names:
        payload[f"embeddings_{class_name}"] = embeddings_by_class[class_name].astype(np.float32)
    np.savez_compressed(cache_path, **payload)


def embedding_metric_rows(
    embeddings: np.ndarray,
    metadata: list[dict],
    centroid: np.ndarray,
    centroid_class: str,
) -> list[dict]:
    diff = embeddings - centroid[None, :]
    euclidean = np.linalg.norm(diff, axis=1)
    emb_norm = np.linalg.norm(embeddings, axis=1)
    centroid_norm = max(float(np.linalg.norm(centroid)), 1e-12)
    cos = np.sum(embeddings * centroid[None, :], axis=1) / np.maximum(emb_norm * centroid_norm, 1e-12)
    cos = np.clip(cos, -1.0, 1.0)
    angular = np.arccos(cos)

    rows: list[dict] = []
    for idx, base in enumerate(metadata):
        row = dict(base)
        row.update(
            {
                "centroid_class": centroid_class,
                "euclidean_embedding_diff": float(euclidean[idx]),
                "angular_embedding_diff_radians": float(angular[idx]),
                "cosine_similarity_to_centroid": float(cos[idx]),
            }
        )
        rows.append(row)
    return rows


def summarize_embeddings(per_sample: pd.DataFrame) -> pd.DataFrame:
    grouped = per_sample.groupby(["centroid_class", "sample_class"], sort=True)
    return grouped.agg(
        sample_count=("euclidean_embedding_diff", "size"),
        avg_euclidean_embedding_diff=("euclidean_embedding_diff", "mean"),
        std_euclidean_embedding_diff=("euclidean_embedding_diff", "std"),
        min_euclidean_embedding_diff=("euclidean_embedding_diff", "min"),
        max_euclidean_embedding_diff=("euclidean_embedding_diff", "max"),
        avg_angular_embedding_diff_radians=("angular_embedding_diff_radians", "mean"),
        std_angular_embedding_diff_radians=("angular_embedding_diff_radians", "std"),
        min_angular_embedding_diff_radians=("angular_embedding_diff_radians", "min"),
        max_angular_embedding_diff_radians=("angular_embedding_diff_radians", "max"),
        avg_cosine_similarity_to_centroid=("cosine_similarity_to_centroid", "mean"),
        std_cosine_similarity_to_centroid=("cosine_similarity_to_centroid", "std"),
    ).reset_index()


def build_comparison_summary(image_summary: pd.DataFrame, embedding_summary: pd.DataFrame | None) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    img = add_rank_and_closeness(image_summary, "avg_mae_pixel_diff", "image_mae")
    rows.append(
        img.assign(
            metric_space="image",
            primary_metric="avg_mae_pixel_diff",
            primary_value=img["avg_mae_pixel_diff"],
            rank_within_centroid=img["image_mae_rank_within_centroid"],
            pct_farther_than_own_class=img["image_mae_pct_farther_than_own_class"],
            own_class_closeness_advantage_pct=img["image_mae_own_class_closeness_advantage_pct"],
        )[
            [
                "metric_space",
                "primary_metric",
                "centroid_class",
                "sample_class",
                "sample_count",
                "primary_value",
                "rank_within_centroid",
                "pct_farther_than_own_class",
                "own_class_closeness_advantage_pct",
            ]
        ]
    )
    img_ang = add_rank_and_closeness(image_summary, "avg_angular_pixel_diff_radians", "image_angular")
    rows.append(
        img_ang.assign(
            metric_space="image",
            primary_metric="avg_angular_pixel_diff_radians",
            primary_value=img_ang["avg_angular_pixel_diff_radians"],
            rank_within_centroid=img_ang["image_angular_rank_within_centroid"],
            pct_farther_than_own_class=img_ang["image_angular_pct_farther_than_own_class"],
            own_class_closeness_advantage_pct=img_ang["image_angular_own_class_closeness_advantage_pct"],
        )[
            [
                "metric_space",
                "primary_metric",
                "centroid_class",
                "sample_class",
                "sample_count",
                "primary_value",
                "rank_within_centroid",
                "pct_farther_than_own_class",
                "own_class_closeness_advantage_pct",
            ]
        ]
    )
    if embedding_summary is not None:
        emb_euc = add_rank_and_closeness(
            embedding_summary,
            "avg_euclidean_embedding_diff",
            "embedding_euclidean",
        )
        rows.append(
            emb_euc.assign(
                metric_space="embedding",
                primary_metric="avg_euclidean_embedding_diff",
                primary_value=emb_euc["avg_euclidean_embedding_diff"],
                rank_within_centroid=emb_euc["embedding_euclidean_rank_within_centroid"],
                pct_farther_than_own_class=emb_euc["embedding_euclidean_pct_farther_than_own_class"],
                own_class_closeness_advantage_pct=emb_euc["embedding_euclidean_own_class_closeness_advantage_pct"],
            )[
                [
                    "metric_space",
                    "primary_metric",
                    "centroid_class",
                    "sample_class",
                    "sample_count",
                    "primary_value",
                    "rank_within_centroid",
                    "pct_farther_than_own_class",
                    "own_class_closeness_advantage_pct",
                ]
            ]
        )
        emb_ang = add_rank_and_closeness(
            embedding_summary,
            "avg_angular_embedding_diff_radians",
            "embedding_angular",
        )
        rows.append(
            emb_ang.assign(
                metric_space="embedding",
                primary_metric="avg_angular_embedding_diff_radians",
                primary_value=emb_ang["avg_angular_embedding_diff_radians"],
                rank_within_centroid=emb_ang["embedding_angular_rank_within_centroid"],
                pct_farther_than_own_class=emb_ang["embedding_angular_pct_farther_than_own_class"],
                own_class_closeness_advantage_pct=emb_ang["embedding_angular_own_class_closeness_advantage_pct"],
            )[
                [
                    "metric_space",
                    "primary_metric",
                    "centroid_class",
                    "sample_class",
                    "sample_count",
                    "primary_value",
                    "rank_within_centroid",
                    "pct_farther_than_own_class",
                    "own_class_closeness_advantage_pct",
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True)


def build_class_spread(image_summary: pd.DataFrame, embedding_summary: pd.DataFrame | None) -> pd.DataFrame:
    image_own = image_summary[image_summary["centroid_class"] == image_summary["sample_class"]].copy()
    rows = []
    rows.append(
        image_own.assign(
            metric_space="image",
            class_name=image_own["sample_class"],
            spread_metric="distance_to_own_centroid",
            avg_spread=image_own["avg_mae_pixel_diff"],
            std_spread=image_own["std_mae_pixel_diff"],
            min_spread=image_own["min_mae_pixel_diff"],
            max_spread=image_own["max_mae_pixel_diff"],
            coefficient_of_variation=image_own["std_mae_pixel_diff"] / image_own["avg_mae_pixel_diff"].replace(0, np.nan),
        )[
            [
                "metric_space",
                "class_name",
                "sample_count",
                "spread_metric",
                "avg_spread",
                "std_spread",
                "min_spread",
                "max_spread",
                "coefficient_of_variation",
            ]
        ]
    )
    rows.append(
        image_own.assign(
            metric_space="image_angular",
            class_name=image_own["sample_class"],
            spread_metric="angular_distance_to_own_centroid",
            avg_spread=image_own["avg_angular_pixel_diff_radians"],
            std_spread=image_own["std_angular_pixel_diff_radians"],
            min_spread=image_own["min_angular_pixel_diff_radians"],
            max_spread=image_own["max_angular_pixel_diff_radians"],
            coefficient_of_variation=image_own["std_angular_pixel_diff_radians"]
            / image_own["avg_angular_pixel_diff_radians"].replace(0, np.nan),
        )[
            [
                "metric_space",
                "class_name",
                "sample_count",
                "spread_metric",
                "avg_spread",
                "std_spread",
                "min_spread",
                "max_spread",
                "coefficient_of_variation",
            ]
        ]
    )
    if embedding_summary is not None:
        emb_own = embedding_summary[embedding_summary["centroid_class"] == embedding_summary["sample_class"]].copy()
        rows.append(
            emb_own.assign(
                metric_space="embedding_euclidean",
                class_name=emb_own["sample_class"],
                spread_metric="distance_to_own_centroid",
                avg_spread=emb_own["avg_euclidean_embedding_diff"],
                std_spread=emb_own["std_euclidean_embedding_diff"],
                min_spread=emb_own["min_euclidean_embedding_diff"],
                max_spread=emb_own["max_euclidean_embedding_diff"],
                coefficient_of_variation=emb_own["std_euclidean_embedding_diff"]
                / emb_own["avg_euclidean_embedding_diff"].replace(0, np.nan),
            )[
                [
                    "metric_space",
                    "class_name",
                    "sample_count",
                    "spread_metric",
                    "avg_spread",
                    "std_spread",
                    "min_spread",
                    "max_spread",
                    "coefficient_of_variation",
                ]
            ]
        )
        if "std_angular_embedding_diff_radians" in emb_own.columns:
            rows.append(
                emb_own.assign(
                    metric_space="embedding_angular",
                    class_name=emb_own["sample_class"],
                    spread_metric="angular_distance_to_own_centroid",
                    avg_spread=emb_own["avg_angular_embedding_diff_radians"],
                    std_spread=emb_own["std_angular_embedding_diff_radians"],
                    min_spread=emb_own["min_angular_embedding_diff_radians"],
                    max_spread=emb_own["max_angular_embedding_diff_radians"],
                    coefficient_of_variation=emb_own["std_angular_embedding_diff_radians"]
                    / emb_own["avg_angular_embedding_diff_radians"].replace(0, np.nan),
                )[
                    [
                        "metric_space",
                        "class_name",
                        "sample_count",
                        "spread_metric",
                        "avg_spread",
                        "std_spread",
                        "min_spread",
                        "max_spread",
                        "coefficient_of_variation",
                    ]
                ]
            )
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["metric_space", "avg_spread"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_path = args.output.resolve()
    splits = list(args.splits)
    class_names = list(dict.fromkeys(args.classes))

    images_by_class: dict[str, np.ndarray] = {}
    metadata_by_class: dict[str, list[dict]] = {}
    centroids: dict[str, np.ndarray] = {}
    for class_name in class_names:
        images, metadata = load_class_images(data_dir, splits, class_name, args.download)
        images_by_class[class_name] = images
        metadata_by_class[class_name] = metadata
        centroids[class_name] = images.mean(axis=0)

    per_sample_rows: list[dict] = []
    for centroid_class, centroid in centroids.items():
        for sample_class in class_names:
            per_sample_rows.extend(
                metric_rows(
                    images_by_class[sample_class],
                    metadata_by_class[sample_class],
                    centroid,
                    centroid_class,
                )
            )
    per_sample = pd.DataFrame(per_sample_rows)
    summary = summarize(per_sample)

    image_ranking = add_rank_and_closeness(summary, "avg_mae_pixel_diff", "image_mae")
    image_ranking = add_rank_and_closeness(image_ranking, "avg_angular_pixel_diff_radians", "image_angular")
    centroid_distance = make_centroid_distance_rows(centroids, class_names, "image")

    embedding_per_sample = None
    embedding_summary = None
    embedding_ranking = None
    embedding_centroid_distance = None
    dino_backend = None
    embedding_dim = ""
    if not args.skip_dino:
        print("Loading DINOv2 backend...")
        dino_backend = load_dino_backend(args.device)
        embedding_cache_path = args.embedding_cache.resolve()
        if not args.recompute_embeddings and embedding_cache_matches(
            embedding_cache_path,
            class_names,
            splits,
            dino_backend["model_name"],
        ):
            print(f"Loading cached DINOv2 embeddings: {embedding_cache_path}")
            embeddings_by_class = load_embedding_cache(embedding_cache_path, class_names)
        else:
            embeddings_by_class = encode_with_dino(images_by_class, class_names, dino_backend, args.batch_size)
            save_embedding_cache(
                embedding_cache_path,
                embeddings_by_class,
                class_names,
                splits,
                dino_backend["model_name"],
            )
            print(f"Saved DINOv2 embedding cache: {embedding_cache_path}")
        embedding_dim = int(next(iter(embeddings_by_class.values())).shape[1])
        embedding_centroids = {
            class_name: embeddings_by_class[class_name].mean(axis=0)
            for class_name in class_names
        }
        embedding_rows: list[dict] = []
        for centroid_class, centroid in embedding_centroids.items():
            for sample_class in class_names:
                embedding_rows.extend(
                    embedding_metric_rows(
                        embeddings_by_class[sample_class],
                        metadata_by_class[sample_class],
                        centroid,
                        centroid_class,
                    )
                )
        embedding_per_sample = pd.DataFrame(embedding_rows)
        embedding_summary = summarize_embeddings(embedding_per_sample)
        embedding_ranking = add_rank_and_closeness(
            embedding_summary,
            "avg_euclidean_embedding_diff",
            "embedding_euclidean",
        )
        embedding_ranking = add_rank_and_closeness(
            embedding_ranking,
            "avg_angular_embedding_diff_radians",
            "embedding_angular",
        )
        embedding_centroid_distance = make_centroid_distance_rows(embedding_centroids, class_names, "embedding")

    comparison_summary = build_comparison_summary(summary, embedding_summary)
    class_spread = build_class_spread(summary, embedding_summary)
    metadata = pd.DataFrame(
        (
            [
            {"key": "dataset", "value": "CIFAR-10"},
            {"key": "data_dir", "value": str(data_dir)},
            {"key": "splits", "value": ", ".join(splits)},
            {"key": "classes", "value": ", ".join(class_names)},
            {"key": "pixel_scale", "value": "RGB pixels normalized to [0, 1]"},
            {"key": "dino_enabled", "value": str(not args.skip_dino)},
            {"key": "dino_model", "value": "" if dino_backend is None else dino_backend["model_name"]},
            {"key": "dino_device", "value": "" if dino_backend is None else dino_backend["device"]},
            {"key": "dino_embedding_dim", "value": embedding_dim},
            {"key": "dino_embedding_cache", "value": "" if args.skip_dino else str(args.embedding_cache.resolve())},
            {"key": "image_shape", "value": str(tuple(next(iter(images_by_class.values())).shape[1:]))},
            {"key": "image_primary_average_difference", "value": "avg_mae_pixel_diff"},
            {"key": "image_angular_average_difference", "value": "avg_angular_pixel_diff_radians"},
            {"key": "embedding_primary_average_difference", "value": "avg_euclidean_embedding_diff"},
            ]
            + [
                {"key": f"{class_name}_samples", "value": int(images_by_class[class_name].shape[0])}
                for class_name in class_names
            ]
        )
    )

    centroid_sheet_frames: dict[str, pd.DataFrame] = {}
    for centroid_class in class_names:
        parts = []
        image_part = comparison_summary[
            (comparison_summary["metric_space"] == "image")
            & (comparison_summary["centroid_class"] == centroid_class)
        ].copy()
        parts.append(image_part)
        embedding_part = comparison_summary[
            (comparison_summary["metric_space"] == "embedding")
            & (comparison_summary["centroid_class"] == centroid_class)
        ].copy()
        if not embedding_part.empty:
            parts.append(embedding_part)
        centroid_sheet_frames[centroid_class] = pd.concat(parts, ignore_index=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        comparison_summary.to_excel(writer, sheet_name="comparison_summary", index=False)
        class_spread.to_excel(writer, sheet_name="class_spread", index=False)
        summary.to_excel(writer, sheet_name="image_summary", index=False)
        image_ranking.to_excel(writer, sheet_name="image_ranking", index=False)
        centroid_distance.to_excel(writer, sheet_name="centroid_dist_image", index=False)
        if embedding_summary is not None and embedding_per_sample is not None:
            embedding_summary.to_excel(writer, sheet_name="embedding_summary", index=False)
            embedding_ranking.to_excel(writer, sheet_name="embedding_ranking", index=False)
            embedding_centroid_distance.to_excel(writer, sheet_name="centroid_dist_embedding", index=False)
        for centroid_class, frame in centroid_sheet_frames.items():
            frame.to_excel(writer, sheet_name=f"{centroid_class}_centroid"[:31], index=False)
        metadata.to_excel(writer, sheet_name="metadata", index=False)

    print(f"Wrote Excel workbook: {output_path}")
    sample_summary = " | ".join(
        f"{class_name.title()} samples: {images_by_class[class_name].shape[0]}" for class_name in class_names
    )
    print(f"{sample_summary} | Splits: {', '.join(splits)}")
    print("\nAverage per-sample differences (MAE over normalized RGB pixels):")
    for row in summary.sort_values(["centroid_class", "sample_class"]).to_dict("records"):
        print(
            f"  {row['sample_class']} samples vs {row['centroid_class']} centroid: "
            f"avg={row['avg_mae_pixel_diff']:.6f}, std={row['std_mae_pixel_diff']:.6f}, "
            f"min={row['min_mae_pixel_diff']:.6f}, max={row['max_mae_pixel_diff']:.6f}"
        )
    print("\nCentroid-to-centroid differences:")
    for row in centroid_distance.to_dict("records"):
        print(
            f"  {row['class_a']} centroid vs {row['class_b']} centroid: "
            f"MAE={row['mae_diff']:.6f}, RMSE={row['rmse_diff']:.6f}, L2={row['euclidean_diff']:.6f}"
        )
    if embedding_summary is not None:
        print("\nDINOv2 embedding average per-sample differences (Euclidean distance):")
        for row in embedding_summary.sort_values(["centroid_class", "sample_class"]).to_dict("records"):
            print(
                f"  {row['sample_class']} samples vs {row['centroid_class']} centroid: "
                f"avg={row['avg_euclidean_embedding_diff']:.6f}, "
                f"angular={row['avg_angular_embedding_diff_radians']:.6f}"
            )
        print("\nDINOv2 centroid-to-centroid differences:")
        for row in embedding_centroid_distance.to_dict("records"):
            print(
                f"  {row['class_a']} centroid vs {row['class_b']} centroid: "
                f"Euclidean={row['euclidean_diff']:.6f}, "
                f"Angular={row['angular_diff_radians']:.6f}, Cosine={row['cosine_similarity']:.6f}"
            )


if __name__ == "__main__":
    main()
