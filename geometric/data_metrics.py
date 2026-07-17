"""Data and input-embedding geometry metrics for the dashboard."""
from __future__ import annotations

import json
import hashlib
import random
import sys
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from dataloading.dataloader import ImageNetSubset
from dataloading.imagenet_manifest import imagenet_class_names
from geometric.metric_utils import twonn_intrinsic_dimension

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLASS_SIMILARITY_CACHE_ROOT = PROJECT_ROOT / ".dashboard_cache" / "class_similarity"
LEGACY_GEOMETRY_CLASS_SIMILARITY_CACHE_ROOT = PROJECT_ROOT / "geometry_results" / "diversity" / "class_similarity_cache"

SUPPORTED_DATASETS = ("mnist", "fashion-mnist", "cifar10", "cifar10+cifar100", "imagenet")
SUPPORTED_MODELS = (
    "SimpleCNN",
    "SimpleCNN2",
    "SimpleCNN3",
    "SimpleCNN4",
    "SimpleCNN5",
    "vgg11",
    "vgg13",
    "vgg16",
    "resnet18",
    "resnet34",
    "resnet50",
    "SimpleCNNImageNet",
    "SimpleCNN2ImageNet",
    "SimpleCNN3ImageNet",
    "SimpleCNN4ImageNet",
    "SimpleCNN5ImageNet",
)
SEED_RANK_JSON_PEN = "cifar10_to_cifar100_rankings_penultimate.json"
SEED_RANK_JSON_LOG = "cifar10_to_cifar100_rankings_logit.json"
SEED_RANK_JSON_AVG = "cifar10_to_cifar100_rankings_average.json"
AGG_RANK_JSON_PEN = "aggregate_cifar10_to_cifar100_rankings_penultimate.json"
AGG_RANK_JSON_LOG = "aggregate_cifar10_to_cifar100_rankings_logit.json"
AGG_RANK_JSON_AVG = "aggregate_cifar10_to_cifar100_rankings_average.json"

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
MNIST_DIGIT_NAMES = tuple(str(i) for i in range(10))
EMNIST_LETTER_NAMES = tuple(chr(ord("A") + i) for i in range(26))

METRIC_FILES_SEED = {
    "penultimate": SEED_RANK_JSON_PEN,
    "logit": SEED_RANK_JSON_LOG,
    "average": SEED_RANK_JSON_AVG,
}
METRIC_FILES_AGG = {
    "penultimate": AGG_RANK_JSON_PEN,
    "logit": AGG_RANK_JSON_LOG,
    "average": AGG_RANK_JSON_AVG,
}

def discover_runs(result_root: Path) -> list[dict[str, Any]]:
    """Scan result_root/<dataset>/<model>/ for aggregate and seeds."""
    out = []
    if not result_root.is_dir():
        return out
    for ds in sorted(result_root.iterdir()):
        if not ds.is_dir() or ds.name.startswith("."):
            continue
        for model in sorted(ds.iterdir()):
            if not model.is_dir() or model.name.startswith("."):
                continue
            agg = model / "aggregate"
            seed_dirs = sorted(model.glob("seed_*"), key=lambda p: p.name)
            seeds = []
            for sd in seed_dirs:
                if not sd.is_dir():
                    continue
                try:
                    n = int(sd.name.replace("seed_", ""))
                    seeds.append(n)
                except ValueError:
                    continue
            out.append(
                {
                    "dataset": ds.name,
                    "model": model.name,
                    "path": str(model.resolve()),
                    "has_aggregate": agg.is_dir() and any(agg.glob("*.json")),
                    "seeds": seeds,
                }
            )
    return out


def load_c10_c100_rankings(
    result_root: Path,
    dataset: str,
    model: str,
    *,
    use_aggregate: bool,
    seed: int | None,
    metric: str,
) -> dict[str, Any] | None:
    base = result_root / dataset / model
    if use_aggregate:
        name = METRIC_FILES_AGG.get(metric) or METRIC_FILES_AGG["average"]
        path = base / "aggregate" / name
    else:
        name = METRIC_FILES_SEED.get(metric) or METRIC_FILES_SEED["average"]
        if seed is None:
            return None
        path = base / f"seed_{seed}" / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def top5_rows_from_ranking_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten per_cifar10_class top-5 into table rows."""
    rows = []
    for block in payload.get("per_cifar10_class") or []:
        c10_i = block.get("cifar10_index")
        c10_n = block.get("cifar10_name")
        ranking = block.get("ranking") or []
        top = ranking[:5]
        for j, item in enumerate(top):
            rows.append(
                {
                    "CIFAR-10 idx": c10_i,
                    "CIFAR-10 class": c10_n,
                    "rank": j + 1,
                    "CIFAR-100 idx": item.get("cifar100_index"),
                    "CIFAR-100 name": item.get("cifar100_name"),
                    "similarity": round(float(item.get("similarity", 0.0)), 6),
                }
            )
    return rows


def _try_torchvision_cifar100_names(root: Path) -> list[str]:
    try:
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root=str(root), train=True, download=False)
        return list(getattr(ds, "classes", []) or [])
    except Exception:
        return [f"class_{i}" for i in range(100)]


def get_compare_options_compare_mode() -> tuple[list[str], list[str]]:
    c10 = [f"{i}: {CIFAR10_NAMES[i]}" for i in range(10)]
    root = PROJECT_ROOT / "data"
    c100_names = _try_torchvision_cifar100_names(root)
    c100 = [f"{i}: {c100_names[i]}" if i < len(c100_names) else f"{i}" for i in range(100)]
    return c10, c100


def get_mnist_compare_options() -> tuple[list[str], list[str]]:
    digits = [f"{i}: digit {i}" for i in range(10)]
    letters = [f"{i}: letter {chr(ord('A') + i)}" for i in range(26)]
    return digits, letters


def get_imagenet_compare_options() -> list[str]:
    names = imagenet_class_names("v1000")
    return [f"{i}: {names.get(i, str(i))}" for i in range(110)]


def parse_class_choice(label: str) -> int:
    return int(str(label).split(":", 1)[0].strip())


def load_comparison_images(
    mode: str,
    left_label: str,
    right_label: str,
    n: int,
    datadir: Path,
    *,
    use_train: bool = False,
) -> tuple[list[Image.Image], list[Image.Image]]:
    """Return up to n PIL RGB images per column for side-by-side display."""
    n = max(1, min(500, int(n)))
    li = parse_class_choice(left_label)
    ri = parse_class_choice(right_label)

    if mode == "CIFAR-10 vs CIFAR-10":
        return _cifar10_class_images(li, n, datadir, use_train), _cifar10_class_images(ri, n, datadir, use_train)
    if mode == "CIFAR-100 vs CIFAR-100":
        return _cifar100_class_images(li, n, datadir, use_train), _cifar100_class_images(ri, n, datadir, use_train)
    if mode == "CIFAR-10 (left) vs CIFAR-100 (right)":
        return _cifar10_class_images(li, n, datadir, use_train), _cifar100_class_images(ri, n, datadir, use_train)
    if mode == "MNIST vs MNIST":
        return _mnist_class_images(li, n, datadir, use_train), _mnist_class_images(ri, n, datadir, use_train)
    if mode == "EMNIST letters vs EMNIST letters":
        return _emnist_letter_images(li, n, datadir, use_train), _emnist_letter_images(ri, n, datadir, use_train)
    if mode == "MNIST (left) vs EMNIST letters (right)":
        return _mnist_class_images(li, n, datadir, use_train), _emnist_letter_images(ri, n, datadir, use_train)
    if mode in {"ImageNet-64 vs ImageNet-64", "ImageNet-128 vs ImageNet-128"}:
        return _imagenet_class_images(li, n, datadir, use_train), _imagenet_class_images(ri, n, datadir, use_train)
    raise ValueError(f"Unsupported comparison mode: {mode}")


def _cifar10_class_images(class_idx: int, n: int, datadir: Path, train: bool) -> list[Image.Image]:
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=str(datadir), train=train, download=True)
    out = []
    for i, t in enumerate(ds.targets):
        if int(t) != int(class_idx):
            continue
        img, _ = ds[i]
        out.append(img.convert("RGB"))
        if len(out) >= n:
            break
    return out


def _cifar100_class_images(class_idx: int, n: int, datadir: Path, train: bool) -> list[Image.Image]:
    from torchvision.datasets import CIFAR100

    ds = CIFAR100(root=str(datadir), train=train, download=True)
    out = []
    for i, t in enumerate(ds.targets):
        if int(t) != int(class_idx):
            continue
        img, _ = ds[i]
        out.append(img.convert("RGB"))
        if len(out) >= n:
            break
    return out


def _mnist_class_images(class_idx: int, n: int, datadir: Path, train: bool) -> list[Image.Image]:
    from torchvision.datasets import MNIST

    ds = MNIST(root=str(datadir), train=train, download=True)
    out = []
    for i, t in enumerate(ds.targets):
        if int(t) != int(class_idx):
            continue
        img, _ = ds[i]
        out.append(img.convert("RGB"))
        if len(out) >= n:
            break
    return out


def _emnist_letter_images(class_idx: int, n: int, datadir: Path, train: bool) -> list[Image.Image]:
    from torchvision.datasets import EMNIST

    ds = EMNIST(root=str(datadir), split="letters", train=train, download=True)
    target_label = int(class_idx) + 1
    out = []
    for i, t in enumerate(ds.targets):
        if int(t) != target_label:
            continue
        img, _ = ds[i]
        img = img.transpose(Image.Transpose.TRANSPOSE)
        out.append(img.convert("RGB"))
        if len(out) >= n:
            break
    return out


def _imagenet_class_images(class_idx: int, n: int, datadir: Path, train: bool) -> list[Image.Image]:
    split = "train" if train else "test"
    ds = ImageNetSubset(datadir / "imagenet", split=split, pool="v1000")
    out = []
    for i, target in enumerate(ds.targets):
        if int(target) != int(class_idx):
            continue
        img, _ = ds[i]
        out.append(img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))
        if len(out) >= n:
            break
    return out


def _dataset_display_name(dataset_key: str) -> str:
    return {
        "cifar10": "CIFAR-10",
        "cifar100": "CIFAR-100",
        "cifar10-100": "CIFAR-10 + CIFAR-100",
        "cifar10-to-cifar100": "CIFAR-10 to CIFAR-100",
        "mnist": "MNIST",
        "mnist-emnist": "MNIST + EMNIST Letters",
        "mnist+emnist": "MNIST + EMNIST Letters",
        "mnist-to-emnist": "MNIST to EMNIST Letters",
        "imagenet": "ImageNet-64",
    }.get(str(dataset_key), str(dataset_key))


def _cifar100_class_names(datadir: Path) -> list[str]:
    try:
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root=str(datadir), train=True, download=True)
        return list(getattr(ds, "classes", []) or [])
    except Exception:
        return _try_torchvision_cifar100_names(datadir)


def get_diversity_class_options(dataset_key: str, datadir: Path) -> list[str]:
    dataset_key = str(dataset_key).strip().lower()
    if dataset_key == "cifar10":
        return [f"{i}: {name}" for i, name in enumerate(CIFAR10_NAMES)]
    c100_names = _cifar100_class_names(datadir)
    if dataset_key == "cifar100":
        return [f"{i}: {c100_names[i] if i < len(c100_names) else f'class_{i}'}" for i in range(100)]
    if dataset_key == "cifar10-100":
        labels = [f"{i}: {name}" for i, name in enumerate(CIFAR10_NAMES)]
        labels.extend(
            f"{i + 10}: {c100_names[i] if i < len(c100_names) else f'class_{i}'}"
            for i in range(100)
        )
        return labels
    if dataset_key in ("mnist-emnist", "mnist+emnist", "mnist-to-emnist"):
        labels = [f"{i}: digit {name}" for i, name in enumerate(MNIST_DIGIT_NAMES)]
        labels.extend(f"{i + 10}: letter {name}" for i, name in enumerate(EMNIST_LETTER_NAMES))
        return labels
    if dataset_key == "imagenet":
        names = imagenet_class_names("v1000")
        return [f"{i}: {names.get(i, str(i))}" for i in range(110)]
    return []


def _load_class_image_arrays(
    dataset_key: str,
    datadir: Path,
    *,
    use_train: bool,
    max_images_per_class: int,
) -> tuple[list[str], dict[int, np.ndarray]]:
    max_images_per_class = int(max_images_per_class)
    use_all_images = max_images_per_class <= 0
    if not use_all_images:
        max_images_per_class = max(2, max_images_per_class)
    if dataset_key == "cifar10":
        from torchvision.datasets import CIFAR10

        ds = CIFAR10(root=str(datadir), train=use_train, download=True)
        class_names = list(CIFAR10_NAMES)
        label_shift = 0
        datasets = [(ds, label_shift)]
    elif dataset_key == "cifar100":
        from torchvision.datasets import CIFAR100

        ds = CIFAR100(root=str(datadir), train=use_train, download=True)
        class_names = list(getattr(ds, "classes", []) or _try_torchvision_cifar100_names(datadir))
        datasets = [(ds, 0)]
    elif dataset_key in ("cifar10-100", "cifar10-to-cifar100", "cifar10+cifar100"):
        from torchvision.datasets import CIFAR10, CIFAR100

        ds10 = CIFAR10(root=str(datadir), train=use_train, download=True)
        ds100 = CIFAR100(root=str(datadir), train=use_train, download=True)
        c100_names = list(getattr(ds100, "classes", []) or _try_torchvision_cifar100_names(datadir))
        class_names = list(CIFAR10_NAMES) + c100_names
        datasets = [(ds10, 0), (ds100, 10)]
    elif dataset_key in ("mnist", "mnist-emnist", "mnist-to-emnist", "mnist+emnist"):
        from torchvision.datasets import EMNIST, MNIST

        ds_mnist = MNIST(root=str(datadir), train=use_train, download=True)
        class_names = [f"digit {name}" for name in MNIST_DIGIT_NAMES]
        datasets = [(ds_mnist, 0)]
        if dataset_key in ("mnist-emnist", "mnist-to-emnist", "mnist+emnist"):
            ds_emnist = EMNIST(root=str(datadir), split="letters", train=use_train, download=True)
            class_names.extend(f"letter {name}" for name in EMNIST_LETTER_NAMES)
            datasets.append((ds_emnist, 9))
    elif dataset_key == "imagenet":
        split = "train" if use_train else "test"
        ds = ImageNetSubset(datadir / "imagenet", split=split, pool="v1000")
        class_names = [imagenet_class_names("v1000").get(i, str(i)) for i in range(110)]
        datasets = [(ds, 0)]
    else:
        raise ValueError(f"Unsupported diversity dataset: {dataset_key}")

    buckets: dict[int, list[np.ndarray]] = {}
    for ds_obj, label_shift in datasets:
        for idx, target in enumerate(ds_obj.targets):
            cls = int(target) + int(label_shift)
            cur = buckets.setdefault(cls, [])
            if not use_all_images and len(cur) >= max_images_per_class:
                continue
            img, _ = ds_obj[idx]
            if label_shift == 9:
                img = img.transpose(Image.Transpose.TRANSPOSE)
            if dataset_key == "imagenet":
                img = img.resize((64, 64), Image.Resampling.BILINEAR)
            cur.append(np.asarray(img.convert("RGB"), dtype=np.uint8))

    return (
        class_names,
        {
            cls: np.stack(items, axis=0)
            for cls, items in buckets.items()
            if len(items) >= 2
        },
    )


def _pixel_diff_stats(images: torch.Tensor) -> tuple[float, float]:
    mean_img = images.mean(dim=0, keepdim=True)
    per_image = (images - mean_img).abs().mean(dim=(1, 2, 3))
    return float(per_image.sum().item()), float(per_image.mean().item())


def _fourier_low_freq_stats(images: torch.Tensor, low_freq_size: int) -> tuple[float, float]:
    low_freq_size = max(1, int(low_freq_size))
    gray = 0.2989 * images[:, 0] + 0.5870 * images[:, 1] + 0.1140 * images[:, 2]
    fft_mag = torch.log1p(torch.abs(torch.fft.fft2(gray, norm="ortho")))
    k_h = min(low_freq_size, int(fft_mag.size(-2)))
    k_w = min(low_freq_size, int(fft_mag.size(-1)))
    low_band = fft_mag[:, :k_h, :k_w]
    mean_band = low_band.mean(dim=0, keepdim=True)
    per_image = (low_band - mean_band).abs().mean(dim=(1, 2))
    return float(per_image.sum().item()), float(per_image.mean().item())


def _ssim_kernel(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim_diff_stats(images: torch.Tensor, window_size: int = 7, sigma: float = 1.5) -> tuple[float, float]:
    n, channels, height, width = images.shape
    win = min(int(window_size), int(height), int(width))
    if win % 2 == 0:
        win = max(1, win - 1)
    if win < 1:
        win = 1
    kernel = _ssim_kernel(win, sigma, channels, images.device, images.dtype)
    pad = win // 2
    ref = images.mean(dim=0, keepdim=True)

    mu_x = torch.nn.functional.conv2d(images, kernel, padding=pad, groups=channels)
    mu_y = torch.nn.functional.conv2d(ref, kernel, padding=pad, groups=channels).expand(n, -1, -1, -1)
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = torch.nn.functional.conv2d(images * images, kernel, padding=pad, groups=channels) - mu_x_sq
    sigma_y_sq = torch.nn.functional.conv2d(ref * ref, kernel, padding=pad, groups=channels) - mu_y_sq[:1]
    sigma_y_sq = sigma_y_sq.expand(n, -1, -1, -1)
    sigma_xy = torch.nn.functional.conv2d(images * ref.expand(n, -1, -1, -1), kernel, padding=pad, groups=channels) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator.clamp_min(1e-12)
    per_image = 1.0 - ssim_map.mean(dim=(1, 2, 3))
    return float(per_image.sum().item()), float(per_image.mean().item())


def _lab_hist_distance_stats(images_uint8: np.ndarray, bins_per_channel: int, pair_samples: int, rng_seed: int) -> tuple[float, float, int]:
    bins_per_channel = max(2, int(bins_per_channel))
    pair_samples = int(pair_samples)
    n = int(images_uint8.shape[0])
    if n < 2:
        return 0.0, 0.0, 0

    edges = [
        np.linspace(0.0, 100.0, bins_per_channel + 1),
        np.linspace(-128.0, 127.0, bins_per_channel + 1),
        np.linspace(-128.0, 127.0, bins_per_channel + 1),
    ]
    histograms = []
    for img in images_uint8:
        lab = _rgb_to_lab(img.astype(np.float32) / 255.0)
        hist, _ = np.histogramdd(lab.reshape(-1, 3), bins=edges)
        hist = hist.astype(np.float64, copy=False).reshape(-1)
        total = float(hist.sum())
        if total > 0.0:
            hist /= total
        histograms.append(hist)
    hist_arr = np.stack(histograms, axis=0)

    total_pairs = n * (n - 1) // 2
    if pair_samples <= 0:
        distance_sum = 0.0
        distance_count = 0
        for i in range(n - 1):
            distances = np.linalg.norm(hist_arr[i + 1 :] - hist_arr[i], axis=1)
            distance_sum += float(distances.sum())
            distance_count += int(distances.size)
        if distance_count == 0:
            return 0.0, 0.0, 0
        return distance_sum, distance_sum / float(distance_count), distance_count

    rng = random.Random(int(rng_seed))
    if total_pairs <= pair_samples:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        seen: set[tuple[int, int]] = set()
        pairs = []
        while len(pairs) < pair_samples:
            i = rng.randrange(n)
            j = rng.randrange(n - 1)
            if j >= i:
                j += 1
            a, b = (i, j) if i < j else (j, i)
            pair = (a, b)
            if pair in seen:
                continue
            seen.add(pair)
            pairs.append(pair)

    distances = np.asarray([np.linalg.norm(hist_arr[i] - hist_arr[j]) for i, j in pairs], dtype=np.float64)
    if distances.size == 0:
        return 0.0, 0.0, 0
    return float(distances.sum()), float(distances.mean()), int(distances.size)


def _lab_hist_vectors(images_uint8: np.ndarray, bins_per_channel: int) -> np.ndarray:
    bins_per_channel = max(2, int(bins_per_channel))
    edges = [
        np.linspace(0.0, 100.0, bins_per_channel + 1),
        np.linspace(-128.0, 127.0, bins_per_channel + 1),
        np.linspace(-128.0, 127.0, bins_per_channel + 1),
    ]
    histograms = []
    for img in images_uint8:
        lab = _rgb_to_lab(img.astype(np.float32) / 255.0)
        hist, _ = np.histogramdd(lab.reshape(-1, 3), bins=edges)
        hist = hist.astype(np.float64, copy=False).reshape(-1)
        total = float(hist.sum())
        if total > 0.0:
            hist /= total
        histograms.append(hist)
    return np.stack(histograms, axis=0)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB in [0, 1] to CIE LAB without external deps."""
    rgb = np.asarray(rgb, dtype=np.float32)
    rgb = np.clip(rgb, 0.0, 1.0)
    mask = rgb > 0.04045
    rgb_lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    r, g, b = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    def _f(t):
        delta = 6 / 29
        return np.where(t > delta**3, np.cbrt(t), t / (3 * delta**2) + 4 / 29)

    fx = _f(x)
    fy = _f(y)
    fz = _f(z)
    l = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([l, a, b], axis=-1)


def _pixel_cross_class_stats(images_a: torch.Tensor, images_b: torch.Tensor) -> tuple[float, float]:
    mean_a = images_a.mean(dim=0, keepdim=True)
    mean_b = images_b.mean(dim=0, keepdim=True)
    vals_a = (images_a - mean_b).abs().mean(dim=(1, 2, 3))
    vals_b = (images_b - mean_a).abs().mean(dim=(1, 2, 3))
    vals = torch.cat([vals_a, vals_b], dim=0)
    return float(vals.sum().item()), float(vals.mean().item())


def _fourier_cross_class_stats(images_a: torch.Tensor, images_b: torch.Tensor, low_freq_size: int) -> tuple[float, float]:
    low_freq_size = max(1, int(low_freq_size))

    def _band(images: torch.Tensor) -> torch.Tensor:
        gray = 0.2989 * images[:, 0] + 0.5870 * images[:, 1] + 0.1140 * images[:, 2]
        fft_mag = torch.log1p(torch.abs(torch.fft.fft2(gray, norm="ortho")))
        k_h = min(low_freq_size, int(fft_mag.size(-2)))
        k_w = min(low_freq_size, int(fft_mag.size(-1)))
        return fft_mag[:, :k_h, :k_w]

    band_a = _band(images_a)
    band_b = _band(images_b)
    mean_a = band_a.mean(dim=0, keepdim=True)
    mean_b = band_b.mean(dim=0, keepdim=True)
    vals_a = (band_a - mean_b).abs().mean(dim=(1, 2))
    vals_b = (band_b - mean_a).abs().mean(dim=(1, 2))
    vals = torch.cat([vals_a, vals_b], dim=0)
    return float(vals.sum().item()), float(vals.mean().item())


def _ssim_cross_class_stats(images_a: torch.Tensor, images_b: torch.Tensor, window_size: int = 7, sigma: float = 1.5) -> tuple[float, float]:
    channels = int(images_a.shape[1])
    height = min(int(images_a.shape[2]), int(images_b.shape[2]))
    width = min(int(images_a.shape[3]), int(images_b.shape[3]))
    win = min(int(window_size), height, width)
    if win % 2 == 0:
        win = max(1, win - 1)
    kernel = _ssim_kernel(win, sigma, channels, images_a.device, images_a.dtype)
    pad = win // 2
    mean_a = images_a.mean(dim=0, keepdim=True)
    mean_b = images_b.mean(dim=0, keepdim=True)

    def _score(images: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        n = int(images.shape[0])
        mu_x = torch.nn.functional.conv2d(images, kernel, padding=pad, groups=channels)
        mu_y = torch.nn.functional.conv2d(ref, kernel, padding=pad, groups=channels).expand(n, -1, -1, -1)
        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x_sq = torch.nn.functional.conv2d(images * images, kernel, padding=pad, groups=channels) - mu_x_sq
        sigma_y_sq = torch.nn.functional.conv2d(ref * ref, kernel, padding=pad, groups=channels) - mu_y_sq[:1]
        sigma_y_sq = sigma_y_sq.expand(n, -1, -1, -1)
        sigma_xy = torch.nn.functional.conv2d(images * ref.expand(n, -1, -1, -1), kernel, padding=pad, groups=channels) - mu_xy
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = numerator / denominator.clamp_min(1e-12)
        return 1.0 - ssim_map.mean(dim=(1, 2, 3))

    vals = torch.cat([_score(images_a, mean_b), _score(images_b, mean_a)], dim=0)
    return float(vals.sum().item()), float(vals.mean().item())


def _lab_hist_cross_class_stats(images_a: np.ndarray, images_b: np.ndarray, bins_per_channel: int) -> tuple[float, float]:
    hist_a = _lab_hist_vectors(images_a, bins_per_channel)
    hist_b = _lab_hist_vectors(images_b, bins_per_channel)
    mean_a = hist_a.mean(axis=0, keepdims=True)
    mean_b = hist_b.mean(axis=0, keepdims=True)
    vals_a = np.linalg.norm(hist_a - mean_b, axis=1)
    vals_b = np.linalg.norm(hist_b - mean_a, axis=1)
    vals = np.concatenate([vals_a, vals_b], axis=0)
    if vals.size == 0:
        return 0.0, 0.0
    return float(vals.sum()), float(vals.mean())


def compute_within_class_image_diversity(
    datadir: Path,
    dataset_keys: list[str],
    *,
    use_train: bool,
    max_images_per_class: int,
    fourier_low_freq_size: int,
    lab_bins_per_channel: int,
    lab_pair_samples: int,
    rng_seed: int = 0,
    progress_callback=None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    split_label = "Train" if use_train else "Test"
    for dataset_key in dataset_keys:
        class_names, class_arrays = _load_class_image_arrays(
            dataset_key,
            datadir,
            use_train=use_train,
            max_images_per_class=max_images_per_class,
        )
        class_ids = sorted(class_arrays)
        for pos, class_idx in enumerate(class_ids, start=1):
            arr = class_arrays[class_idx]
            if progress_callback is not None:
                total_pairs = int(arr.shape[0]) * (int(arr.shape[0]) - 1) // 2
                progress_callback(
                    dataset_key=dataset_key,
                    class_index=int(class_idx),
                    class_position=int(pos),
                    class_total=int(len(class_ids)),
                    sample_count=int(arr.shape[0]),
                    lab_pair_target=int(total_pairs if int(lab_pair_samples) <= 0 else min(int(lab_pair_samples), total_pairs)),
                    lab_all_possible_pairs=int(total_pairs),
                )
            imgs = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            pixel_sum, pixel_mean = _pixel_diff_stats(imgs)
            fourier_sum, fourier_mean = _fourier_low_freq_stats(imgs, fourier_low_freq_size)
            ssim_sum, ssim_mean = _ssim_diff_stats(imgs)
            lab_sum, lab_mean, lab_pairs = _lab_hist_distance_stats(
                arr,
                bins_per_channel=lab_bins_per_channel,
                pair_samples=lab_pair_samples,
                rng_seed=(int(rng_seed) * 1009) + (class_idx * 37) + len(dataset_key),
            )
            class_name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
            base = {
                "family": "image_space",
                "family_label": "Image space",
                "scope": "within_class",
                "scope_label": "Within class",
                "dataset": dataset_key,
                "dataset_label": _dataset_display_name(dataset_key),
                "split": "train" if use_train else "test",
                "split_label": split_label,
                "class_index": int(class_idx),
                "class_name": class_name,
                "class_label": f"{class_idx}: {class_name}",
                "sample_count": int(arr.shape[0]),
            }
            rows.extend(
                [
                    {
                        **base,
                        "metric_key": "pixel_l1_to_mean",
                        "metric_label": "Pixel L1 to class mean",
                        "value_sum": pixel_sum,
                        "value_mean": pixel_mean,
                        "aggregation_unit": "images",
                        "aggregation_count": int(arr.shape[0]),
                    },
                    {
                        **base,
                        "metric_key": "fourier_lowfreq_l1",
                        "metric_label": f"Fourier low-freq L1 (top-left {max(1, int(fourier_low_freq_size))}x{max(1, int(fourier_low_freq_size))})",
                        "value_sum": fourier_sum,
                        "value_mean": fourier_mean,
                        "aggregation_unit": "images",
                        "aggregation_count": int(arr.shape[0]),
                    },
                    {
                        **base,
                        "metric_key": "ssim_to_mean_diff",
                        "metric_label": "SSIM difference to class mean",
                        "value_sum": ssim_sum,
                        "value_mean": ssim_mean,
                        "aggregation_unit": "images",
                        "aggregation_count": int(arr.shape[0]),
                    },
                    {
                        **base,
                        "metric_key": "lab_hist_pair_distance",
                        "metric_label": f"LAB histogram pair distance ({max(2, int(lab_bins_per_channel))} bins/channel)",
                        "value_sum": lab_sum,
                        "value_mean": lab_mean,
                        "aggregation_unit": "pairs",
                        "aggregation_count": int(lab_pairs),
                    },
                ]
            )
    return rows


def compute_inter_class_image_diversity(
    datadir: Path,
    dataset_key: str,
    *,
    use_train: bool,
    max_images_per_class: int,
    fourier_low_freq_size: int,
    lab_bins_per_channel: int,
    anchor_class_ids: list[int] | None = None,
    candidate_class_ids: list[int] | None = None,
    progress_callback=None,
) -> dict[str, list[dict[str, Any]]]:
    class_names, class_arrays = _load_class_image_arrays(
        dataset_key,
        datadir,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
    )
    class_ids = sorted(class_arrays)
    filtered_pairs = anchor_class_ids is not None or candidate_class_ids is not None
    anchor_ids = sorted(int(x) for x in (anchor_class_ids if anchor_class_ids is not None else class_ids) if int(x) in class_arrays)
    candidate_ids = sorted(int(x) for x in (candidate_class_ids if candidate_class_ids is not None else class_ids) if int(x) in class_arrays)
    split_label = "Train" if use_train else "Test"
    tensor_by_class = {
        class_idx: torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        for class_idx, arr in class_arrays.items()
    }
    pair_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    per_metric_neighbors: dict[tuple[str, int], list[tuple[float, int]]] = {}
    per_metric_values: dict[tuple[str, int], list[float]] = {}
    metric_labels = {
        "pixel_inter_l1": "Inter-class pixel L1",
        "fourier_inter_l1": f"Inter-class Fourier low-freq L1 (top-left {max(1, int(fourier_low_freq_size))}x{max(1, int(fourier_low_freq_size))})",
        "ssim_inter_diff": "Inter-class SSIM difference",
        "lab_hist_inter_distance": f"Inter-class LAB histogram distance ({max(2, int(lab_bins_per_channel))} bins/channel)",
    }

    for pos_i, class_i in enumerate(anchor_ids):
        arr_i = class_arrays[class_i]
        imgs_i = tensor_by_class[class_i]
        name_i = class_names[class_i] if class_i < len(class_names) else f"class_{class_i}"
        if progress_callback is not None:
            progress_callback(
                dataset_key=dataset_key,
                class_index=int(class_i),
                class_position=int(pos_i + 1),
                class_total=int(len(anchor_ids)),
                sample_count=int(arr_i.shape[0]),
                stage="inter",
                stage_label="Inter class",
            )
        base = {
            "family": "image_space",
            "family_label": "Image space",
            "scope": "inter_class",
            "scope_label": "Inter class",
            "dataset": dataset_key,
            "dataset_label": _dataset_display_name(dataset_key),
            "split": "train" if use_train else "test",
            "split_label": split_label,
            "class_index": int(class_i),
            "class_name": name_i,
            "class_label": f"{class_i}: {name_i}",
            "sample_count": int(arr_i.shape[0]),
        }
        compare_ids = candidate_ids if filtered_pairs else class_ids[pos_i + 1 :]
        for class_j in compare_ids:
            if class_j == class_i:
                continue
            arr_j = class_arrays[class_j]
            imgs_j = tensor_by_class[class_j]
            name_j = class_names[class_j] if class_j < len(class_names) else f"class_{class_j}"
            stats = {
                "pixel_inter_l1": _pixel_cross_class_stats(imgs_i, imgs_j),
                "fourier_inter_l1": _fourier_cross_class_stats(imgs_i, imgs_j, fourier_low_freq_size),
                "ssim_inter_diff": _ssim_cross_class_stats(imgs_i, imgs_j),
                "lab_hist_inter_distance": _lab_hist_cross_class_stats(arr_i, arr_j, lab_bins_per_channel),
            }
            for metric_key, (value_sum, value_mean) in stats.items():
                count = int(arr_i.shape[0] + arr_j.shape[0])
                row_i = {
                    **base,
                    "metric_key": metric_key,
                    "metric_label": metric_labels[metric_key],
                    "other_class_index": int(class_j),
                    "other_class_name": name_j,
                    "other_class_label": f"{class_j}: {name_j}",
                    "value_sum": float(value_sum),
                    "value_mean": float(value_mean),
                    "aggregation_count": count,
                }
                row_j = {
                    **row_i,
                    "class_index": int(class_j),
                    "class_name": name_j,
                    "class_label": f"{class_j}: {name_j}",
                    "sample_count": int(arr_j.shape[0]),
                    "other_class_index": int(class_i),
                    "other_class_name": name_i,
                    "other_class_label": f"{class_i}: {name_i}",
                }
                pair_rows.append(row_i)
                if not filtered_pairs:
                    pair_rows.append(row_j)
                per_metric_neighbors.setdefault((metric_key, class_i), []).append((float(value_mean), int(class_j)))
                per_metric_values.setdefault((metric_key, class_i), []).append(float(value_mean))
                if not filtered_pairs:
                    per_metric_neighbors.setdefault((metric_key, class_j), []).append((float(value_mean), int(class_i)))
                    per_metric_values.setdefault((metric_key, class_j), []).append(float(value_mean))

    for class_i in anchor_ids:
        name_i = class_names[class_i] if class_i < len(class_names) else f"class_{class_i}"
        base = {
            "family": "image_space",
            "family_label": "Image space",
            "scope": "inter_class",
            "scope_label": "Inter class",
            "dataset": dataset_key,
            "dataset_label": _dataset_display_name(dataset_key),
            "split": "train" if use_train else "test",
            "split_label": split_label,
            "class_index": int(class_i),
            "class_name": name_i,
            "class_label": f"{class_i}: {name_i}",
            "sample_count": int(class_arrays[class_i].shape[0]),
        }
        for metric_key, metric_label in metric_labels.items():
            vals = per_metric_values.get((metric_key, class_i), [])
            summary_rows.append(
                {
                    **base,
                    "metric_key": metric_key,
                    "metric_label": metric_label,
                    "value_mean": float(np.mean(vals)) if vals else 0.0,
                    "value_sum": float(np.sum(vals)) if vals else 0.0,
                }
            )
            ranked = sorted(per_metric_neighbors.get((metric_key, class_i), []), key=lambda item: item[0])
            for rank, (dist, other_idx) in enumerate(ranked[:10], start=1):
                other_name = class_names[other_idx] if other_idx < len(class_names) else f"class_{other_idx}"
                ranking_rows.append(
                    {
                        **base,
                        "metric_key": metric_key,
                        "metric_label": metric_label,
                        "rank": int(rank),
                        "other_class_index": int(other_idx),
                        "other_class_name": other_name,
                        "other_class_label": f"{other_idx}: {other_name}",
                        "value_mean": float(dist),
                    }
                )

    return {
        "summary_rows": summary_rows,
        "pair_rows": pair_rows,
        "ranking_rows": ranking_rows,
    }


def _stable_cache_hash(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def class_similarity_cache_path(task_kind: str, params: dict[str, Any]) -> Path:
    stem = _stable_cache_hash({"task_kind": task_kind, **params})
    source_default = "image" if str(task_kind).startswith("image_") else "shared"
    source_kind = str(params.get("source_kind") or source_default).strip().lower() or source_default
    return CLASS_SIMILARITY_CACHE_ROOT / source_kind / task_kind / f"{stem}.json"


def _legacy_class_similarity_cache_path(task_kind: str, params: dict[str, Any]) -> Path:
    stem = _stable_cache_hash({"task_kind": task_kind, **params})
    return CLASS_SIMILARITY_CACHE_ROOT / task_kind / f"{stem}.json"


def _legacy_geometry_class_similarity_cache_path(task_kind: str, params: dict[str, Any]) -> Path:
    stem = _stable_cache_hash({"task_kind": task_kind, **params})
    source_default = "image" if str(task_kind).startswith("image_") else "shared"
    source_kind = str(params.get("source_kind") or source_default).strip().lower() or source_default
    return LEGACY_GEOMETRY_CLASS_SIMILARITY_CACHE_ROOT / source_kind / task_kind / f"{stem}.json"


def _legacy_geometry_shared_class_similarity_cache_path(task_kind: str, params: dict[str, Any]) -> Path:
    stem = _stable_cache_hash({"task_kind": task_kind, **params})
    return LEGACY_GEOMETRY_CLASS_SIMILARITY_CACHE_ROOT / "shared" / task_kind / f"{stem}.json"


def load_class_similarity_cache(task_kind: str, params: dict[str, Any]) -> Any | None:
    path = class_similarity_cache_path(task_kind, params)
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    legacy_path = next(
        (
            candidate
            for candidate in (
                _legacy_geometry_class_similarity_cache_path(task_kind, params),
                _legacy_geometry_shared_class_similarity_cache_path(task_kind, params),
                _legacy_class_similarity_cache_path(task_kind, params),
            )
            if candidate.is_file()
        ),
        None,
    )
    if legacy_path is None:
        return None
    try:
        payload = json.loads(legacy_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass
    return payload


def save_class_similarity_cache(task_kind: str, params: dict[str, Any], payload: Any) -> Path:
    path = class_similarity_cache_path(task_kind, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def discover_custom_model_runs(result_root: Path) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not result_root.is_dir():
        return []
    for json_path in sorted(result_root.rglob("result_json/results_seed_*.json")):
        run_dir = json_path.parent.parent
        stem = json_path.stem
        if not stem.startswith("results_seed_"):
            continue
        try:
            seed = int(stem.split("_")[-1])
        except Exception:
            continue
        ckpt_path = run_dir / "model_weights" / f"model_seed_{seed}.pt"
        if not ckpt_path.is_file():
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        key = str(run_dir.resolve())
        item = out.setdefault(
            key,
            {
                "run_dir": str(run_dir.resolve()),
                "dataset": payload.get("dataset"),
                "model": payload.get("model"),
                "method": payload.get("method"),
                "embedding_kind": payload.get("embedding_kind") or (
                    "custom_ssl" if str(payload.get("method") or "").strip().lower() == "ssl" else "custom_discriminative"
                ),
                "epochs": payload.get("epochs"),
                "known_classes": payload.get("known_classes"),
                "seeds": [],
                "result_root": str(result_root.resolve()),
                "relative_path": str(run_dir.resolve().relative_to(result_root.resolve())),
            },
        )
        item["seeds"].append(seed)
    rows = []
    for item in out.values():
        item["seeds"] = sorted({int(s) for s in item.get("seeds", [])})
        rel = str(item.get("relative_path") or "")
        item["label"] = (
            f"{_dataset_display_name(str(item.get('dataset') or ''))} | "
            f"{item.get('method')} | {item.get('embedding_kind')} | {item.get('model')} | {rel}"
        )
        rows.append(item)
    rows.sort(key=lambda r: str(r.get("label") or ""))
    return rows


def _dataset_channels_size(dataset_key: str) -> tuple[int, int]:
    if dataset_key in ("mnist", "mnist-emnist", "mnist+emnist", "mnist-to-emnist", "fashion-mnist"):
        return 3, 28
    if dataset_key == "imagenet":
        return 3, 64
    return 3, 32


def _custom_dataset_normalizer(dataset_key: str):
    from torchvision import transforms

    dataset_key = str(dataset_key).strip().lower()
    if dataset_key in ("cifar10", "cifar10-100"):
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    elif dataset_key == "cifar100":
        mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    elif dataset_key in ("mnist", "mnist-emnist", "mnist+emnist", "mnist-to-emnist", "fashion-mnist"):
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    elif dataset_key == "tiny-imagenet":
        mean, std = (0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)
    elif dataset_key == "imagenet":
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    return transforms.Normalize(mean=mean, std=std)


def load_custom_model_embedding_backend(run_dir: Path, seed: int, device: str | None = None) -> dict[str, Any]:
    from geometric.utils.custom_diversity_training import build_model

    run_dir = Path(run_dir).resolve()
    json_path = run_dir / "result_json" / f"results_seed_{int(seed)}.json"
    ckpt_path = run_dir / "model_weights" / f"model_seed_{int(seed)}.pt"
    if not json_path.is_file():
        raise FileNotFoundError(f"Result JSON not found: {json_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    embedding_kind = payload.get("embedding_kind") or (
        "custom_ssl" if str(payload.get("method") or "").strip().lower() == "ssl" else "custom_discriminative"
    )
    state = torch.load(ckpt_path, map_location="cpu")
    classifier_weight = state.get("classifier.weight")
    known_classes = payload.get("known_classes") or []
    out_dim = int(classifier_weight.shape[0]) if classifier_weight is not None else int(len(known_classes) or 1)
    has_unknown_head = bool(payload.get("kplus1")) or (
        classifier_weight is not None and int(len(known_classes) or 0) > 0 and int(classifier_weight.shape[0]) == int(len(known_classes)) + 1
    )
    unknown_head_vector = None
    if has_unknown_head and classifier_weight is not None and int(classifier_weight.shape[0]) > 0:
        unknown_head_vector = classifier_weight[0].detach().cpu().numpy().astype(np.float32, copy=False)
    classifier_weight_by_class: dict[int, np.ndarray] = {}
    if classifier_weight is not None:
        weights_np = classifier_weight.detach().cpu().numpy().astype(np.float32, copy=False)
        known_classes_int = [int(c) for c in known_classes]
        known_count = int(len(known_classes_int))
        for pos, class_idx in enumerate(known_classes_int):
            if has_unknown_head and int(weights_np.shape[0]) >= known_count + 1:
                weight_row = pos + 1
            else:
                weight_row = pos
            if 0 <= weight_row < int(weights_np.shape[0]):
                classifier_weight_by_class[int(class_idx)] = weights_np[weight_row]
        if has_unknown_head and int(weights_np.shape[0]) > 0:
            classifier_weight_by_class[110] = weights_np[0]
    dataset_key = str(payload.get("dataset") or "").strip().lower()
    channels, size = _dataset_channels_size(dataset_key)
    build_args = SimpleNamespace(
        model=payload.get("model"),
        dataset=dataset_key,
        dropout=float(payload.get("dropout", 0.0) or 0.0),
        use_batchnorm=int(payload.get("use_batchnorm", 1) or 1),
    )
    model = build_model(build_args, channels, size, out_dim)
    model.load_state_dict(state, strict=True)
    use_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(use_device)
    model.eval()
    return {
        "kind": "custom_ssl" if str(embedding_kind) == "custom_ssl" else "custom",
        "model": model,
        "device": use_device,
        "dataset": dataset_key,
        "payload": payload,
        "embedding_kind": embedding_kind,
        "run_dir": str(run_dir),
        "seed": int(seed),
        "has_unknown_head": bool(has_unknown_head),
        "unknown_head_vector": unknown_head_vector,
        "classifier_weight_by_class": classifier_weight_by_class,
    }


def load_dino_embedding_backend(device: str | None = None) -> dict[str, Any]:
    import timm

    model_name = "vit_base_patch14_dinov2.lvd142m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    use_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(use_device)
    model.eval()
    return {
        "kind": "dino",
        "model_name": model_name,
        "model": model,
        "transform": transform,
        "device": use_device,
    }


def _encode_image_arrays_with_backend(
    arrays_by_class: dict[int, np.ndarray],
    backend: dict[str, Any],
    dataset_key: str,
    batch_size: int,
) -> dict[int, np.ndarray]:
    from torchvision import transforms

    batch_size = max(1, int(batch_size))
    out: dict[int, np.ndarray] = {}
    model = backend["model"]
    device = backend["device"]
    to_tensor = transforms.ToTensor()
    with torch.inference_mode():
        for class_idx, arr in arrays_by_class.items():
            embs = []
            for start in range(0, int(arr.shape[0]), batch_size):
                batch_arr = arr[start : start + batch_size]
                if backend["kind"] == "dino":
                    batch = torch.stack([backend["transform"](Image.fromarray(img).convert("RGB")) for img in batch_arr], dim=0)
                    emb = model(batch.to(device))
                else:
                    if str(dataset_key).strip().lower() in ("cifar10-100", "cifar10+cifar100", "cifar10-to-cifar100"):
                        norm_key = "cifar100" if int(class_idx) >= 10 else "cifar10"
                    elif str(dataset_key).strip().lower() in ("mnist-emnist", "mnist+emnist", "mnist-to-emnist"):
                        norm_key = "mnist-emnist"
                    else:
                        norm_key = dataset_key
                    normalize = _custom_dataset_normalizer(norm_key)
                    batch = torch.stack([normalize(to_tensor(Image.fromarray(img).convert("RGB"))) for img in batch_arr], dim=0)
                    emb = model.produce_feature(batch.to(device))
                embs.append(emb.detach().cpu().numpy())
            out[class_idx] = np.concatenate(embs, axis=0) if embs else np.zeros((0, 1), dtype=np.float32)
    return out


def _angular_distance_to_centroid(embeddings: np.ndarray) -> np.ndarray:
    centroid = embeddings.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(embeddings, axis=1) * max(float(np.linalg.norm(centroid)), 1e-12)
    cos = np.sum(embeddings * centroid, axis=1) / np.maximum(denom, 1e-12)
    cos = np.clip(cos, -1.0, 1.0)
    return np.arccos(cos)


def _euclidean_distance_to_centroid(embeddings: np.ndarray) -> np.ndarray:
    centroid = embeddings.mean(axis=0, keepdims=True)
    return np.linalg.norm(embeddings - centroid, axis=1)


def _semantic_pairwise_support_indices(class_ids: list[int], embeddings_by_class: dict[int, np.ndarray], sample_size: int, rng_seed: int) -> dict[int, np.ndarray]:
    sample_size = max(1, int(sample_size))
    out: dict[int, np.ndarray] = {}
    for class_idx in class_ids:
        n = int(embeddings_by_class[class_idx].shape[0])
        if n <= sample_size:
            out[int(class_idx)] = np.arange(n, dtype=np.int64)
            continue
        rng = np.random.default_rng(int(rng_seed) + int(class_idx) * 1009)
        out[int(class_idx)] = np.sort(rng.choice(n, size=sample_size, replace=False)).astype(np.int64)
    return out


def _embedding_pairwise_mean_scores(
    anchors: np.ndarray,
    support: np.ndarray,
    *,
    chunk_size: int = 512,
) -> tuple[float, float, float, int]:
    if anchors.size == 0 or support.size == 0:
        return 0.0, 0.0, 0.0, 0
    anchors = anchors.astype(np.float32, copy=False)
    support = support.astype(np.float32, copy=False)
    support_t = support.T
    support_sq = np.sum(support * support, axis=1, keepdims=True).T
    support_norm = np.linalg.norm(support, axis=1, keepdims=True).T
    euc_sum = 0.0
    ang_sum = 0.0
    projection_sum = 0.0
    count = 0
    chunk_size = max(1, int(chunk_size))
    for start in range(0, int(anchors.shape[0]), chunk_size):
        chunk = anchors[start : start + chunk_size]
        dots = chunk @ support_t
        d2 = np.maximum(np.sum(chunk * chunk, axis=1, keepdims=True) + support_sq - 2.0 * dots, 0.0)
        euc = np.sqrt(d2)
        denom = np.maximum(np.linalg.norm(chunk, axis=1, keepdims=True) @ support_norm, 1e-12)
        cos = np.clip(dots / denom, -1.0, 1.0)
        ang = np.arccos(cos)
        euc_sum += float(euc.sum())
        ang_sum += float(ang.sum())
        projection_sum += float(dots.sum())
        count += int(euc.size)
    return euc_sum, ang_sum, projection_sum, count


def _symmetric_sampled_pairwise_embedding_scores(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    support_a_idx: np.ndarray,
    support_b_idx: np.ndarray,
    *,
    chunk_size: int = 512,
) -> tuple[float, float, float, int]:
    euc_ab, ang_ab, projection_ab, count_ab = _embedding_pairwise_mean_scores(
        emb_a,
        emb_b[support_b_idx],
        chunk_size=chunk_size,
    )
    euc_ba, ang_ba, projection_ba, count_ba = _embedding_pairwise_mean_scores(
        emb_b,
        emb_a[support_a_idx],
        chunk_size=chunk_size,
    )
    count = int(count_ab + count_ba)
    if count <= 0:
        return 0.0, 0.0, 0.0, 0
    return (euc_ab + euc_ba) / count, (ang_ab + ang_ba) / count, (projection_ab + projection_ba) / count, count


def _within_class_sampled_pairwise_embedding_scores(
    embeddings: np.ndarray,
    *,
    sample_size: int = 500,
    rng_seed: int = 0,
    chunk_size: int = 512,
) -> tuple[float, float, float, int]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0, 0.0, 0.0, 0

    sample_size = max(1, int(sample_size))
    support_size = min(sample_size, n - 1)
    chunk_size = max(1, min(int(chunk_size), 64))
    rng = np.random.default_rng(int(rng_seed))
    all_idx = np.arange(n, dtype=np.int64)
    emb_sq = np.sum(embeddings * embeddings, axis=1)
    emb_norm = np.linalg.norm(embeddings, axis=1)
    euc_sum = 0.0
    ang_sum = 0.0
    projection_sum = 0.0
    count = 0

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        anchors = embeddings[start:stop]
        anchor_indices = all_idx[start:stop]
        if support_size == n - 1:
            support_idx = np.stack([all_idx[all_idx != anchor_idx] for anchor_idx in anchor_indices], axis=0)
        else:
            support_rows = []
            for anchor_idx in anchor_indices:
                choices = rng.choice(n - 1, size=support_size, replace=False)
                choices = choices + (choices >= anchor_idx)
                support_rows.append(choices.astype(np.int64, copy=False))
            support_idx = np.stack(support_rows, axis=0)

        support = embeddings[support_idx]
        dots = np.einsum("bd,bkd->bk", anchors, support, optimize=True)
        d2 = np.maximum(emb_sq[start:stop, None] + emb_sq[support_idx] - 2.0 * dots, 0.0)
        euc = np.sqrt(d2)
        denom = np.maximum(emb_norm[start:stop, None] * emb_norm[support_idx], 1e-12)
        cos = np.clip(dots / denom, -1.0, 1.0)
        ang = np.arccos(cos)
        euc_sum += float(euc.sum())
        ang_sum += float(ang.sum())
        projection_sum += float(dots.sum())
        count += int(euc.size)

    if count <= 0:
        return 0.0, 0.0, 0.0, 0
    return euc_sum / count, ang_sum / count, projection_sum / count, count


def _within_class_local_neighbor_embedding_scores(
    embeddings: np.ndarray,
    *,
    n_neighbors: int = 10,
    chunk_size: int = 512,
) -> tuple[float, int]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0, 0
    k = max(1, min(int(n_neighbors), n - 1))
    distances, _indices = _nearest_neighbors_numpy(embeddings, n_neighbors=k, chunk_size=chunk_size)
    count = int(distances.size)
    if count <= 0:
        return 0.0, 0
    return float(np.mean(distances)), count


def _nearest_neighbors_numpy(
    embeddings: np.ndarray,
    *,
    n_neighbors: int,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = int(embeddings.shape[0])
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float32), np.zeros((n, 0), dtype=np.int64)
    k = max(1, min(int(n_neighbors), n - 1))
    try:
        from sklearn.neighbors import NearestNeighbors

        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
        nn.fit(embeddings)
        distances, indices = nn.kneighbors(embeddings, return_distance=True)
        return distances[:, 1 : k + 1].astype(np.float32, copy=False), indices[:, 1 : k + 1].astype(np.int64, copy=False)
    except Exception:
        pass

    chunk_size = max(1, int(chunk_size))
    emb_sq = np.sum(embeddings * embeddings, axis=1)
    distances_out = np.empty((n, k), dtype=np.float32)
    indices_out = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        chunk = embeddings[start:stop]
        d2 = np.maximum(emb_sq[start:stop, None] + emb_sq[None, :] - 2.0 * (chunk @ embeddings.T), 0.0)
        d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
        kth = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        kth_dist = np.take_along_axis(d2, kth, axis=1)
        order = np.argsort(kth_dist, axis=1)
        nn_idx = np.take_along_axis(kth, order, axis=1)
        nn_d2 = np.take_along_axis(kth_dist, order, axis=1)
        distances_out[start:stop] = np.sqrt(nn_d2).astype(np.float32, copy=False)
        indices_out[start:stop] = nn_idx.astype(np.int64, copy=False)
    return distances_out, indices_out


def _twonn_intrinsic_dimension(embeddings: np.ndarray) -> float | None:
    return twonn_intrinsic_dimension(embeddings)


def _distance_summary(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n <= 0:
        return {"mean": None, "std": None, "min": None, "max": None, "count": 0}
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if n > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "count": n,
    }


def _embedding_source_label(backend: dict[str, Any]) -> str:
    kind = str(backend.get("kind") or "")
    if kind == "dino":
        return "DINOv2 base"
    if kind == "custom_ssl":
        return f"Custom SSL: {backend['payload'].get('model')} seed {backend['seed']}"
    if kind == "custom":
        return f"Custom discriminative: {backend['payload'].get('model')} seed {backend['seed']}"
    return str(backend.get("source_label") or backend.get("kind") or "Image space")


def _sample_anchor_indices(n: int, max_samples: int, rng_seed: int) -> np.ndarray:
    n = int(n)
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    max_samples = int(max_samples)
    if max_samples <= 0 or max_samples >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(rng_seed))
    return np.sort(rng.choice(n, size=max_samples, replace=False).astype(np.int64, copy=False))


def _same_class_knn_mean_distances(embeddings: np.ndarray, k: int, chunk_size: int) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = int(embeddings.shape[0])
    if n <= 1:
        return np.full(n, np.nan, dtype=np.float32)
    distances, _indices = _nearest_neighbors_numpy(
        embeddings,
        n_neighbors=min(max(1, int(k)), n - 1),
        chunk_size=int(chunk_size),
    )
    if distances.size == 0:
        return np.full(n, np.nan, dtype=np.float32)
    return distances.mean(axis=1).astype(np.float32, copy=False)


def _random_other_class_mean_distances(
    anchors: np.ndarray,
    other_embeddings: np.ndarray,
    *,
    k: int,
    rng_seed: int,
) -> tuple[np.ndarray, int]:
    anchors = np.asarray(anchors, dtype=np.float32)
    other_embeddings = np.asarray(other_embeddings, dtype=np.float32)
    n_anchor = int(anchors.shape[0])
    n_other = int(other_embeddings.shape[0])
    if n_anchor <= 0 or n_other <= 0:
        return np.asarray([], dtype=np.float32), 0
    kk = max(1, int(k))
    rng = np.random.default_rng(int(rng_seed))
    replace = n_other < kk
    if replace:
        sampled = rng.choice(n_other, size=(n_anchor, kk), replace=True)
    else:
        sampled = np.stack([rng.choice(n_other, size=kk, replace=False) for _ in range(n_anchor)], axis=0)
    sampled_embeddings = other_embeddings[sampled]
    diff = sampled_embeddings - anchors[:, None, :]
    distances = np.linalg.norm(diff, axis=2)
    return distances.mean(axis=1).astype(np.float32, copy=False), int(n_anchor * kk)


# Intra/inter-class data geometry metrics


def _compute_embedding_neighborhood_geometry(
    embeddings_by_class: dict[int, np.ndarray],
    class_names: list[str],
    dataset_key: str,
    *,
    use_train: bool,
    backend: dict[str, Any],
    density_k: int = 10,
    purity_ks: tuple[int, ...] = (5, 10, 20),
    margin_k: int = 10,
    margin_anchor_samples_per_class: int = 128,
    margin_rng_seed: int = 0,
    knn_chunk_size: int = 512,
    include_intrinsic_dimension: bool = True,
    family: str = "semantic_geometry",
    family_label: str = "Semantic geometry",
    scope: str = "embedding_geometry",
    scope_label: str = "Embedding geometry",
    progress_callback=None,
) -> dict[str, list[dict[str, Any]]]:
    class_ids = sorted([int(cid) for cid, emb in embeddings_by_class.items() if int(emb.shape[0]) > 0])
    if not class_ids:
        return {"summary_rows": [], "class_rows": [], "pair_rows": []}

    source_label = _embedding_source_label(backend)
    all_embeddings = np.concatenate([np.asarray(embeddings_by_class[cid], dtype=np.float32) for cid in class_ids], axis=0)
    all_labels = np.concatenate(
        [np.full(int(embeddings_by_class[cid].shape[0]), int(cid), dtype=np.int64) for cid in class_ids],
        axis=0,
    )
    max_k = max([int(density_k)] + [int(k) for k in purity_ks])
    max_k = min(max(1, max_k), max(1, int(all_embeddings.shape[0]) - 1))
    if progress_callback is not None:
        progress_callback(
            dataset_key=dataset_key,
            class_index=-1,
            class_position=0,
            class_total=int(len(class_ids)),
            sample_count=int(all_embeddings.shape[0]),
            stage="geometry",
            stage_label="Embedding geometry",
            source_kind=backend["kind"],
        )
    global_distances, global_indices = _nearest_neighbors_numpy(
        all_embeddings,
        n_neighbors=max_k,
        chunk_size=int(knn_chunk_size),
    )
    global_neighbor_labels = all_labels[global_indices] if global_indices.size else np.zeros((len(all_labels), 0), dtype=np.int64)
    margin_k = max(1, int(margin_k))
    margin_same_mean_by_class = {
        int(cid): _same_class_knn_mean_distances(embeddings_by_class[int(cid)], margin_k, int(knn_chunk_size))
        for cid in class_ids
    }
    margin_anchor_indices_by_class = {
        int(cid): _sample_anchor_indices(
            int(embeddings_by_class[int(cid)].shape[0]),
            int(margin_anchor_samples_per_class),
            (int(margin_rng_seed) * 1009) + (int(cid) * 9173) + len(str(dataset_key)),
        )
        for cid in class_ids
    }

    base_common = {
        "family": family,
        "family_label": family_label,
        "scope": scope,
        "scope_label": scope_label,
        "dataset": dataset_key,
        "dataset_label": _dataset_display_name(dataset_key),
        "split": "train" if use_train else "test",
        "split_label": "Train" if use_train else "Test",
        "source_kind": backend["kind"],
        "source_label": source_label,
    }

    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    global_id = _twonn_intrinsic_dimension(all_embeddings) if include_intrinsic_dimension else None
    if include_intrinsic_dimension and global_id is not None:
        summary_rows.append(
            {
                **base_common,
                "granularity": "dataset",
                "metric_key": "intrinsic_dimension_twonn",
                "metric_label": "Intrinsic dimension (TwoNN)",
                "value_mean": float(global_id),
                "aggregation_count": int(all_embeddings.shape[0]),
            }
        )
    density_cols = global_distances[:, : min(int(density_k), global_distances.shape[1])]
    global_density = density_cols.mean(axis=1) if density_cols.size else np.asarray([], dtype=np.float32)
    density_stats = _distance_summary(global_density)
    summary_rows.append(
        {
            **base_common,
            "granularity": "dataset",
            "metric_key": f"neighborhood_density_k{int(density_k)}",
            "metric_label": f"Neighborhood density (k={int(density_k)})",
            "value_mean": density_stats["mean"],
            "value_std": density_stats["std"],
            "value_min": density_stats["min"],
            "value_max": density_stats["max"],
            "aggregation_count": int(density_stats["count"] or 0),
            "k": int(density_k),
        }
    )
    for k in purity_ks:
        kk = min(int(k), global_neighbor_labels.shape[1])
        if kk <= 0:
            continue
        purity = (global_neighbor_labels[:, :kk] == all_labels[:, None]).mean(axis=1)
        purity_stats = _distance_summary(purity)
        summary_rows.append(
            {
                **base_common,
                "granularity": "dataset",
                "metric_key": f"neighborhood_purity_k{int(k)}",
                "metric_label": f"Neighborhood purity (k={int(k)})",
                "value_mean": purity_stats["mean"],
                "value_std": purity_stats["std"],
                "value_min": purity_stats["min"],
                "value_max": purity_stats["max"],
                "aggregation_count": int(purity_stats["count"] or 0),
                "k": int(k),
            }
        )
        offset = 0
        for class_idx in class_ids:
            n_class = int(embeddings_by_class[int(class_idx)].shape[0])
            class_slice = slice(offset, offset + n_class)
            offset += n_class
            class_neighbor_labels = global_neighbor_labels[class_slice, :kk]
            class_name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
            for other_idx in class_ids:
                if int(other_idx) == int(class_idx):
                    continue
                other_name = class_names[other_idx] if other_idx < len(class_names) else f"class_{other_idx}"
                other_share = (class_neighbor_labels == int(other_idx)).mean(axis=1)
                share_stats = _distance_summary(other_share)
                if share_stats["mean"] is None:
                    continue
                pair_rows.append(
                    {
                        **base_common,
                        "granularity": "class_pair",
                        "metric_key": f"neighborhood_neighbor_share_k{int(k)}",
                        "metric_label": f"Neighborhood neighbor share (k={int(k)})",
                        "class_index": int(class_idx),
                        "class_name": class_name,
                        "class_label": f"{class_idx}: {class_name}",
                        "other_class_index": int(other_idx),
                        "other_class_name": other_name,
                        "other_class_label": f"{other_idx}: {other_name}",
                        "value_mean": share_stats["mean"],
                        "value_std": share_stats["std"],
                        "value_min": share_stats["min"],
                        "value_max": share_stats["max"],
                        "aggregation_count": int(share_stats["count"] or 0),
                        "sample_count": int(n_class),
                        "k": int(k),
                    }
                )

    margin_class_values: dict[int, list[float]] = {int(cid): [] for cid in class_ids}
    margin_global_values: list[float] = []
    margin_global_counts: list[int] = []
    for pos_i, class_idx in enumerate(class_ids):
        class_name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
        anchor_indices = margin_anchor_indices_by_class[int(class_idx)]
        if anchor_indices.size == 0:
            continue
        anchor_embeddings = np.asarray(embeddings_by_class[int(class_idx)], dtype=np.float32)[anchor_indices]
        same_distances = np.asarray(margin_same_mean_by_class[int(class_idx)], dtype=np.float32)[anchor_indices]
        valid_same = np.isfinite(same_distances)
        if not bool(valid_same.any()):
            continue
        anchor_embeddings = anchor_embeddings[valid_same]
        same_distances = same_distances[valid_same]
        for pos_j, other_idx in enumerate(class_ids):
            if int(other_idx) == int(class_idx):
                continue
            other_name = class_names[other_idx] if other_idx < len(class_names) else f"class_{other_idx}"
            other_distances, sampled_distance_count = _random_other_class_mean_distances(
                anchor_embeddings,
                embeddings_by_class[int(other_idx)],
                k=int(margin_k),
                rng_seed=(
                    (int(margin_rng_seed) * 1_000_003)
                    + (int(class_idx) * 9_176)
                    + (int(other_idx) * 6_367)
                    + len(str(dataset_key))
                    + pos_i
                    + pos_j
                ),
            )
            if other_distances.size == 0:
                continue
            pair_margin = other_distances - same_distances[: other_distances.size]
            pair_stats = _distance_summary(pair_margin)
            pair_mean = pair_stats["mean"]
            if pair_mean is None:
                continue
            pair_rows.append(
                {
                    **base_common,
                    "granularity": "class_pair",
                    "metric_key": f"class_margin_other_minus_same_k{int(margin_k)}",
                    "metric_label": f"Mean class margin (other - same, k={int(margin_k)})",
                    "class_index": int(class_idx),
                    "class_name": class_name,
                    "class_label": f"{class_idx}: {class_name}",
                    "other_class_index": int(other_idx),
                    "other_class_name": other_name,
                    "other_class_label": f"{other_idx}: {other_name}",
                    "value_mean": float(pair_mean),
                    "value_std": pair_stats["std"],
                    "value_min": pair_stats["min"],
                    "value_max": pair_stats["max"],
                    "aggregation_count": int(pair_stats["count"] or 0),
                    "sample_count": int(anchor_embeddings.shape[0]),
                    "sampled_distance_count": int(sampled_distance_count),
                    "k": int(margin_k),
                    "margin_direction": "other_minus_same",
                }
            )
            margin_class_values[int(class_idx)].append(float(pair_mean))
            margin_global_values.append(float(pair_mean))
            margin_global_counts.append(int(pair_stats["count"] or 0))

    margin_global_stats = _distance_summary(np.asarray(margin_global_values, dtype=np.float64))
    summary_rows.append(
        {
            **base_common,
            "granularity": "dataset",
            "metric_key": f"class_margin_other_minus_same_k{int(margin_k)}",
            "metric_label": f"Mean class margin (other - same, k={int(margin_k)})",
            "value_mean": margin_global_stats["mean"],
            "value_std": margin_global_stats["std"],
            "value_min": margin_global_stats["min"],
            "value_max": margin_global_stats["max"],
            "aggregation_count": int(sum(margin_global_counts)),
            "pair_count": int(margin_global_stats["count"] or 0),
            "k": int(margin_k),
            "margin_anchor_samples_per_class": int(margin_anchor_samples_per_class),
            "margin_direction": "other_minus_same",
        }
    )

    class_rows: list[dict[str, Any]] = []
    offset = 0
    for pos, class_idx in enumerate(class_ids, start=1):
        embs = embeddings_by_class[class_idx]
        n_class = int(embs.shape[0])
        class_slice = slice(offset, offset + n_class)
        offset += n_class
        class_name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
        if progress_callback is not None:
            progress_callback(
                dataset_key=dataset_key,
                class_index=int(class_idx),
                class_position=int(pos),
                class_total=int(len(class_ids)),
                sample_count=int(n_class),
                stage="geometry",
                stage_label="Embedding geometry",
                source_kind=backend["kind"],
            )
        base = {
            **base_common,
            "granularity": "class",
            "class_index": int(class_idx),
            "class_name": class_name,
            "class_label": f"{class_idx}: {class_name}",
            "sample_count": int(n_class),
        }
        class_id = _twonn_intrinsic_dimension(embs) if include_intrinsic_dimension else None
        if include_intrinsic_dimension and class_id is not None:
            class_rows.append(
                {
                    **base,
                    "metric_key": "intrinsic_dimension_twonn",
                    "metric_label": "Intrinsic dimension (TwoNN)",
                    "value_mean": float(class_id),
                    "aggregation_count": int(n_class),
                }
            )
        class_density = global_density[class_slice] if global_density.size else np.asarray([], dtype=np.float32)
        class_density_stats = _distance_summary(class_density)
        class_rows.append(
            {
                **base,
                "metric_key": f"neighborhood_density_k{int(density_k)}",
                "metric_label": f"Neighborhood density (k={int(density_k)})",
                "value_mean": class_density_stats["mean"],
                "value_std": class_density_stats["std"],
                "value_min": class_density_stats["min"],
                "value_max": class_density_stats["max"],
                "aggregation_count": int(class_density_stats["count"] or 0),
                "k": int(density_k),
            }
        )
        for k in purity_ks:
            kk = min(int(k), global_neighbor_labels.shape[1])
            if kk <= 0:
                continue
            class_neighbor_labels = global_neighbor_labels[class_slice, :kk]
            class_labels = all_labels[class_slice]
            class_purity = (class_neighbor_labels == class_labels[:, None]).mean(axis=1)
            class_purity_stats = _distance_summary(class_purity)
            class_rows.append(
                {
                    **base,
                    "metric_key": f"neighborhood_purity_k{int(k)}",
                    "metric_label": f"Neighborhood purity (k={int(k)})",
                    "value_mean": class_purity_stats["mean"],
                    "value_std": class_purity_stats["std"],
                    "value_min": class_purity_stats["min"],
                    "value_max": class_purity_stats["max"],
                    "aggregation_count": int(class_purity_stats["count"] or 0),
                    "k": int(k),
                }
            )
        class_margin_stats = _distance_summary(np.asarray(margin_class_values.get(int(class_idx), []), dtype=np.float64))
        class_rows.append(
            {
                **base,
                "metric_key": f"class_margin_other_minus_same_k{int(margin_k)}",
                "metric_label": f"Mean class margin (other - same, k={int(margin_k)})",
                "value_mean": class_margin_stats["mean"],
                "value_std": class_margin_stats["std"],
                "value_min": class_margin_stats["min"],
                "value_max": class_margin_stats["max"],
                "aggregation_count": int(class_margin_stats["count"] or 0),
                "k": int(margin_k),
                "margin_anchor_samples_per_class": int(margin_anchor_samples_per_class),
                "margin_direction": "other_minus_same",
            }
        )
    return {"summary_rows": summary_rows, "class_rows": class_rows, "pair_rows": pair_rows}


def compute_semantic_geometric_metrics(
    datadir: Path,
    dataset_key: str,
    *,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
    backend: dict[str, Any],
    density_k: int = 10,
    purity_ks: tuple[int, ...] = (5, 10, 20),
    margin_k: int = 10,
    margin_anchor_samples_per_class: int = 128,
    margin_rng_seed: int = 0,
    knn_chunk_size: int = 512,
    include_intrinsic_dimension: bool | None = None,
    progress_callback=None,
) -> dict[str, list[dict[str, Any]]]:
    class_names, arrays_by_class = _load_class_image_arrays(
        dataset_key,
        datadir,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
    )
    embeddings_by_class = _encode_image_arrays_with_backend(arrays_by_class, backend, dataset_key, batch_size)
    include_intrinsic = True if include_intrinsic_dimension is None else bool(include_intrinsic_dimension)
    return _compute_embedding_neighborhood_geometry(
        embeddings_by_class,
        class_names,
        dataset_key,
        use_train=use_train,
        backend=backend,
        density_k=density_k,
        purity_ks=purity_ks,
        margin_k=margin_k,
        margin_anchor_samples_per_class=margin_anchor_samples_per_class,
        margin_rng_seed=margin_rng_seed,
        knn_chunk_size=knn_chunk_size,
        include_intrinsic_dimension=include_intrinsic,
        family="semantic_geometry",
        family_label="Semantic geometry",
        scope="embedding_geometry",
        scope_label="Embedding geometry",
        progress_callback=progress_callback,
    )


def compute_image_geometric_metrics(
    datadir: Path,
    dataset_key: str,
    *,
    use_train: bool,
    max_images_per_class: int,
    density_k: int = 10,
    purity_ks: tuple[int, ...] = (5, 10, 20),
    margin_k: int = 10,
    margin_anchor_samples_per_class: int = 128,
    margin_rng_seed: int = 0,
    knn_chunk_size: int = 512,
    progress_callback=None,
) -> dict[str, list[dict[str, Any]]]:
    class_names, arrays_by_class = _load_class_image_arrays(
        dataset_key,
        datadir,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
    )
    embeddings_by_class = {
        int(cid): (np.asarray(arr, dtype=np.float32).reshape(int(arr.shape[0]), -1) / 255.0)
        for cid, arr in arrays_by_class.items()
        if int(arr.shape[0]) > 0
    }
    return _compute_embedding_neighborhood_geometry(
        embeddings_by_class,
        class_names,
        dataset_key,
        use_train=use_train,
        backend={"kind": "image", "source_label": "Image space"},
        density_k=density_k,
        purity_ks=purity_ks,
        margin_k=margin_k,
        margin_anchor_samples_per_class=margin_anchor_samples_per_class,
        margin_rng_seed=margin_rng_seed,
        knn_chunk_size=knn_chunk_size,
        include_intrinsic_dimension=True,
        family="image_geometry",
        family_label="Image geometry",
        scope="image_geometry",
        scope_label="Image geometry",
        progress_callback=progress_callback,
    )


# Intra-class data spread metrics


def compute_semantic_within_class_diversity(
    datadir: Path,
    dataset_key: str,
    *,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
    backend: dict[str, Any],
    pairwise_target_samples: int = 500,
    pairwise_rng_seed: int = 0,
    pairwise_chunk_size: int = 512,
    progress_callback=None,
) -> list[dict[str, Any]]:
    class_names, arrays_by_class = _load_class_image_arrays(
        dataset_key,
        datadir,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
    )
    embeddings_by_class = _encode_image_arrays_with_backend(arrays_by_class, backend, dataset_key, batch_size)
    rows: list[dict[str, Any]] = []
    source_label = _embedding_source_label(backend)
    class_ids = sorted(embeddings_by_class)
    for pos, class_idx in enumerate(class_ids, start=1):
        embs = embeddings_by_class[class_idx]
        if embs.shape[0] < 2:
            continue
        if progress_callback is not None:
            progress_callback(
                dataset_key=dataset_key,
                class_index=int(class_idx),
                class_position=int(pos),
                class_total=int(len(class_ids)),
                sample_count=int(embs.shape[0]),
                stage="within",
                stage_label="Within class",
                source_kind=backend["kind"],
        )
        euc = _euclidean_distance_to_centroid(embs)
        ang = _angular_distance_to_centroid(embs)
        pairwise_euc, pairwise_ang, pairwise_projection, pairwise_count = _within_class_sampled_pairwise_embedding_scores(
            embs,
            sample_size=int(pairwise_target_samples),
            rng_seed=(int(pairwise_rng_seed) * 1009) + (int(class_idx) * 37) + len(str(dataset_key)),
            chunk_size=int(pairwise_chunk_size),
        )
        local_euc, local_count = _within_class_local_neighbor_embedding_scores(
            embs,
            n_neighbors=10,
            chunk_size=int(pairwise_chunk_size),
        )
        class_name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
        base = {
            "family": "semantic",
            "family_label": "Semantic",
            "scope": "within_class",
            "scope_label": "Within class",
            "dataset": dataset_key,
            "dataset_label": _dataset_display_name(dataset_key),
            "split": "train" if use_train else "test",
            "split_label": "Train" if use_train else "Test",
            "class_index": int(class_idx),
            "class_name": class_name,
            "class_label": f"{class_idx}: {class_name}",
            "sample_count": int(embs.shape[0]),
            "source_kind": backend["kind"],
            "source_label": source_label,
        }
        rows.extend(
            [
                {
                    **base,
                    "metric_key": "semantic_euclidean_to_centroid",
                    "metric_label": "Semantic Euclidean to centroid",
                    "value_sum": float(euc.sum()),
                    "value_mean": float(euc.mean()),
                    "aggregation_count": int(euc.shape[0]),
                },
                {
                    **base,
                    "metric_key": "semantic_angular_to_centroid",
                    "metric_label": "Semantic angular to centroid",
                    "value_sum": float(ang.sum()),
                    "value_mean": float(ang.mean()),
                    "aggregation_count": int(ang.shape[0]),
                },
                {
                    **base,
                    "metric_key": "semantic_pairwise_euclidean",
                    "metric_label": "Global intra-class spread",
                    "value_sum": float(pairwise_euc * pairwise_count),
                    "value_mean": float(pairwise_euc),
                    "aggregation_count": int(pairwise_count),
                    "pairwise_target_samples": int(pairwise_target_samples),
                },
                {
                    **base,
                    "metric_key": "semantic_local_nn_euclidean",
                    "metric_label": "Local intra-class spread",
                    "value_sum": float(local_euc * local_count),
                    "value_mean": float(local_euc),
                    "aggregation_count": int(local_count),
                    "local_neighbor_k": 10,
                },
                {
                    **base,
                    "metric_key": "semantic_pairwise_angular",
                    "metric_label": "Semantic sampled pairwise angular",
                    "value_sum": float(pairwise_ang * pairwise_count),
                    "value_mean": float(pairwise_ang),
                    "aggregation_count": int(pairwise_count),
                    "pairwise_target_samples": int(pairwise_target_samples),
                },
                {
                    **base,
                    "metric_key": "semantic_pairwise_projection",
                    "metric_label": "Semantic sampled pairwise projection score",
                    "value_sum": float(pairwise_projection * pairwise_count),
                    "value_mean": float(pairwise_projection),
                    "aggregation_count": int(pairwise_count),
                    "pairwise_target_samples": int(pairwise_target_samples),
                },
            ]
        )
    return rows


# Inter-class data distance metrics


def compute_semantic_inter_class_diversity(
    datadir: Path,
    dataset_key: str,
    *,
    use_train: bool,
    max_images_per_class: int,
    batch_size: int,
    backend: dict[str, Any],
    anchor_class_ids: list[int] | None = None,
    candidate_class_ids: list[int] | None = None,
    pairwise_target_samples: int = 250,
    pairwise_rng_seed: int = 0,
    pairwise_chunk_size: int = 512,
    extra_class_embeddings: dict[int, np.ndarray] | None = None,
    extra_class_names: dict[int, str] | None = None,
    progress_callback=None,
) -> dict[str, list[dict[str, Any]]]:
    class_names, arrays_by_class = _load_class_image_arrays(
        dataset_key,
        datadir,
        use_train=use_train,
        max_images_per_class=max_images_per_class,
    )
    embeddings_by_class = _encode_image_arrays_with_backend(arrays_by_class, backend, dataset_key, batch_size)
    extra_class_embeddings = extra_class_embeddings or {}
    extra_class_names = extra_class_names or {}
    for extra_class_idx, extra_emb in extra_class_embeddings.items():
        emb = np.asarray(extra_emb, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        elif emb.ndim == 0:
            emb = emb.reshape(1, 1)
        embeddings_by_class[int(extra_class_idx)] = emb
    class_ids = sorted([cid for cid, emb in embeddings_by_class.items() if emb.shape[0] > 0])
    anchor_ids = sorted(int(x) for x in (anchor_class_ids if anchor_class_ids is not None else class_ids) if int(x) in class_ids)
    candidate_ids = sorted(int(x) for x in (candidate_class_ids if candidate_class_ids is not None else class_ids) if int(x) in class_ids)
    class_pos = {int(cid): pos for pos, cid in enumerate(class_ids)}
    centroids = np.stack([embeddings_by_class[cid].mean(axis=0) for cid in class_ids], axis=0)
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    cos = (centroids @ centroids.T) / np.maximum(norms @ norms.T, 1e-12)
    cos = np.clip(cos, -1.0, 1.0)
    angular = np.arccos(cos)
    diffs = centroids[:, None, :] - centroids[None, :, :]
    euclidean = np.linalg.norm(diffs, axis=-1)
    source_label = _embedding_source_label(backend)
    classifier_weight_by_class = backend.get("classifier_weight_by_class") if isinstance(backend, dict) else None
    if not isinstance(classifier_weight_by_class, dict):
        classifier_weight_by_class = {}
    support_indices = _semantic_pairwise_support_indices(
        class_ids,
        embeddings_by_class,
        sample_size=int(pairwise_target_samples),
        rng_seed=int(pairwise_rng_seed),
    )

    pair_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for pos_i, class_idx in enumerate(anchor_ids):
        i = class_pos[int(class_idx)]
        class_name = extra_class_names.get(int(class_idx)) if int(class_idx) in extra_class_names else (
            class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
        )
        if progress_callback is not None:
            progress_callback(
                dataset_key=dataset_key,
                class_index=int(class_idx),
                class_position=int(pos_i + 1),
                class_total=int(len(anchor_ids)),
                sample_count=int(embeddings_by_class[class_idx].shape[0]),
                stage="inter",
                stage_label="Inter class",
                source_kind=backend["kind"],
            )
        base = {
            "family": "semantic",
            "family_label": "Semantic",
            "scope": "inter_class",
            "scope_label": "Inter class",
            "dataset": dataset_key,
            "dataset_label": _dataset_display_name(dataset_key),
            "split": "train" if use_train else "test",
            "split_label": "Train" if use_train else "Test",
            "class_index": int(class_idx),
            "class_name": class_name,
            "class_label": f"{class_idx}: {class_name}",
            "sample_count": int(embeddings_by_class[class_idx].shape[0]),
            "source_kind": backend["kind"],
            "source_label": source_label,
        }
        compare_positions = [class_pos[int(cid)] for cid in candidate_ids if int(cid) != int(class_idx)]
        centroid_euc_vals: list[float] = []
        centroid_ang_vals: list[float] = []
        centroid_projection_vals: list[float] = []
        classifier_weight_projection_vals: list[float] = []
        pairwise_euc_vals: list[float] = []
        pairwise_ang_vals: list[float] = []
        pairwise_projection_vals: list[float] = []
        neighbors = []
        for other_idx in candidate_ids:
            if int(other_idx) == int(class_idx):
                continue
            j = class_pos[int(other_idx)]
            other_name = extra_class_names.get(int(other_idx)) if int(other_idx) in extra_class_names else (
                class_names[other_idx] if other_idx < len(class_names) else f"class_{other_idx}"
            )
            centroid_euc = float(euclidean[i, j])
            centroid_ang = float(angular[i, j])
            centroid_projection = float(centroids[i] @ centroids[j])
            weight_i = classifier_weight_by_class.get(int(class_idx))
            weight_j = classifier_weight_by_class.get(int(other_idx))
            classifier_weight_projection = None
            if weight_i is not None and weight_j is not None:
                weight_i = np.asarray(weight_i, dtype=np.float32)
                weight_j = np.asarray(weight_j, dtype=np.float32)
                if weight_i.shape == weight_j.shape:
                    classifier_weight_projection = float(weight_i @ weight_j)
            pairwise_euc, pairwise_ang, pairwise_projection, pairwise_count = _symmetric_sampled_pairwise_embedding_scores(
                embeddings_by_class[int(class_idx)],
                embeddings_by_class[int(other_idx)],
                support_indices[int(class_idx)],
                support_indices[int(other_idx)],
                chunk_size=int(pairwise_chunk_size),
            )
            centroid_euc_vals.append(centroid_euc)
            centroid_ang_vals.append(centroid_ang)
            centroid_projection_vals.append(centroid_projection)
            if classifier_weight_projection is not None:
                classifier_weight_projection_vals.append(float(classifier_weight_projection))
            pairwise_euc_vals.append(float(pairwise_euc))
            pairwise_ang_vals.append(float(pairwise_ang))
            pairwise_projection_vals.append(float(pairwise_projection))
            pair_row = {
                **base,
                "other_class_index": int(other_idx),
                "other_class_name": other_name,
                "other_class_label": f"{other_idx}: {other_name}",
                "euclidean_distance": centroid_euc,
                "angular_distance": centroid_ang,
                "centroid_projection_score": centroid_projection,
                "pairwise_euclidean_distance": float(pairwise_euc),
                "pairwise_angular_distance": float(pairwise_ang),
                "pairwise_projection_score": float(pairwise_projection),
                "pairwise_target_samples": int(pairwise_target_samples),
                "pairwise_distance_count": int(pairwise_count),
            }
            if classifier_weight_projection is not None:
                pair_row["classifier_weight_projection_score"] = float(classifier_weight_projection)
            pair_rows.append(pair_row)
            neighbors.append((j, centroid_euc, centroid_ang))
        summary_items = [
            {
                    **base,
                    "metric_key": "semantic_inter_euclidean",
                    "metric_label": "Inter-class centroid Euclidean",
                    "value_mean": float(np.mean(centroid_euc_vals)) if centroid_euc_vals else 0.0,
                    "value_sum": float(np.sum(centroid_euc_vals)) if centroid_euc_vals else 0.0,
            },
            {
                    **base,
                    "metric_key": "semantic_inter_angular",
                    "metric_label": "Inter-class centroid angular",
                    "value_mean": float(np.mean(centroid_ang_vals)) if centroid_ang_vals else 0.0,
                    "value_sum": float(np.sum(centroid_ang_vals)) if centroid_ang_vals else 0.0,
            },
            {
                    **base,
                    "metric_key": "semantic_inter_centroid_projection",
                    "metric_label": "Inter-class centroid projection score",
                    "value_mean": float(np.mean(centroid_projection_vals)) if centroid_projection_vals else 0.0,
                    "value_sum": float(np.sum(centroid_projection_vals)) if centroid_projection_vals else 0.0,
            },
        ]
        if classifier_weight_projection_vals:
            summary_items.append(
                {
                    **base,
                    "metric_key": "semantic_inter_classifier_weight_projection",
                    "metric_label": "Inter-class classifier weight projection score",
                    "value_mean": float(np.mean(classifier_weight_projection_vals)),
                    "value_sum": float(np.sum(classifier_weight_projection_vals)),
                }
            )
        summary_items.extend(
            [
                {
                    **base,
                    "metric_key": "semantic_inter_pairwise_euclidean",
                    "metric_label": "Inter-class sampled pairwise Euclidean",
                    "value_mean": float(np.mean(pairwise_euc_vals)) if pairwise_euc_vals else 0.0,
                    "value_sum": float(np.sum(pairwise_euc_vals)) if pairwise_euc_vals else 0.0,
                    "pairwise_target_samples": int(pairwise_target_samples),
                },
                {
                    **base,
                    "metric_key": "semantic_inter_pairwise_angular",
                    "metric_label": "Inter-class sampled pairwise angular",
                    "value_mean": float(np.mean(pairwise_ang_vals)) if pairwise_ang_vals else 0.0,
                    "value_sum": float(np.sum(pairwise_ang_vals)) if pairwise_ang_vals else 0.0,
                    "pairwise_target_samples": int(pairwise_target_samples),
                },
                {
                    **base,
                    "metric_key": "semantic_inter_pairwise_projection",
                    "metric_label": "Inter-class sampled pairwise projection score",
                    "value_mean": float(np.mean(pairwise_projection_vals)) if pairwise_projection_vals else 0.0,
                    "value_sum": float(np.sum(pairwise_projection_vals)) if pairwise_projection_vals else 0.0,
                    "pairwise_target_samples": int(pairwise_target_samples),
                },
            ]
        )
        summary_rows.extend(summary_items)
        neighbors.sort(key=lambda x: x[1])
        for rank, (j, euc_v, ang_v) in enumerate(neighbors[:10], start=1):
            other_idx = class_ids[j]
            other_name = extra_class_names.get(int(other_idx)) if int(other_idx) in extra_class_names else (
                class_names[other_idx] if other_idx < len(class_names) else f"class_{other_idx}"
            )
            ranking_rows.append(
                {
                    **base,
                    "rank": int(rank),
                    "other_class_index": int(other_idx),
                    "other_class_name": other_name,
                    "other_class_label": f"{other_idx}: {other_name}",
                    "euclidean_distance": float(euc_v),
                    "angular_distance": float(ang_v),
                }
            )
    return {
        "summary_rows": summary_rows,
        "pair_rows": pair_rows,
        "ranking_rows": ranking_rows,
    }
