import os
import json
import numpy as np
import torch
import torch.utils.data as data
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.datasets import MNIST, CIFAR10, CIFAR100, SVHN, FashionMNIST, EMNIST
from PIL import Image
import torchvision
import logging
import copy
from pathlib import Path

from dataloading.imagenet_manifest import (
    imagenet_classes_for_pool,
    normalize_imagenet_pool,
    resolve_imagenet_data_pool,
)

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')

# CIFAR-100 fine labels in coarse superclasses ``vehicles_1`` and ``vehicles_2`` (official meta).
# Kept for compatibility with older result interpretation, but the ``cifar10-100`` test pool now
# includes these classes.
# Fine names: bicycle, bus, lawn_mower, motorcycle, pickup_truck, rocket, streetcar, tank, tractor, train.
CIFAR100_VEHICLE_OVERLAP_FINE_INDICES = frozenset({8, 13, 41, 48, 58, 69, 81, 85, 89, 90})

def mkdirs(dirpath):
    try:
        os.makedirs(dirpath)
    except Exception as _:
        pass

def accimage_loader(path):
    try:
        return Image.open(path).convert('RGB')
    except IOError:
        print(f"Error: Unable to load image at {path}")
        raise

def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')

def default_loader(path):
    from torchvision import get_image_backend
    if get_image_backend() == 'accimage':
        return accimage_loader(path)
    else:
        return pil_loader(path)

class MNIST_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        # Don't pass transforms here - we'll apply them manually in __getitem__
        mnist_dataobj = datasets.MNIST(self.root, train=self.train, transform=None, target_transform=None, download=self.download)

        data = mnist_dataobj.data.numpy()
        target = np.array(mnist_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            # Convert numpy array to PIL Image before applying transforms
            img = Image.fromarray(img, mode='L')  # 'L' mode for grayscale
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class FashionMNIST_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        # Don't pass transforms here - we'll apply them manually in __getitem__
        fashion_mnist_dataobj = datasets.FashionMNIST(self.root, train=self.train, transform=None, target_transform=None, download=self.download)

        data = fashion_mnist_dataobj.data.numpy()
        target = np.array(fashion_mnist_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            # Convert numpy array to PIL Image before applying transforms
            img = Image.fromarray(img, mode='L')  # 'L' mode for grayscale
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class EMNISTLetters_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=False, transform=None, target_transform=None, download=False,
                 target_start=10):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download
        self.target_start = int(target_start)

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        emnist_dataobj = EMNIST(
            self.root,
            split="letters",
            train=self.train,
            transform=None,
            target_transform=None,
            download=self.download,
        )

        data = emnist_dataobj.data.numpy()
        target = np.array(emnist_dataobj.targets)
        # Torchvision EMNIST letters are labelled 1..26. Hybrid MNIST+EMNIST
        # keeps letters disjoint at 10..35; standalone EMNIST uses 0..25.
        target = target - 1 + self.target_start

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        img = Image.fromarray(img, mode='L').transpose(Image.Transpose.TRANSPOSE)
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class EMNISTLettersStandalone_truncated(EMNISTLetters_truncated):
    def __init__(self, *args, **kwargs):
        kwargs["target_start"] = 0
        super().__init__(*args, **kwargs)

class CIFAR10_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR10(self.root, self.train, self.transform, self.target_transform, self.download)

        data = cifar_dataobj.data
        target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def truncate_channel(self, index):
        for i in range(index.shape[0]):
            gs_index = index[i]
            self.data[gs_index, :, :, 1] = 0.0
            self.data[gs_index, :, :, 2] = 0.0

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class SVHN_custom(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        if self.train is True:
            svhn_dataobj = SVHN(self.root, 'train', self.transform, self.target_transform, self.download)
            data = svhn_dataobj.data
            target = svhn_dataobj.labels
        else:
            svhn_dataobj = SVHN(self.root, 'test', self.transform, self.target_transform, self.download)
            data = svhn_dataobj.data
            target = svhn_dataobj.labels

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target


    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        img = Image.fromarray(np.transpose(img, (1, 2, 0)))

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class CIFAR100_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR100(self.root, self.train, self.transform, self.target_transform, self.download)

        if torchvision.__version__ == '0.2.1':
            print(f"\n\n\nin if statement\n\n\n")
            if self.train:
                data, target = cifar_dataobj.train_data, np.array(cifar_dataobj.train_labels)
            else:
                data, target = cifar_dataobj.test_data, np.array(cifar_dataobj.test_labels)
        else:
            data = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class TinyImageNet_truncated(Dataset):
    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        # Set image folder path
        subfolder = "train" if train else "val"
        self.dataset = datasets.ImageFolder(root=os.path.join(root, subfolder))

        # Full data and labels
        self.data = self.dataset.samples  # List of (image_path, label) tuples
        self.dataidxs = None

        if dataidxs is not None:
            idx_arr = np.asarray(dataidxs, dtype=np.int64)
            self.dataidxs = idx_arr
            self.data = [self.dataset.samples[int(i)] for i in idx_arr]

    def __getitem__(self, index):
        img_path, target = self.data[index]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class ImageNetSubset(Dataset):
    INDEX_DIRNAME = "indices"
    CANONICAL_POOL = "canonical"
    CANONICAL_STORAGE_POOL = "v1000"

    def __init__(self, root, split, pool="v1000", dataidxs=None, transform=None, target_transform=None):
        self.root = Path(root)
        self.split = str(split)
        self.pool = normalize_imagenet_pool(pool)
        self.transform = transform
        self.target_transform = target_transform
        self.dataidxs = None
        samples, sample_ids = self._load_samples()
        canonical_row_by_id = self._canonical_train_row_by_id() if self.split == "train" else {}
        canonical_rows = [canonical_row_by_id.get(sid, -1) for sid in sample_ids]
        if dataidxs is not None:
            idx_arr = np.asarray(dataidxs, dtype=np.int64)
            self.local_dataidxs = idx_arr
            canonical_rows = [canonical_rows[int(i)] for i in idx_arr]
            sample_ids = [sample_ids[int(i)] for i in idx_arr]
            self.dataidxs = idx_arr
            samples = [samples[int(i)] for i in idx_arr]
        if self.split == "train":
            self.dataidxs = np.asarray(canonical_rows, dtype=np.int64)
        self.samples = samples
        self.sample_ids = list(sample_ids)
        self.canonical_indices = np.asarray(canonical_rows, dtype=np.int64)
        self.data = samples
        self.target = np.asarray([target for _path, target in samples], dtype=np.int64)
        self.targets = self.target.tolist()

    def _index_path(self, pool: str) -> Path:
        return self.root / self.INDEX_DIRNAME / f"{pool}.json"

    def _storage_root(self) -> Path:
        return self.root / self.CANONICAL_STORAGE_POOL

    def _load_index_entries(self, pool: str, split: str) -> list[dict] | None:
        path = self._index_path(pool)
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = (payload.get("splits") or {}).get(split)
        if entries is None:
            raise ValueError(f"ImageNet index {path} is missing split {split!r}")
        return list(entries)

    @staticmethod
    def _class_id_from_folder(folder_name: str) -> int | None:
        try:
            return int(str(folder_name).split("_", 1)[0])
        except ValueError:
            return None

    def _scan_storage_split(self, split: str) -> tuple[list[tuple[str, int]], list[str]]:
        split_dir = self._storage_root() / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"ImageNet canonical split not found: {split_dir}. "
                "Run scripts/prepare_imagenet_subset.py or scripts/migrate_imagenet_canonical.py first."
            )
        samples: list[tuple[str, int]] = []
        sample_ids: list[str] = []
        for folder in sorted(split_dir.iterdir()):
            if not folder.is_dir():
                continue
            class_id = self._class_id_from_folder(folder.name)
            if class_id is None:
                continue
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS:
                    rel = f"{split}/{folder.name}/{path.name}"
                    samples.append((str(path), int(class_id)))
                    sample_ids.append(rel)
        return samples, sample_ids

    def _load_samples(self) -> tuple[list[tuple[str, int]], list[str]]:
        if self.pool == self.CANONICAL_POOL:
            return self._scan_storage_split(self.split)
        entries = self._load_index_entries(self.pool, self.split)
        if entries is None:
            split_dir = self.root / self.pool / self.split
            if not split_dir.is_dir():
                raise FileNotFoundError(
                    f"ImageNet subset split not found: {split_dir}. "
                    "Run scripts/prepare_imagenet_subset.py first."
                )
            samples: list[tuple[str, int]] = []
            sample_ids: list[str] = []
            folder_to_id = {spec.folder: int(spec.class_id) for spec in imagenet_classes_for_pool(self.pool)}
            for folder in sorted(split_dir.iterdir()):
                if not folder.is_dir():
                    continue
                class_id = folder_to_id.get(folder.name)
                if class_id is None:
                    class_id = self._class_id_from_folder(folder.name)
                    if class_id is None:
                        continue
                for path in sorted(folder.iterdir()):
                    if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS:
                        rel = f"{self.split}/{folder.name}/{path.name}"
                        samples.append((str(path), int(class_id)))
                        sample_ids.append(rel)
            return samples, sample_ids
        samples = []
        sample_ids = []
        for entry in entries:
            rel = str(entry["sample_id"]).replace("\\", "/")
            path = self._storage_root() / rel
            if not path.is_file():
                raise FileNotFoundError(f"ImageNet canonical sample not found for {self.pool}: {path}")
            class_id = int(entry.get("class_id", self._class_id_from_folder(Path(rel).parent.name)))
            samples.append((str(path), class_id))
            sample_ids.append(rel)
        return samples, sample_ids

    def _canonical_train_row_by_id(self) -> dict[str, int]:
        entries = self._load_index_entries(self.CANONICAL_POOL, "train")
        if entries is not None:
            return {str(entry["sample_id"]).replace("\\", "/"): i for i, entry in enumerate(entries)}
        _samples, sample_ids = self._scan_storage_split("train")
        return {sid: i for i, sid in enumerate(sample_ids)}

    def __getitem__(self, index):
        img_path, target = self.samples[index]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __len__(self):
        return len(self.samples)


def _image_size_for_dataset(dataset):
    if dataset in ('svhn', 'cifar10', 'cifar100', 'cifar10-100', 'cifar10+cifar100', 'tiny-imagenet'):
        return 32
    if dataset == 'imagenet':
        return 64
    if dataset in ('mnist', 'mnist-emnist', 'mnist+emnist', 'emnist', 'fashion-mnist'):
        return 28
    return 32


class _DatasetWithGlobalTrainIndex(Dataset):
    """Appends **global** training index for OpenMix bank rows (full-train bank, one file per dataset)."""

    def __init__(self, base):
        self._base = base
        udx = getattr(base, "dataidxs", None)
        self._global_map = None if udx is None else np.asarray(udx, dtype=np.int64)

    def __getitem__(self, index):
        item = self._base[index]
        gid = int(self._global_map[index]) if self._global_map is not None else int(index)
        if isinstance(item, (tuple, list)) and len(item) == 3:
            x_orig, x_aug, y = item
            return x_orig, x_aug, y, gid
        x, y = item
        return x, y, gid

    def __len__(self):
        return len(self._base)


def _copy_dataset_with_transform(ds, aug_transform):
    if isinstance(ds, ConcatDataset):
        return ConcatDataset([_copy_dataset_with_transform(child, aug_transform) for child in ds.datasets])
    aug_ds = copy.copy(ds)
    aug_ds.transform = aug_transform
    return aug_ds


class _TwoViewTrainDataset(Dataset):
    """Returns matched original and positive-augmented views from the same base sample."""

    def __init__(self, orig_ds, aug_source):
        self._orig = orig_ds
        self._aug = aug_source if isinstance(aug_source, Dataset) else _copy_dataset_with_transform(orig_ds, aug_source)
        self.dataidxs = getattr(orig_ds, "dataidxs", None)
        if hasattr(orig_ds, "target"):
            self.target = getattr(orig_ds, "target")
        if hasattr(orig_ds, "targets"):
            self.targets = getattr(orig_ds, "targets")
        if hasattr(orig_ds, "data"):
            self.data = getattr(orig_ds, "data")

    def __getitem__(self, index):
        x_orig, y = self._orig[index]
        x_aug, y_aug = self._aug[index]
        if int(y_aug) != int(y):
            raise RuntimeError(f"Two-view dataset label mismatch at index {index}: {y} vs {y_aug}")
        return x_orig, x_aug, y

    def __len__(self):
        return len(self._orig)


class _KnownClassTargetTransform:
    def __init__(self, class_to_idx, label_offset=0):
        self.class_to_idx = {int(k): int(v) for k, v in dict(class_to_idx).items()}
        self.label_offset = int(label_offset)

    def __call__(self, target):
        return self.class_to_idx[int(target) + self.label_offset]


class _LabelOffsetTransform:
    def __init__(self, label_offset):
        self.label_offset = int(label_offset)

    def __call__(self, target):
        return int(target) + self.label_offset


def _positive_aug_spec(positive_aug):
    spec = str(positive_aug or "").strip().lower()
    if spec.startswith("pair:"):
        return True, spec.split(":", 1)[1].strip() or "duplicate"
    return False, spec


def num_classes_total_for_dataset(dataset: str) -> int:
    """Native label cardinality for known-class validation and full-train OpenMix banks."""
    d = str(dataset).lower()
    if d in ("mnist", "mnist-emnist", "fashion-mnist", "svhn", "cifar10", "cifar10-100"):
        return 10
    if d == "emnist":
        return 26
    if d == "cifar100":
        return 100
    if d == "cifar10+cifar100":
        return 110
    if d == "mnist+emnist":
        return 36
    if d == "tiny-imagenet":
        return 200
    if d == "imagenet":
        return 110
    raise ValueError(f"Unknown dataset for num_classes_total: {dataset}")


def num_eval_label_space_for_dataset(dataset: str) -> int:
    """Max test label index + 1 for OSR evaluation (confusion / unknown rows). Hybrid sets can exceed native class count."""
    d = str(dataset).lower()
    if d == "cifar10-100":
        return 110  # CIFAR-10 test labels 0..9; CIFAR-100 (filtered) remapped to 10..109
    if d == "mnist-emnist":
        return 36  # MNIST test labels 0..9; EMNIST letters remapped to 10..35
    if d == "mnist+emnist":
        return 36
    if d == "cifar10+cifar100":
        return 110
    return num_classes_total_for_dataset(dataset)


def _extract_train_labels(train_ds):
    """Best-effort extraction of class labels from the filtered train dataset."""
    if isinstance(train_ds, ConcatDataset):
        labels = []
        for ds in train_ds.datasets:
            labels.extend(int(ds[i][1]) for i in range(len(ds)))
        return np.asarray(labels, dtype=np.int64)
    if hasattr(train_ds, "target"):
        return np.asarray(getattr(train_ds, "target"))
    if hasattr(train_ds, "targets"):
        return np.asarray(getattr(train_ds, "targets"))
    if hasattr(train_ds, "data"):
        data_attr = getattr(train_ds, "data")
        if isinstance(data_attr, list) and data_attr and isinstance(data_attr[0], (tuple, list)) and len(data_attr[0]) >= 2:
            return np.asarray([int(x[1]) for x in data_attr], dtype=np.int64)
    raise ValueError("Could not extract labels for sampling from train dataset.")


def _build_train_sampler(train_ds, sampling_mode):
    mode = str(sampling_mode or "uniform").strip().lower()
    if mode == "uniform":
        return None
    labels = _extract_train_labels(train_ds)
    unique_labels, counts = np.unique(labels, return_counts=True)
    count_map = {int(c): int(n) for c, n in zip(unique_labels, counts)}
    if mode == "class_balanced":
        sample_weights = np.asarray([1.0 / max(count_map[int(y)], 1) for y in labels], dtype=np.float64)
    elif mode == "class_imbalanced":
        # Favor frequent classes by sampling in proportion to class frequency.
        sample_weights = np.asarray([float(count_map[int(y)]) for y in labels], dtype=np.float64)
    else:
        raise ValueError(
            f"Unsupported sampling mode: {sampling_mode}. "
            "Choose one of: uniform, class_balanced, class_imbalanced."
        )
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def _limit_indices_per_class(candidate_indices, labels, classes, max_per_class, seed=0):
    """Limit a flat index array to at most max_per_class per raw class label."""
    idxs = np.asarray(candidate_indices, dtype=np.int64)
    cap = int(max_per_class or 0)
    if cap <= 0 or idxs.size == 0:
        return idxs
    labels = np.asarray(labels)
    rng = np.random.default_rng(int(seed or 0))
    limited = []
    for cls in classes:
        cls = int(cls)
        cls_all = idxs[labels[idxs] == cls]
        if len(cls_all) <= cap:
            limited.extend(cls_all.tolist())
            continue
        limited.extend(rng.choice(cls_all, size=cap, replace=False).tolist())
    return np.asarray(sorted(limited), dtype=np.int64)


def get_osr_centralized_loaders(dataset, datadir, known_classes, train_bs, test_bs, drop_last=False,
                                positive_aug=None, args=None, return_train_sample_index=False,
                                train_shuffle=True):
    """
    Centralized OSR loaders: train only on known_classes, test on full test set (per dataset).
    For ``cifar10+cifar100``: train on all CIFAR-10 and CIFAR-100 training images (110 classes:
    CIFAR-10 labels 0..9, CIFAR-100 fine labels shifted to 10..109); test is both test sets
    concatenated with the same label mapping. This union mode is mainly used for the class-similarity
    tooling, where one model is trained over all classes so CIFAR-10 and CIFAR-100 embeddings can be
    compared in a shared feature space.
    For ``cifar10-100``: train on CIFAR-10 (``known_classes`` are CIFAR-10 ids 0..9); test is
    selected known-class CIFAR-10 test samples concatenated with all CIFAR-100 test samples
    (labels shifted by +10). Held-out CIFAR-10 classes are excluded. ``mnist-emnist`` follows the
    same protocol: selected known MNIST digits plus all EMNIST letters, excluding held-out digits.
    known_classes: list of original class indices (e.g. [0,1,2,3,4] for first 5 classes).
    Train labels are remapped to 0..len(known_classes)-1. Test labels stay original for evaluation.
    positive_aug: optional transform type for positive (known) samples from methods.augmentations.goodclosedset.get_transform.
      Use 'none' or None for dataset-default transforms only. Options: none, default, pytorch-cifar, ARPL, cgnl, cutout, rand-augment, openhybrid.
    args: optional namespace (e.g. from main) for get_transform(..., args=args) when using rand-augment.
    return_train_sample_index: if True, each train batch is (x, y, idx) with **idx = global** index into
      the full training set (row into the single `..._fulltrain_..._a6.pt` OpenMix bank).
    train_shuffle: shuffle train DataLoader (default True). Set False for deterministic first-batch order (e.g. dashboard viz).
    sampling_mode: uniform (default), class_balanced, class_imbalanced (via args.sampling_mode).
    Returns: train_loader, test_loader, num_known_classes
    """
    dataset = str(dataset or "").strip().lower()
    dataset = {
        "emnist letters": "emnist",
        "emnist_letters": "emnist",
        "emnist-letters": "emnist",
    }.get(dataset, dataset)
    known_classes = np.asarray(known_classes)
    class_to_idx = {int(c): i for i, c in enumerate(known_classes)}
    target_transform_train = _KnownClassTargetTransform(class_to_idx)

    paired_positive_aug, paired_aug_name = _positive_aug_spec(positive_aug)
    use_positive_aug = positive_aug and str(positive_aug).lower() != 'none' and not paired_positive_aug
    transform_test_c100 = None
    transform_train_c100_union = None
    transform_train_emnist_union = None
    if use_positive_aug:
        from methods.augmentations.goodclosedset import get_transform
        image_size = _image_size_for_dataset(dataset)
        ds_key_for_tf = str(dataset).lower()
        if ds_key_for_tf in ("cifar10-100", "cifar10+cifar100"):
            ds_tf = "cifar10"
        elif ds_key_for_tf == "mnist+emnist":
            ds_tf = "mnist-emnist"
        else:
            ds_tf = dataset
        transform_train, transform_test = get_transform(
            positive_aug, image_size=image_size, args=args, dataset=ds_tf
        )
        if str(dataset).lower() == "cifar10+cifar100":
            transform_train_c100_union, _ = get_transform(
                positive_aug, image_size=image_size, args=args, dataset="cifar100"
            )
        if str(dataset).lower() == "mnist+emnist":
            transform_train_emnist_union, _ = get_transform(
                positive_aug, image_size=image_size, args=args, dataset="mnist-emnist"
            )
        if str(dataset).lower() in ("cifar10-100", "cifar10+cifar100"):
            _, transform_test_c100 = get_transform(
                positive_aug, image_size=image_size, args=args, dataset="cifar100"
            )
        if transform_train is None or transform_test is None:
            use_positive_aug = False
            transform_test_c100 = None
        elif str(dataset).lower() in ("cifar10-100", "cifar10+cifar100") and transform_test_c100 is None:
            transform_test_c100 = transform_test
    if not use_positive_aug:
        transform_train = None
        transform_test = None
        transform_test_c100 = None

    if dataset == 'cifar10':
        dl_obj = CIFAR10_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        X_train, y_train, X_test, y_test, _, _ = load_cifar10_data(datadir)
    elif dataset == 'cifar100':
        dl_obj = CIFAR100_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
            ])
            
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
            ])
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
    elif dataset == 'cifar10-100':
        # Train on CIFAR-10 (known); test on CIFAR-10 test + CIFAR-100 test (unknowns, disjoint label space).
        dl_obj = CIFAR10_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test10 = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test100 = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
            ])
        else:
            transform_test10 = transform_test
            transform_test100 = transform_test_c100 if transform_test_c100 is not None else transform_test
        X_train, y_train, X_test, y_test, _, _ = load_cifar10_data(datadir)
        _, _, X_test100, y_test100 = load_cifar100_data(datadir)
    elif dataset == 'cifar10+cifar100':
        # Union dataset for class-similarity tooling: one model over all CIFAR-10 and CIFAR-100 classes.
        if transform_train is None:
            transform_train_c10 = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_train_c100 = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
            ])
            transform_test_c10 = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
            transform_test_c100 = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
            ])
        else:
            transform_train_c10 = transform_train
            transform_train_c100 = (
                transform_train_c100_union
                if transform_train_c100_union is not None
                else transform_train
            )
            transform_test_c10 = transform_test
            transform_test_c100 = transform_test_c100 if transform_test_c100 is not None else transform_test
    elif dataset == 'mnist+emnist':
        # Union dataset for data-diversity tooling: one model over MNIST digits and EMNIST letters.
        if transform_train is None:
            transform_train_mnist = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_train_emnist = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_test_mnist = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_test_emnist = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
        else:
            transform_train_mnist = transform_train
            transform_train_emnist = transform_train_emnist_union if transform_train_emnist_union is not None else transform_train
            transform_test_mnist = transform_test
            transform_test_emnist = transform_test
    elif dataset == 'fashion-mnist':
        dl_obj = FashionMNIST_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        X_train, y_train, X_test, y_test, _, _ = load_fashion_mnist_data(datadir)
    elif dataset == 'mnist':
        dl_obj = MNIST_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        X_train, y_train, X_test, y_test = load_mnist_data(datadir)
    elif dataset == 'emnist':
        dl_obj = EMNISTLettersStandalone_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        X_train, y_train = load_emnist_letters_data(datadir, train=True, target_start=0)
        X_test, y_test = load_emnist_letters_data(datadir, train=False, target_start=0)
    elif dataset == 'mnist-emnist':
        dl_obj = MNIST_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test_mnist = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test_emnist = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        else:
            transform_test_mnist = transform_test
            transform_test_emnist = transform_test
        X_train, y_train, X_test, y_test = load_mnist_data(datadir)
        _, y_test_emnist = load_emnist_letters_data(datadir, train=False)
    elif dataset == 'svhn':
        dl_obj = SVHN_custom
        if transform_train is None:
            # Cropped SVHN is often small; resize to 32×32 so MLS-style OpenMix bank slots match CIFAR-like geometry.
            transform_train = transforms.Compose([
                transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ])
            transform_test = transforms.Compose([
                transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ])
        X_train, y_train, X_test, y_test = load_svhn_data(datadir)
    elif dataset == 'tiny-imagenet':
        dl_obj = TinyImageNet_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.4802, 0.4481, 0.3975], std=[0.2302, 0.2265, 0.2262])
            ])
            transform_test = transforms.Compose([
                transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.4802, 0.4481, 0.3975], std=[0.2302, 0.2265, 0.2262])
            ])
        X_train, y_train, X_test, y_test, _, _ = load_tiny_imagenet_data(datadir)
    elif dataset == 'imagenet':
        dl_obj = ImageNetSubset
        imagenet_pool = resolve_imagenet_data_pool(
            getattr(args, "pool", "v1000") if args is not None else "v1000",
            getattr(args, "pool_version", None) if args is not None else None,
        )
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            transform_test = transforms.Compose([
                transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        imagenet_root = os.path.join(datadir, "imagenet")
        train_probe = ImageNetSubset(imagenet_root, split="train", pool=imagenet_pool)
        test_probe = ImageNetSubset(imagenet_root, split="test", pool=imagenet_pool)
        y_train = train_probe.target
        y_test = test_probe.target
    else:
        raise ValueError(f"Unsupported dataset for OSR: {dataset}")

    if dataset == 'cifar10+cifar100':
        c10_known = sorted(int(c) for c in known_classes if 0 <= int(c) < 10)
        c100_known_raw = sorted(int(c) - 10 for c in known_classes if 10 <= int(c) < 110)
        _, y_train10_raw, _, y_test10_raw, _, _ = load_cifar10_data(datadir)
        _, y_train100_raw, _, y_test100_raw = load_cifar100_data(datadir)
        y_train10 = np.asarray(y_train10_raw)
        y_test10 = np.asarray(y_test10_raw)
        y_train100 = np.asarray(y_train100_raw)
        y_test100 = np.asarray(y_test100_raw)
        max_train_per_class = int(getattr(args, "max_train_samples_per_known_class", 0) or 0) if args is not None else 0
        max_test_per_class = int(getattr(args, "max_test_samples_per_known_class", 0) or 0) if args is not None else 0
        seed = int(getattr(args, "init_seed", 0) or 0) if args is not None else 0
        c10_train_idx = np.where(np.isin(y_train10, c10_known))[0]
        c100_train_idx = np.where(np.isin(y_train100, c100_known_raw))[0]
        c10_train_idx = _limit_indices_per_class(c10_train_idx, y_train10, c10_known, max_train_per_class, seed)
        c100_train_idx = _limit_indices_per_class(c100_train_idx, y_train100, c100_known_raw, max_train_per_class, seed + 1000)
        c10_test_idx = np.where(np.isin(y_test10, c10_known))[0]
        c100_known_test_idx = np.where(np.isin(y_test100, c100_known_raw))[0]
        c10_test_idx = _limit_indices_per_class(c10_test_idx, y_test10, c10_known, max_test_per_class, seed + 2000)
        c100_known_test_idx = _limit_indices_per_class(c100_known_test_idx, y_test100, c100_known_raw, max_test_per_class, seed + 3000)
        c100_unknown_test_idx = np.where(~np.isin(y_test100, c100_known_raw))[0]

        target_transform_train_c100_union = _KnownClassTargetTransform(class_to_idx, label_offset=10)

        train_ds = ConcatDataset(
            [
                CIFAR10_truncated(
                    datadir,
                    dataidxs=c10_train_idx,
                    train=True,
                    transform=transform_train_c10,
                    target_transform=target_transform_train,
                    download=False,
                ),
                CIFAR100_truncated(
                    datadir,
                    dataidxs=c100_train_idx,
                    train=True,
                    transform=transform_train_c100,
                    target_transform=target_transform_train_c100_union,
                    download=False,
                ),
            ]
        )
        train_ds.dataidxs = np.concatenate(
            [
                np.asarray(c10_train_idx, dtype=np.int64),
                len(y_train10) + np.asarray(c100_train_idx, dtype=np.int64),
            ]
        )
        test_ds = ConcatDataset(
            [
                CIFAR10_truncated(
                    datadir,
                    dataidxs=c10_test_idx,
                    train=False,
                    transform=transform_test_c10,
                    target_transform=None,
                    download=False,
                ),
                CIFAR100_truncated(
                    datadir,
                    dataidxs=np.concatenate([c100_known_test_idx, c100_unknown_test_idx]).astype(np.int64),
                    train=False,
                    transform=transform_test_c100,
                    target_transform=_LabelOffsetTransform(10),
                    download=False,
                ),
            ]
        )
    elif dataset == 'mnist+emnist':
        mnist_known = sorted(int(c) for c in known_classes if 0 <= int(c) < 10)
        emnist_known = sorted(int(c) for c in known_classes if 10 <= int(c) < 36)
        _, y_train_mnist_raw, _, y_test_mnist_raw = load_mnist_data(datadir)
        _, y_train_emnist_raw = load_emnist_letters_data(datadir, train=True)
        _, y_test_emnist_raw = load_emnist_letters_data(datadir, train=False)
        y_train_mnist = np.asarray(y_train_mnist_raw)
        y_test_mnist = np.asarray(y_test_mnist_raw)
        y_train_emnist = np.asarray(y_train_emnist_raw)
        y_test_emnist = np.asarray(y_test_emnist_raw)
        max_train_per_class = int(getattr(args, "max_train_samples_per_known_class", 0) or 0) if args is not None else 0
        max_test_per_class = int(getattr(args, "max_test_samples_per_known_class", 0) or 0) if args is not None else 0
        seed = int(getattr(args, "init_seed", 0) or 0) if args is not None else 0
        mnist_train_idx = np.where(np.isin(y_train_mnist, mnist_known))[0]
        emnist_train_idx = np.where(np.isin(y_train_emnist, emnist_known))[0]
        mnist_train_idx = _limit_indices_per_class(mnist_train_idx, y_train_mnist, mnist_known, max_train_per_class, seed)
        emnist_train_idx = _limit_indices_per_class(emnist_train_idx, y_train_emnist, emnist_known, max_train_per_class, seed + 1000)
        mnist_test_idx = np.where(np.isin(y_test_mnist, mnist_known))[0]
        emnist_test_idx = np.where(np.isin(y_test_emnist, emnist_known))[0]
        mnist_test_idx = _limit_indices_per_class(mnist_test_idx, y_test_mnist, mnist_known, max_test_per_class, seed + 2000)
        emnist_test_idx = _limit_indices_per_class(emnist_test_idx, y_test_emnist, emnist_known, max_test_per_class, seed + 3000)

        target_transform_train_emnist_union = _KnownClassTargetTransform(class_to_idx)
        train_ds = ConcatDataset(
            [
                MNIST_truncated(
                    datadir,
                    dataidxs=mnist_train_idx,
                    train=True,
                    transform=transform_train_mnist,
                    target_transform=target_transform_train,
                    download=False,
                ),
                EMNISTLetters_truncated(
                    datadir,
                    dataidxs=emnist_train_idx,
                    train=True,
                    transform=transform_train_emnist,
                    target_transform=target_transform_train_emnist_union,
                    download=False,
                ),
            ]
        )
        train_ds.dataidxs = np.concatenate(
            [
                np.asarray(mnist_train_idx, dtype=np.int64),
                len(y_train_mnist) + np.asarray(emnist_train_idx, dtype=np.int64),
            ]
        )
        test_ds = ConcatDataset(
            [
                MNIST_truncated(
                    datadir,
                    dataidxs=mnist_test_idx,
                    train=False,
                    transform=transform_test_mnist,
                    target_transform=None,
                    download=False,
                ),
                EMNISTLetters_truncated(
                    datadir,
                    dataidxs=emnist_test_idx,
                    train=False,
                    transform=transform_test_emnist,
                    target_transform=None,
                    download=False,
                ),
            ]
        )
    else:
        y_train = np.asarray(y_train)
        train_mask = np.isin(y_train, known_classes)
        train_idxs = np.where(train_mask)[0]
        max_per_class = int(getattr(args, "max_train_samples_per_known_class", 0) or 0) if args is not None else 0
        if max_per_class > 0:
            rng = np.random.default_rng(int(getattr(args, "init_seed", 0) or 0))
            limited = []
            for cls in known_classes:
                cls_all = train_idxs[y_train[train_idxs] == int(cls)]
                if len(cls_all) <= max_per_class:
                    limited.extend(cls_all.tolist())
                    continue
                chosen = rng.choice(cls_all, size=max_per_class, replace=False)
                limited.extend(chosen.tolist())
            train_idxs = np.asarray(sorted(limited), dtype=np.int64)

    if dataset == 'cifar10-100':
        source_test_idxs = np.flatnonzero(np.isin(np.asarray(y_test), np.asarray(known_classes))).astype(np.int64)
        train_ds = CIFAR10_truncated(
            datadir,
            dataidxs=train_idxs,
            train=True,
            transform=transform_train,
            target_transform=target_transform_train,
            download=False,
        )
        ds10_test = CIFAR10_truncated(
            datadir,
            dataidxs=source_test_idxs,
            train=False,
            transform=transform_test10,
            target_transform=None,
            download=False,
        )

        ds100_test = CIFAR100_truncated(
            datadir,
            dataidxs=None,
            train=False,
            transform=transform_test100,
            target_transform=_LabelOffsetTransform(10),
            download=False,
        )
        test_ds = ConcatDataset([ds10_test, ds100_test])
    elif dataset == 'mnist-emnist':
        source_test_idxs = np.flatnonzero(np.isin(np.asarray(y_test), np.asarray(known_classes))).astype(np.int64)
        train_ds = MNIST_truncated(
            datadir,
            dataidxs=train_idxs,
            train=True,
            transform=transform_train,
            target_transform=target_transform_train,
            download=False,
        )
        ds_mnist_test = MNIST_truncated(
            datadir,
            dataidxs=source_test_idxs,
            train=False,
            transform=transform_test_mnist,
            target_transform=None,
            download=False,
        )
        ds_emnist_letters_test = EMNISTLetters_truncated(
            datadir,
            dataidxs=None,
            train=False,
            transform=transform_test_emnist,
            target_transform=None,
            download=False,
        )
        test_ds = ConcatDataset([ds_mnist_test, ds_emnist_letters_test])
    elif dataset == 'tiny-imagenet':
        tiny_imagenet_path = os.path.join(datadir, "tiny-imagenet-200")
        train_ds = dl_obj(tiny_imagenet_path, dataidxs=train_idxs, train=True, transform=transform_train,
                          target_transform=target_transform_train)
        test_ds = dl_obj(tiny_imagenet_path, dataidxs=None, train=False, transform=transform_test)
    elif dataset == 'imagenet':
        imagenet_path = os.path.join(datadir, "imagenet")
        imagenet_pool = resolve_imagenet_data_pool(
            getattr(args, "pool", "v1000") if args is not None else "v1000",
            getattr(args, "pool_version", None) if args is not None else None,
        )
        train_ds = ImageNetSubset(
            imagenet_path,
            split="train",
            pool=imagenet_pool,
            dataidxs=train_idxs,
            transform=transform_train,
            target_transform=target_transform_train,
        )
        test_ds = ImageNetSubset(
            imagenet_path,
            split="test",
            pool=imagenet_pool,
            dataidxs=None,
            transform=transform_test,
            target_transform=None,
        )
    elif dataset in ('cifar10+cifar100', 'mnist+emnist'):
        pass
    else:
        y_test = np.asarray(y_test)
        train_ds = dl_obj(
            datadir,
            dataidxs=train_idxs,
            train=True,
            transform=transform_train,
            target_transform=target_transform_train,
            download=False,
        )
        test_ds = dl_obj(
            datadir,
            dataidxs=None,
            train=False,
            transform=transform_test,
            target_transform=None,
            download=False,
        )

    if paired_positive_aug:
        if paired_aug_name == "duplicate":
            if dataset == 'cifar10+cifar100':
                aug_source = ConcatDataset([
                    _copy_dataset_with_transform(train_ds.datasets[0], transform_train_c10),
                    _copy_dataset_with_transform(train_ds.datasets[1], transform_train_c100),
                ])
            elif dataset == 'mnist+emnist':
                aug_source = ConcatDataset([
                    _copy_dataset_with_transform(train_ds.datasets[0], transform_train_mnist),
                    _copy_dataset_with_transform(train_ds.datasets[1], transform_train_emnist),
                ])
            else:
                aug_source = transform_train
        else:
            from methods.augmentations.goodclosedset import get_transform
            image_size = _image_size_for_dataset(dataset)
            if dataset == 'cifar10+cifar100':
                aug_transform_c10, _ = get_transform(
                    paired_aug_name, image_size=image_size, args=args, dataset="cifar10"
                )
                aug_transform_c100, _ = get_transform(
                    paired_aug_name, image_size=image_size, args=args, dataset="cifar100"
                )
                if aug_transform_c10 is None or aug_transform_c100 is None:
                    raise ValueError(f"Paired positive augmentation produced no train transform: {paired_aug_name}")
                aug_source = ConcatDataset([
                    _copy_dataset_with_transform(train_ds.datasets[0], aug_transform_c10),
                    _copy_dataset_with_transform(train_ds.datasets[1], aug_transform_c100),
                ])
            elif dataset == 'mnist+emnist':
                aug_transform_mnist, _ = get_transform(
                    paired_aug_name, image_size=image_size, args=args, dataset="mnist-emnist"
                )
                aug_transform_emnist, _ = get_transform(
                    paired_aug_name, image_size=image_size, args=args, dataset="mnist-emnist"
                )
                if aug_transform_mnist is None or aug_transform_emnist is None:
                    raise ValueError(f"Paired positive augmentation produced no train transform: {paired_aug_name}")
                aug_source = ConcatDataset([
                    _copy_dataset_with_transform(train_ds.datasets[0], aug_transform_mnist),
                    _copy_dataset_with_transform(train_ds.datasets[1], aug_transform_emnist),
                ])
            else:
                ds_tf = "cifar10" if str(dataset).lower() == "cifar10-100" else dataset
                aug_transform, _ = get_transform(paired_aug_name, image_size=image_size, args=args, dataset=ds_tf)
                if aug_transform is None:
                    raise ValueError(f"Paired positive augmentation produced no train transform: {paired_aug_name}")
                aug_source = aug_transform
        train_ds = _TwoViewTrainDataset(train_ds, aug_source)

    sampling_mode = str(getattr(args, "sampling_mode", "uniform") if args is not None else "uniform")
    train_sampler = _build_train_sampler(train_ds, sampling_mode)
    if return_train_sample_index:
        train_ds = _DatasetWithGlobalTrainIndex(train_ds)
    num_workers = max(0, int(getattr(args, "num_workers", 0) if args is not None else 0))
    pin_memory = bool(str(getattr(args, "device", "")).lower().startswith("cuda")) if args is not None else False
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    if train_sampler is not None:
        train_loader = DataLoader(
            train_ds,
            batch_size=train_bs,
            sampler=train_sampler,
            drop_last=drop_last,
            **loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=train_bs,
            shuffle=train_shuffle,
            drop_last=drop_last,
            **loader_kwargs,
        )
    test_loader = DataLoader(test_ds, batch_size=test_bs, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, test_loader, len(known_classes)


def load_cifar10_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    print("Loading CIFAR10 data...")
    cifar10_train_ds = CIFAR10_truncated(datadir, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10_truncated(datadir, train=False, download=True, transform=transform)
    print("CIFAR10 data loaded.")
    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target
    return X_train, y_train, X_test, y_test, cifar10_train_ds, cifar10_test_ds


def load_cifar100_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    cifar100_train_ds = CIFAR100_truncated(datadir, train=True, download=True, transform=transform)
    cifar100_test_ds = CIFAR100_truncated(datadir, train=False, download=True, transform=transform)
    X_train, y_train = cifar100_train_ds.data, cifar100_train_ds.target
    X_test, y_test = cifar100_test_ds.data, cifar100_test_ds.target
    return (X_train, y_train, X_test, y_test)


def load_fashion_mnist_data(datadir):
    transform = transforms.Compose([
        transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Grayscale(3),  # Convert to 3 channels
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    print("Loading Fashion-MNIST data...")
    print(f"datadir: {datadir}")
    
    # Create the truncated dataset objects
    fashion_mnist_train_ds = FashionMNIST_truncated(root=datadir, train=True, download=True, transform=transform)
    fashion_mnist_test_ds = FashionMNIST_truncated(root=datadir, train=False, download=True, transform=transform)
    
    print("Fashion-MNIST data loaded.")

    # Extract the data and targets from the dataset objects
    X_train, y_train = fashion_mnist_train_ds.data, fashion_mnist_train_ds.target
    X_test, y_test = fashion_mnist_test_ds.data, fashion_mnist_test_ds.target

    return X_train, y_train, X_test, y_test, fashion_mnist_train_ds, fashion_mnist_test_ds


def load_mnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    print("Loading MNIST data...")
    print(f"datadir: {datadir}")
    # Create the truncated dataset objects
    mnist_train_ds = MNIST_truncated(root=datadir, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST_truncated(root=datadir, train=False, download=True, transform=transform)
    
    print("MNIST data loaded.")

    # Extract the data and targets from the dataset objects
    X_train, y_train = mnist_train_ds.data, mnist_train_ds.target
    X_test, y_test = mnist_test_ds.data, mnist_test_ds.target

    return X_train, y_train, X_test, y_test

def load_emnist_letters_data(datadir, train=False, target_start=10):
    transform = transforms.Compose([transforms.ToTensor()])

    print("Loading EMNIST letters data...")
    print(f"datadir: {datadir}")
    emnist_letters_ds = EMNISTLetters_truncated(
        root=datadir,
        train=train,
        download=True,
        transform=transform,
        target_start=target_start,
    )
    print("EMNIST letters data loaded.")

    return emnist_letters_ds.data, emnist_letters_ds.target

def load_svhn_data(datadir):
    transform = transforms.Compose([
        transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    svhn_train_ds = SVHN_custom(datadir, train=True, download=True, transform=transform)
    svhn_test_ds = SVHN_custom(datadir, train=False, download=True, transform=transform)
    X_train, y_train = svhn_train_ds.data, svhn_train_ds.target
    X_test, y_test = svhn_test_ds.data, svhn_test_ds.target
    return X_train, y_train, X_test, y_test

def load_tiny_imagenet_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    print("Loading TinyImageNet data...")
    print(f"datadir: {datadir}")
    
    # Create the correct path for tiny-imagenet-200
    tiny_imagenet_path = os.path.join(datadir, "tiny-imagenet-200")
    print(f"TinyImageNet path: {tiny_imagenet_path}")
    
    # Create the truncated dataset objects
    tiny_imagenet_train_ds = TinyImageNet_truncated(root=tiny_imagenet_path, train=True, transform=transform)
    tiny_imagenet_test_ds = TinyImageNet_truncated(root=tiny_imagenet_path, train=False, transform=transform)
    
    print("TinyImageNet data loaded.")

    # Extract the data and targets from the dataset objects
    # For TinyImageNet, we need to extract paths and labels from the samples
    train_samples = tiny_imagenet_train_ds.data
    test_samples = tiny_imagenet_test_ds.data
    
    # Extract labels from the samples (assuming they are (path, label) tuples)
    y_train = np.array([sample[1] for sample in train_samples])
    y_test = np.array([sample[1] for sample in test_samples])
    
    # For X_train and X_test, we'll use the indices since the actual images are loaded on-demand
    X_train = np.arange(len(train_samples))
    X_test = np.arange(len(test_samples))

    return X_train, y_train, X_test, y_test, tiny_imagenet_train_ds, tiny_imagenet_test_ds
