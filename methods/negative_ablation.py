"""Method presets for negative-augmentation ablations."""

import itertools

IMAGE_NEGATIVE_ABLATION_METHODS = [
    "Basic",
    "n_cutout",
    "n_cutmix",
    "n_mixup",
    "n_shuffle",
]

# Pool-subset combinations over: co=cutout, cm=cutmix, mu=mixup, sh=shuffle.
# Includes all 2-way, 3-way, and 4-way subsets (no order permutations).
_POOL4_ABBR = ("co", "cm", "mu", "sh")
IMAGE_NEGATIVE_ABLATION_METHODS.extend(
    [
        f"n_pool4_{'_'.join(p)}"
        for r in (2, 3, 4)
        for p in itertools.combinations(_POOL4_ABBR, r)
    ]
)

_MNIST_BANK_BASE = ("mixup", "shuffle", "bnw")
MNIST_NEGATIVE_ABLATION_METHODS = [
    "Basic",
]
MNIST_NEGATIVE_ABLATION_METHODS.extend(
    [
        f"n_{'_'.join(p)}"
        for r in range(1, len(_MNIST_BANK_BASE) + 1)
        for p in itertools.combinations(_MNIST_BANK_BASE, r)
    ]
)

NEGATIVE_ABLATION_METHODS = IMAGE_NEGATIVE_ABLATION_METHODS

NEGATIVE_INTEGRATION_MODES = [
    "kplus1",
    "k",
    "kk",
]
