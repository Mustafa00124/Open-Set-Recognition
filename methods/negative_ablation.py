"""Method presets for negative-augmentation ablations."""

import itertools

NEGATIVE_ABLATION_METHODS = [
    "n_cutout",
    "n_cutmix",
    "n_mixup",
    "n_shuffle",
]

# Pool-subset combinations over: co=cutout, cm=cutmix, mu=mixup, sh=shuffle.
# Includes all 2-way, 3-way, and 4-way subsets (no order permutations).
_POOL4_ABBR = ("co", "cm", "mu", "sh")
NEGATIVE_ABLATION_METHODS.extend(
    [
        f"n_pool4_{'_'.join(p)}"
        for r in (2, 3, 4)
        for p in itertools.combinations(_POOL4_ABBR, r)
    ]
)

NEGATIVE_INTEGRATION_MODES = [
    "kplus1",
    "k",
    "kk",
]
