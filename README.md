# Open Set Recognition (OSR)

Centralized training on a subset of classes (known); evaluation with full test set (known + unknown). Supports multiple **negative** (unknown) and **positive** (known-class) augmentation strategies, selectable via a single `--method` string.

---

## Aim

The goal is to test **whether negative samples help in open-set recognition**, or whether **strong positive augmentation alone** is enough for the model to learn a representation that reliably separates known vs unknown at test time.

- **Negative samples** — Augmentations that **distort class-specific features**; these are labelled as **not class** (unknown). They are synthetic “unknown” training examples (e.g. CutPaste, FGSM, patch shuffle).
- **Positive samples** — Augmentations that **preserve class-specific information** (e.g. flips, crops, colour jitter); labelled as **class** (known). They strengthen the model on in-distribution variations.

**Logit mapping:** All “not class” (unknown) samples are mapped to the **0th logit** (unknown logit). The **k** known classes are mapped to logits **1..k**. At test time, the model uses this head to separate known vs unknown.

---

## Method naming

- **`none`** — Baseline: no negative augmentations, no positive augmentation.
- **`negative_<types>`** — Use only negative (unknown) augmentations. Combine types with `_`, e.g. `negative_cutpaste_fgsm`. Positive aug = none.
- **`positive_<aug>`** — Use only positive (known) augmentation (no negatives). E.g. `positive_rand-augment`.
- **`both_<negative>_positive_<positive>`** — Use both. E.g. `both_cutpaste_fgsm_positive_rand-augment`.

---

## Negative augmentations (unknown / “negative” samples)

Used for training with an extra “unknown” class. Combine in one method with underscores, e.g. `negative_cutpaste_fgsm`.

| Name       | Method string  | Description |
|-----------|----------------|-------------|
| **cutpaste** | `negative_cutpaste` | Negatives from random augmentations: cut/paste, rotate patch, blur, etc. (CutPaste-style). |
| **fgsm**     | `negative_fgsm`     | Negatives from FGSM adversarial perturbation (untargeted, toward class 0 = unknown). |
| **shuffle**  | `negative_shuffle`  | Negatives from shuffled patch grid, no edge smoothing (uses `--grid_size`, `permutations.pt`). |
| **smoothshuffle** | `negative_smoothshuffle` | Negatives from shuffled patch grid with smoothed patch edges (Gaussian blur). Same `--grid_size`, `permutations.pt`. |

**Combined examples:** `negative_cutpaste_fgsm`, `negative_cutpaste_shuffle`, `negative_fgsm_shuffle`, `negative_cutpaste_fgsm_shuffle`.

**CLI (FGSM):** `--neg_epsilon`, `--neg_alpha`, `--neg_iters`. **Shuffle:** `--grid_size`, `--permutation_path`.

---

## Positive augmentations (known-class train-time transform)

Applied to **known** samples during training (train transform from `augmentations/positive_augmentations.get_transform`). Use as `positive_<name>` or in `both_..._positive_<name>`.

| Name           | Method string (e.g.)   | Description |
|----------------|------------------------|-------------|
| **none**       | `none` (baseline) or `positive_none` | No extra augmentation; dataset-default transform only (ToTensor + dataset normalize). |
| **default**    | `positive_default`     | Resize, RandomHorizontalFlip(0.5), RandomGrayscale(0.2), ToTensor, Normalize(0.5, 0.5). |
| **pytorch-cifar** | `positive_pytorch-cifar` | CIFAR-style: RandomCrop(padding=4), RandomHorizontalFlip, ToTensor, CIFAR mean/std. |
| **ARPL**       | `positive_ARPL`        | Resize, RandomCrop(4), RandomHorizontalFlip, ToTensor (no normalize). |
| **cgnl**       | `positive_cgnl`        | RandomResizedCrop(0.08–1.25), RandomHorizontalFlip, ImageNet-style normalize. |
| **cutout**     | `positive_cutout`      | RandomCrop, RandomHorizontalFlip, normalize, cutout (mask), then ToTensor. |
| **rand-augment** | `positive_rand-augment` | RandAugment (n=1, m=9) + Resize, RandomCrop(4), RandomHorizontalFlip, CIFAR normalize. |
| **openhybrid** | `positive_openhybrid`  | Grayscale(3), Resize, RandomCrop(4, reflect), RandomHorizontalFlip, ToTensor. |

---

## Quick reference

| Method type   | Example |
|---------------|---------|
| Negative only | `negative_cutpaste`, `negative_cutpaste_fgsm` |
| Positive only | `positive_rand-augment`, `positive_pytorch-cifar` |
| Both          | `both_cutpaste_fgsm_positive_rand-augment` |
| Baseline      | `none` |

**Run (example):**

```bash
python main.py --method negative_cutpaste_fgsm --dataset cifar10 --known_classes 5
python main.py --method positive_rand-augment --dataset cifar10 --known_classes 5
python main.py --method both_cutpaste_positive_pytorch-cifar --dataset cifar10 --known_classes 5
```

Or use `run_osr.bat` and set `method_list` to the methods you want (e.g. `none negative_cutpaste positive_rand-augment both_cutpaste_fgsm_positive_rand-augment`).
