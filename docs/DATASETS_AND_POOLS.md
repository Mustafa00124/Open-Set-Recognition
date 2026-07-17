# Datasets, Class Pools, and OpenMix Banks

The project studies OSR across dataset pairs and controlled known-class conditions. Common pairings include CIFAR-10/CIFAR-100 and MNIST/EMNIST; ImageNet uses named pools and pool versions.

## Current pool-based experiments

Current large experiment layouts describe the known-class condition through pool metadata such as `pool_A1`, `pool_V4`, or ImageNet pool/version labels. The exact known classes are retained in result metadata rather than duplicated in every result-path segment.

Pool and workspace definitions live in `study/`. Dataset loading and pool resolution live in `dataloading/`.

## Known classes

`--known_classes` may be an explicit class list or a workspace/preset token where supported. The result JSON remains the authoritative record of the exact class IDs used for a run.

## OpenMix negative banks

Bank-backed OpenMix methods require precomputed negative-bank files. Build them with:

```bash
python -m dataloading.precompute_openmix_banks --datasets cifar10-100 mnist-emnist --device cuda
```

Banks are data artifacts, normally stored under `data/`, and should be rebuilt when their dataset, augmentation families, grid size, or stochastic-version settings change.

See [Deprecations and compatibility](DEPRECATIONS.md) for supported historical bank layouts.
