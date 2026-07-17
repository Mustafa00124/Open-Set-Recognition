# Training Methods

Method names configure which positive and negative samples enter OSR training. `main.py` parses the method name and delegates training behavior to `methods/`.

## Current method families

| Family | Typical form | Intent |
|---|---|---|
| Baseline | `none` | Train without synthetic positive or negative augmentation. |
| Positive-only | `pos`, `p_ra`, `p_*` | Train known classes with positive-view augmentation. |
| Negative-only | `n_<types>` | Train with selected synthetic negative generators. |
| Combined | `b_<types>` | Combine positive augmentation with selected negative generators. |
| OpenMix bank | `openmix_bank`, `openmix_bank_ra` | Use precomputed OpenMix negatives, optionally with RandAugment positives. |

The exact available names vary by workspace. The Home configuration schema is the source of truth for valid dashboard options; `main.py --help` is the source of truth for CLI options.

## Interpretation

Method names are experimental conditions, not merely implementation details. Preserve the method, pool, model, seed, and hyperparameter metadata when comparing AUROC, closed-set accuracy, or geometry.

Historical method names that remain selectable are documented in [Deprecations and compatibility](DEPRECATIONS.md).
