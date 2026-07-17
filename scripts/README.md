# Project Utility Scripts

This directory contains manually invoked utilities that do not belong to the
training or dashboard runtime.

- `download_imagenet_full.ps1` downloads the full ImageNet data set.
- `prepare_imagenet_subset.py` prepares the project ImageNet subset.
- `migrate_imagenet_canonical.py` migrates ImageNet data to the canonical
  layout.
- `smoke_imagenet_canonical_bank.py` validates the prepared ImageNet bank.
- `analysis/` contains reproducible, post-evaluation research analyses.

Generated analysis outputs belong in the ignored `.tmp_analysis/` directory;
the scripts themselves live here so they can be found, reviewed, and rerun.
