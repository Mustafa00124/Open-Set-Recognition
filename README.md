# Open Set Recognition Data Conditions

This project studies which data conditions make open-set recognition (OSR) succeed or fail.

The current goal is: run many controlled OSR experiments and use evaluation plus geometric analysis to identify which factors consistently predict closed-set accuracy (CSA), AUROC, and unknown detection quality.

The main question is:

> Across datasets, class pools, sample counts, augmentations, models, and seeds, what data conditions actually matter for high AUROC?

The project is therefore not just a training repo. It is an experiment and analysis pipeline for filtering noise, accidental correlations, and seed-specific effects from OSR results.

## Research Focus

The experiments vary conditions such as:

- number of training samples per known class
- known-class pool and pool version
- dataset pairing, such as CIFAR-10 vs CIFAR-100 or MNIST vs EMNIST
- positive augmentations
- synthetic negative generation methods
- OpenMix-style negative banks
- model architecture
- optimizer and regularization choices
- random seed

The analysis then asks whether any trends remain stable across these settings:

- Which conditions improve AUROC without simply tracking CSA?
- Which geometric metrics correlate with AUROC or CSA?
- Do diversity metrics explain OSR behavior, or only correlate accidentally in some settings?
- Are trends consistent across models and seeds?
- Do class pools matter more than augmentation choices?
- When do synthetic negatives help, and when are they noise?

## Repository Structure

- `main.py` - primary OSR training and single-run evaluation entry point.
- `dataloading/` - dataset loading and OpenMix bank precomputation.
- `methods/` - training methods, negative sample generation, and posthoc methods.
- `models/` - CNN, VGG, and ResNet model definitions.
- `eval/` - evaluation logic and batch re-evaluation utilities.
- `geometric/` - geometric analysis, metric calculation, and utility scripts.
- `geometric/metrics/` - metric families such as diversity, latent geometry, classifier geometry, DINO geometry, combined metrics, and circuit analysis.
- `geometric/utils/` - supporting geometric workflows such as latent visualization and custom diversity training.
- `scripts/` - manual data-preparation and post-evaluation utilities; see `scripts/README.md` for the task-oriented layout.
- `study/` - workspace definitions, class-pool layouts, and experiment-study helpers.
- `results/` - saved model/evaluation outputs from normal OSR runs.
- `geometry_results/` - saved geometric and diversity analysis outputs.

For architecture, workflows, artifact layouts, methods, compatibility notes,
and development guidance, see the [documentation guide](docs/README.md).
Agents and automated contributors should start with the documentation guide,
then read [Architecture](docs/ARCHITECTURE.md) and
[Development](docs/DEVELOPMENT.md) before making changes.

## Training Experiments

Run a normal OSR training job with `main.py`:

```bash
python main.py --dataset cifar10 --known_classes 5 --method none --model SimpleCNN2 --init_seed 1 --save_classifier
```

Useful condition controls include:

```bash
python main.py ^
  --dataset cifar10-100 ^
  --known_classes 0,1,2,3,4 ^
  --pool A ^
  --pool_version 1 ^
  --max_train_samples_per_known_class 100 ^
  --method pos ^
  --model resnet18 ^
  --init_seed 1 ^
  --save_classifier
```

Negative and combined methods are selected with `--method`:

```bash
python main.py --dataset cifar10 --known_classes 5 --method n_sh --save_classifier
python main.py --dataset cifar10 --known_classes 5 --method b_cp_sh --save_classifier
python main.py --dataset cifar10-100 --known_classes 5 --method openmix_bank --save_classifier
python main.py --dataset cifar10-100 --known_classes 5 --method openmix_bank_ra --save_classifier
```

Run help for the full set of controls:

```bash
python main.py --help
```

## OpenMix Banks

Precompute OpenMix negative banks before running bank-based methods:

```bash
python -m dataloading.precompute_openmix_banks --datasets cifar10-100 mnist-emnist --device cuda
```

Common options:

```bash
python -m dataloading.precompute_openmix_banks ^
  --datasets cifar10-100 ^
  --datadir data ^
  --openmix-max-grabcut 32 ^
  --openmix-bank-num-versions 5 ^
  --grid-size 2 ^
  --force
```

Banks are saved under `data/openmix_neg_banks/`.

## Evaluation

Evaluate one saved run again:

```bash
python main.py --eval_only --run_dir results/path/to/run --dataset cifar10 --known_classes 5 --method none
```

Batch re-evaluate saved runs under a result root:

```bash
python -m eval.rerun_eval --result_root results --device cuda
```

Dry-run the discovered jobs first:

```bash
python -m eval.rerun_eval --result_root results --dry_run
```

Training/evaluation outputs include result JSON files, confusion matrices, CSA, AUROC, related OSR metrics, and model checkpoints when `--save_classifier` is used. Learned-representation geometry is not computed during main training.

## Geometric Analysis

Recompute learned-representation, classifier, and circuit metrics for a saved run:

```bash
python -m geometric.rerun --run_dir results/path/to/run --seed 1 --spaces all --device cuda
```

Run only selected spaces:

```bash
python -m geometric.rerun --run_dir results/path/to/run --seed 1 --spaces penultimate logits classifier
```

Run only selected metric keys:

```bash
python -m geometric.rerun --run_dir results/path/to/run --seed 1 --spaces penultimate --metric silhouette --metric centroid_distance
```

Circuit-specific analysis:

```bash
python -m geometric.metrics.circuit_analysis --run_dir results/path/to/run --seed 1 --device cuda
```

Rerun outputs are saved beside the run under `geometric/geometric_seed_<seed>.json`. Data-diversity outputs and custom diversity models are managed separately under `geometry_results/diversity`.

## Diversity and Latent Utilities

Train one custom diversity-focused run:

```bash
python -m geometric.utils.custom_diversity_training ^
  --dataset cifar10+cifar100 ^
  --model SimpleCNN2 ^
  --method none ^
  --known_classes 110 ^
  --result_dir geometry_results/diversity ^
  --device cuda
```

Generate latent-space PNGs for a saved model:

```bash
python -m geometric.utils.latent_visualization ^
  --result_dir results ^
  --reduction tsne ^
  --dataset cifar10 ^
  --method none ^
  --known_classes 5 ^
  --model SimpleCNN2 ^
  --optimizer adam ^
  --epochs_classifier 10 ^
  --init_seed 1
```

List available saved runs for latent visualization:

```bash
python -m geometric.utils.latent_visualization --list --result_dir results
```

## Typical Workflow

1. Run OSR training experiments with `main.py`.
2. Save model checkpoints with `--save_classifier`.
3. Re-run evaluation if needed with `python -m eval.rerun_eval`.
4. Compute geometric metrics with `python -m geometric.rerun`.
5. Run data-diversity metrics from the Data dashboard page where relevant.
6. Compare geometric metrics against CSA and AUROC across seeds, models, pools, augmentations, and sample-count conditions.

The important part is the cross-condition comparison. A metric is only useful if it explains AUROC consistently across enough experimental variation to survive seed noise and class-pool effects.
