# Geometry and Diversity Analysis

Geometry is computed after normal OSR training. It is not part of the main training loop unless a dedicated custom diversity workflow is being run.

## Learned-run geometry

`python -m geometric.rerun` recomputes metrics for saved checkpoints. It can analyze penultimate embeddings, logits, classifier weights, and selected DINO views. Outputs are saved under the run's `geometric/` directory.

## Data and semantic geometry

The Data dashboard page supports image-space and embedding-based comparisons, class similarity work, and custom diversity training. The current implementation remains largely page-oriented; stable dashboard service APIs exist for Home and Results, while the Data service split is still incomplete.

## Interpreting metrics

Metrics are analysis evidence, not automatic causal explanations. Compare them across pools, seeds, models, augmentation conditions, and sample counts before treating a relationship with AUROC or closed-set accuracy as meaningful.

## Circuit metrics

Circuit/gating analysis has a dedicated runner in `geometric.metrics.circuit_analysis`. Some circuit fields exposed in generic geometry payloads are placeholders; do not interpret missing values as measured zeroes.
