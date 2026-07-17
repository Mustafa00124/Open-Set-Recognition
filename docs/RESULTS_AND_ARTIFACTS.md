# Results and Artifacts

`results/` contains normal OSR training outputs. A run directory typically contains:

- `result_json/results_seed_<seed>.json`: metrics and configuration metadata;
- `model_weights/model_seed_<seed>.pt`: saved checkpoints when requested;
- `confusion_matrix/`: evaluation confusion matrices;
- plot or evaluation artifacts produced by the run;
- `geometric/geometric_seed_<seed>.json`: post-training learned-geometry metrics.

## Canonical layout

Current large experiments use a workspace, method, dataset, pool condition, model, optimizer, epoch, and hyperparameter hierarchy. Do not infer exact known classes from only the path; read `known_classes` from the result JSON when it matters.

`geometry_results/` is separate from normal `results/`. It holds custom diversity-model and data-analysis artifacts and may contain historical directory names.

## Reading results

Use the Results dashboard for interactive exploration, or `dashboard.services.results.loading` for Streamlit-free loading. The operational examples are in [Results services](RESULTS_SERVICES.md).

## Re-evaluation and geometry

Re-evaluation rewrites evaluation artifacts for existing checkpoints. Geometry reruns write their output beside the corresponding saved run. Treat these as derived artifacts: retain the source result JSON and checkpoint needed to reproduce them.
