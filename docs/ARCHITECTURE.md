# Architecture

The repository is an experiment and analysis pipeline for open-set recognition (OSR). It trains controlled OSR runs, saves structured artifacts, and compares their performance and geometry across conditions.

```text
Dashboard UI or CLI configuration
        -> sweep and queue state
        -> queue runner or direct CLI invocation
        -> main.py training and evaluation
        -> results/ checkpoints, metrics, plots, and confusion matrices
        -> geometric/data-diversity analysis
        -> dashboard Results, Models, and Data pages
```

## Ownership

| Area | Responsibility |
|---|---|
| `main.py` | Main training and single-run evaluation entry point. |
| `dataloading/` | Dataset construction, class-pool resolution, and bank preparation. |
| `methods/` | Training loops, augmentations, synthetic negatives, and OpenMix. |
| `models/` | Model architectures. |
| `eval/` | OSR metrics and batch re-evaluation. |
| `geometric/` | Learned-representation, classifier, circuit, and data geometry analysis. |
| `study/` | Workspace definitions and class/pool naming conventions. |
| `dashboard/pages/` | Streamlit rendering and page-specific UI helpers. |
| `dashboard/services/` | Reusable dashboard behavior that returns plain Python objects. |

## Dashboard boundary

Pages should render UI. Reusable queue, sweep, results, and system behavior belongs in `dashboard/services/` so scripts, agents, and future UIs can use it without importing Streamlit page modules.

`dashboard/pages/Home/main.py` is the composition root for the Home page: it supplies UI-only helpers and passes service functions to the rendered panels.
