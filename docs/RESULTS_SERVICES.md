# Results Services

Use these services to inspect results without starting Streamlit.

## Load Large Results

```python
from dashboard.pages.results.config import (
    PROJECT_ROOT,
    LARGE_WORKSPACE_CONFIGS,
    METRIC_SPECS,
    POSTHOC_METRIC_KEYS,
)
from dashboard.services.results.loading import load_large_runs

df, roots = load_large_runs(
    "main_experiments",
    project_root=PROJECT_ROOT,
    workspace_configs=LARGE_WORKSPACE_CONFIGS,
    metric_specs=METRIC_SPECS,
    posthoc_metric_keys=POSTHOC_METRIC_KEYS,
)
print(len(df), roots)
```

## Extract Metrics From One JSON Payload

```python
import json
from dashboard.services.results.metrics import metric_value_from_result_json

payload = json.load(open("path/to/results_seed_2.json", "r", encoding="utf-8"))
print(metric_value_from_result_json(payload, "auroc"))
print(metric_value_from_result_json(payload, "auroc_mls"))
```

## Locate Artifacts

```python
from pathlib import Path
from dashboard.services.results.artifacts import result_base_dir_from_json, graph_png_path

json_path = Path("path/to/result_json/results_seed_2.json")
base = result_base_dir_from_json(json_path)
print(graph_png_path(base, seed=2))
```

## Export a Display Table to LaTeX

```python
from dashboard.services.results.tables import dataframe_to_latex_table

latex = dataframe_to_latex_table(df.head(10), caption="Sample results")
print(latex)
```

The Streamlit Results page uses the same table export service for each
per-table `Export LaTeX` button.
