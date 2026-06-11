# Data Services

Use these services for agent-friendly inspection of data-diversity artifacts.
The visual image preview sections remain Streamlit-oriented, but diversity
status and cache checks should be callable directly.

## Custom Model Status

```python
from dashboard.services.data.diversity_status import custom_model_status, missing_custom_model_specs

df = custom_model_status("geometry_results/diversity")
print(df)

missing = missing_custom_model_specs("geometry_results/diversity")
print(missing)
```

## Summary

```python
from dashboard.services.data.diversity_status import summarize_data_diversity_status

summary = summarize_data_diversity_status("geometry_results/diversity")
print(summary)
```

## Job Payloads

Use `jobs.py` when you need launchable payloads without importing Streamlit.
These functions return the same config/argv shapes used by the Data page queue.

```python
from dashboard.services.data.jobs import (
    custom_metrics_jobs,
    describe_data_job_options,
    missing_custom_train_jobs,
)

print(describe_data_job_options())

train_jobs = missing_custom_train_jobs("geometry_results/diversity", device="cuda")
metric_jobs = custom_metrics_jobs("geometry_results/diversity", device="cuda")
print(train_jobs[:1])
print(metric_jobs[:1])
```

To actually start jobs from an agent/script, inspect the payloads first and then
call the launch wrappers:

```python
from dashboard.services.data.jobs import launch_custom_training_queue, launch_metric_job

meta = launch_custom_training_queue(train_jobs[:1], label="Agent test custom train")
print(meta["state_path"], meta["log_path"])

metric_meta = launch_metric_job(metric_jobs[0])
print(metric_meta["pid"], metric_meta["log_path"])
```

## Metric Cache Status

```python
from dashboard.services.data.diversity_status import metric_cache_status

params = [
    {
        "dataset_key": "cifar10-to-cifar100",
        "use_train": False,
        "max_images_per_class": 128,
        "fourier_low_freq_size": 4,
        "lab_bins_per_channel": 8,
    }
]
df = metric_cache_status("image_inter", params)
print(df[["task_kind", "present", "cache_path"]])
```
