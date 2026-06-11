# Agent Context Index

This repository is organized so dashboard UI code calls reusable service
functions. Start here when an agent needs to run experiments, inspect queues, or
read results.

- `docs/EXPERIMENT_SERVICES.md`: create sweeps, enqueue queues, start runners,
  discover valid experiment options, and keep Home queue cards synchronized.
- `docs/DATA_SERVICES.md`: inspect data-diversity status and missing custom
  model artifacts without Streamlit.
- `docs/RESULTS_SERVICES.md`: load Results DataFrames, extract metrics, locate
  artifacts, and export LaTeX tables.
- `dashboard/services/home/`: Home experiment configuration, sweep creation,
  runner control, and queue state.
- `dashboard/services/home/agent_api.py`: preferred agent entrypoint for
  `enqueue_sweep`, `start_queue`, `enqueue_and_start_sweep`, and
  `queue_status`.
- `dashboard/services/queues/`: reusable queue services such as time estimation
  and queue-card view models.
- `dashboard/services/results/`: Results loading, metrics, artifacts, paths,
  and table export.

Prefer calling service modules directly instead of importing Streamlit page
modules. Page modules should render UI; service modules should return plain
Python objects such as dicts, dataclasses, DataFrames, or paths.
