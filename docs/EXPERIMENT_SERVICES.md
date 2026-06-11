# Experiment Services

Use these services to create and run experiments without clicking through the
Streamlit sidebar.

## Agent-Safe Queue Path

Use `dashboard.services.home.agent_api` when an agent should launch work that
still appears in the Home queue cards. These functions write the same queue,
sweep, runner, and progress state used by Streamlit.

```python
from dashboard.services.home.agent_api import (
    enqueue_and_start_sweep,
    enqueue_sweep,
    list_home_queues,
    queue_status,
    start_queue,
)
from dashboard.services.home.sweeps import SweepSpec

print([(q["name"], q["id"], q.get("status")) for q in list_home_queues()])

spec = SweepSpec(
    workspace="main_experiments",
    selected_methods=["Basic"],
    datasets=["cifar10-100"],
    known_classes=["5_known/variant1"],
    seeds=[2],
    epochs=[100],
    batch_sizes=[64],
    lrs=[0.001],
    models=["SimpleCNN2"],
    result_dir="results/main_experiments/large",
    datadir="data",
    device="cuda:0",
)

result = enqueue_and_start_sweep(spec, queue="Queue A", sweep_name="Agent baseline")
print(result["ok"], result["sweep_id"], result["start"]["launch"])

status = queue_status("Queue A")
print(status["queue"]["status"], status["derived"]["done_count"], status["derived"]["total"])
```

If you only want to prepare work for the dashboard user to start later:

```python
result = enqueue_sweep(spec, queue="Queue A", sweep_name="Prepared by agent")
start_queue("Queue A")
```

Do not run `main.py` directly when the Home queue card should track progress.
Direct commands bypass the queue database and progress files.

## Discover Valid Options

```python
from dashboard.services.home.config_schema import option_schema_dict

options = option_schema_dict()
print(options["workspaces"].keys())
print(options["datasets"])
print(options["models"])
```

## Build Experiments From a Spec

```python
from dashboard.services.home.sweeps import SweepSpec, spec_to_experiments

spec = SweepSpec(
    workspace="main_experiments",
    selected_methods=["Basic", "Positive"],
    datasets=["cifar10-100"],
    known_classes=["5_known/variant1"],
    seeds=[2],
    epochs=[100],
    batch_sizes=[64],
    lrs=[0.001],
    weight_decays=[0.0],
    models=["SimpleCNN2"],
    optimizers=["sgd"],
    momentum=[0.9],
    result_dir="results/main_experiments/large",
    datadir="data",
)

experiments = spec_to_experiments(spec)
print(len(experiments))
```

## Enqueue a Sweep

```python
from dashboard.services.home.sweeps import SweepSpec, build_and_enqueue_sweep

result = build_and_enqueue_sweep(queue_id="QUEUE_ID", spec=spec, sweep_name="Agent sweep")
print(result["ok"], result["message"], result["sweep_id"])
```

The queue id should come from `dashboard.data.load_queues()` or the Home queue
cards. Enqueuing preserves dashboard progress, retry, history, and time
estimation.

## Start or Reset a Runner

```python
from dashboard.services.home.runner import start_queue_runner, reset_queue_to_idle

start_queue_runner("QUEUE_ID")
# reset_queue_to_idle("QUEUE_ID")
```

The runner subprocess reads saved queue/sweep records and loops over the
experiments. This is the same execution path used by the Streamlit Play button.

## Queue State and Time Estimates

```python
from dashboard import data
from dashboard.services.home.queue_state import derive_queue_monitor_state
from dashboard.services.queues.time_estimation import refresh_queue_time_estimates_json

queues = data.load_queues()
estimates = refresh_queue_time_estimates_json(queues=queues)
```

Time estimates are written to `dashboard/queue_time_estimates.json` and are
based on previous queue timing events.
