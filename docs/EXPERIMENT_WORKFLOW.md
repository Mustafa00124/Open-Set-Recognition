# Experiment Workflow

An **experiment** is one exact `main.py` configuration. A **sweep** expands a set of selected conditions into experiments. A **queue** orders sweeps for sequential execution; several queues may run in parallel.

## Normal dashboard path

1. Choose a workspace, dataset/pool, methods, models, seeds, and hyperparameters on Home.
2. Save the selection as a sweep and attach it to a queue.
3. Start the queue. The runner launches `main.py` for each expanded configuration.
4. Inspect progress in Home and results in the Results and Models pages.

Use `dashboard.services.home.agent_api` when a script or agent needs work to appear in the same dashboard queues. Directly running `main.py` intentionally bypasses dashboard queue tracking.

## Direct CLI path

`main.py` is the primary one-run training entry point. Use `python main.py --help` for the complete interface. The root README contains representative commands.

After training, use `python -m eval.rerun_eval` to re-evaluate checkpoints and `python -m geometric.rerun` to compute learned-representation geometry.

## State and artifacts

- Queue and sweep records live in `dashboard/dashboard.db`.
- Per-run outputs live under `results/`.
- Geometry and diversity outputs live under a run's `geometric/` directory or under `geometry_results/` for custom diversity workflows.
- `dashboard/runtime/` and queue logs are runtime artifacts, not source-of-truth experiment definitions.
