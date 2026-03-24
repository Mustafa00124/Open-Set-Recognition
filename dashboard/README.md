# OSR Experiment Dashboard

Run OSR experiments with an **Experiment → Sweep → Queue** hierarchy.

## Hierarchy

- **Experiment** — A single run of `main.py` with one exact configuration (dataset, seed, method, epochs, etc.).
- **Sweep** — A collection of experiments from one configuration panel (e.g. dataset=CIFAR10, seeds=[1,2], known_classes=[3,4] → multiple experiments).
- **Queue** — An ordered list of sweeps. Experiments in a sweep run sequentially; sweeps in a queue run sequentially.

## Run the dashboard

From the project root:

```bash
streamlit run dashboard/home.py
```

Install Streamlit if needed: `pip install streamlit` (see `dashboard/requirements.txt`).

## Tabs

- **Configuration** — Set parameters (methods, datasets, seeds, known classes, epochs, etc.). In the **HP Ablation** workspace you can create either a **Full Sweep** or a **Randomized Sweep** with a shared balanced HP pool. Then use **Sweeps** to add it to a queue or start a new queue.
- **Sweeps** — List of created sweeps. For each: **Add to queue** (choose a pending queue) or **Start new queue** (creates a queue with that sweep and starts it immediately).
- **Queues** — List of queues. Pending queues: add sweeps, then **Start queue**. Running queues: **Stop queue**. Each queue runs in its own console when started.
- **Progress** — Live view of all running queues (current experiment, epoch progress, Stop). Use **Refresh** to update.
- **History** — Past queue runs (completed/cancelled) with counts.

## Files

- `dashboard/dashboard.db` — SQLite database (required). Sweeps, queues, queue_results, history. No JSON storage; if the DB is missing, the app raises an error.
- `dashboard/current_progress_<queue_id>.json` — **Only ephemeral JSON:** written each epoch while an experiment runs, deleted when it finishes.
- `dashboard/config_builder.py` — Shared logic to derive experiment list from sweep params.
- `dashboard/db.py` — SQLite access layer.

**First-time setup:** Create the DB once (from project root):
```bash
python -m dashboard.migrate_json_to_db
```
This creates `dashboard.db` and tables; if you have existing `sweeps.json` / `queues.json` / `history.json` it imports them, otherwise the DB starts empty.

On Windows, starting a queue opens a **new console window** for that queue. You can close the Streamlit app; the queue keeps running.
