"""
Data layer: Sweeps and Queues (SQLite-backed, no redundancy).
Experiment = one main.py run (single config).
Sweep = params only; experiments derived via config_builder.
Queue = ordered sweep refs; experiments derived; completed/failed stored by ref in queue_results.
"""
import re
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent

try:
    from dashboard import db
except ImportError:
    import db


def load_sweeps():
    return db.load_sweeps()


def next_sweep_index_for_q_tag(q_tag: str):
    """Next per-queue index n for ids like `sweep-{n}-{q_tag}` (e.g. sweep-2-Q1). Legacy ids without tag ignored."""
    nmax = 0
    esc = re.escape(str(q_tag).strip())
    pat = re.compile(rf"^sweep-(\d+)-{esc}$", re.IGNORECASE)
    for s in load_sweeps():
        m = pat.match(str(s.get("id", "")))
        if m:
            nmax = max(nmax, int(m.group(1)))
    return nmax + 1


def save_sweeps(sweeps):
    # Normalize: keep only id, name, created_at, params (drop experiments)
    normalized = []
    for s in sweeps:
        normalized.append({
            "id": s["id"],
            "name": s["name"],
            "created_at": s["created_at"],
            "params": s.get("params", {}),
        })
    db.save_sweeps(normalized)


def get_sweep(sweep_id):
    return db.get_sweep(sweep_id)


def get_sweep_experiments(sweep_id):
    return db.get_sweep_experiments(sweep_id)


def load_queues():
    return db.load_queues()


def get_queue(queue_id):
    return db.get_queue(queue_id)


def update_queue(queue_id, **updates):
    return db.update_queue(queue_id, **updates)


def add_queue(queue_dict):
    """Insert a new queue (e.g. when user clicks + Add queue or Create empty queue)."""
    return db.add_queue(queue_dict)


def get_queue_experiments_for_runner(queue_id):
    """List of {sweep_id, exp_index, config} in queue order (for runner)."""
    return db.get_queue_experiments_for_runner(queue_id)


def append_queue_result(queue_id, sweep_id, exp_index, status, log_snippet=None, wall_seconds=None):
    """Record one completed or failed experiment."""
    return db.append_queue_result(queue_id, sweep_id, exp_index, status, log_snippet, wall_seconds=wall_seconds)


def get_queue_timing_stats(queue_id):
    """Total and per-sweep sum of experiment wall_seconds for this queue."""
    return db.get_queue_timing_stats(queue_id)


def load_timing_events_flat():
    """queue_results joined to experiment configs (for analytics Time tab)."""
    return db.load_timing_events_flat()


def clear_queue_results(queue_id):
    """Clear completed/failed for this queue."""
    return db.clear_queue_results(queue_id)


def get_queue_experiment_timeline(queue_id):
    """Finished experiments in run order (for History UI)."""
    return db.get_queue_experiment_timeline(queue_id)


def load_history():
    return db.load_history()


def append_history(queue_id, name, started_at, ended_at, total, completed_count, failed_count, status):
    return db.append_history(queue_id, name, started_at, ended_at, total, completed_count, failed_count, status)
