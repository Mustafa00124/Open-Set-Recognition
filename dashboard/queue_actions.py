"""
Shared queue helpers usable from any dashboard page (home.py, Results & Analytics, etc.).
Keeps sweep/queue creation DRY; pages import this instead of duplicating DB logic.
"""
import re
import json
import sys
from datetime import datetime
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dashboard import data
except ImportError:
    import data

QUEUE_LABELS = ["Queue A", "Queue B", "Queue C", "Queue D"]


def _queue_slot_q_tag(queue_dict):
    if not queue_dict:
        return "Q1"
    name = (queue_dict.get("name") or "").strip()
    try:
        idx = QUEUE_LABELS.index(name)
        return f"Q{idx + 1}"
    except ValueError:
        qid = str(queue_dict.get("id") or "x")
        return f"Q-{qid[:8]}"


def _next_sweep_index_for_q_tag(q_tag):
    fn = getattr(data, "next_sweep_index_for_q_tag", None)
    if callable(fn):
        return int(fn(q_tag))
    pat = re.compile(rf"^sweep-(\d+)-{re.escape(str(q_tag).strip())}$", re.IGNORECASE)
    nmax = 0
    for s in data.load_sweeps() or []:
        m = pat.match(str((s or {}).get("id", "")))
        if m:
            nmax = max(nmax, int(m.group(1)))
    return nmax + 1


def load_queue_options():
    """Return list of {id, name} for the fixed Queue A-D slots only."""
    queues = data.load_queues() or []
    by_name = {}
    for q in queues:
        if isinstance(q, dict) and q.get("id"):
            name = (q.get("name") or "").strip()
            if name in QUEUE_LABELS:
                by_name[name] = q
    return [{"id": by_name[label]["id"], "name": label} for label in QUEUE_LABELS if label in by_name]


def enqueue_explicit_sweep(queue_id, sweep_name, configs):
    """Create an explicit sweep from a list of full config dicts and append it to the given queue.
    Returns (ok: bool, message: str).
    """
    if not configs:
        return False, "No experiment configs to enqueue."
    q = data.get_queue(queue_id)
    if not q:
        return False, "Queue not found."
    q_tag = _queue_slot_q_tag(q)
    n = _next_sweep_index_for_q_tag(q_tag)
    sweep_id = f"sweep-{n}-{q_tag}"
    name = (sweep_name or "").strip() or f"Sweep {n} - {q_tag}"
    params = {"sweep_mode": "explicit", "explicit_experiments": configs}
    sweep = {"id": sweep_id, "name": name, "created_at": datetime.now().isoformat(), "params": params}
    sweeps = data.load_sweeps()
    sweeps.append(sweep)
    data.save_sweeps(sweeps)
    new_sweep_ids = list(q.get("sweep_ids") or []) + [sweep_id]
    updates = {"sweep_ids": new_sweep_ids}
    st = q.get("status")
    if st in ("idle", "done", "cancelled"):
        updates["status"] = "pending"
    data.update_queue(queue_id, **updates)
    return True, f"**{name}** ({len(configs)} experiments) added to **{q.get('name', queue_id)}**."
