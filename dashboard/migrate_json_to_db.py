"""
Create or bootstrap dashboard.db. Run once before first use of the dashboard.
- Creates dashboard.db and tables if missing (no JSON fallback).
- If sweeps.json / queues.json / history.json exist, imports them; otherwise leaves DB empty.

Run from project root: python -m dashboard.migrate_json_to_db
"""
import json
from pathlib import Path
from datetime import datetime

DASHBOARD_DIR = Path(__file__).resolve().parent
SWEEPS_FILE = DASHBOARD_DIR / "sweeps.json"
QUEUES_FILE = DASHBOARD_DIR / "queues.json"
HISTORY_FILE = DASHBOARD_DIR / "history.json"

try:
    from dashboard import db
except ImportError:
    import db


def _config_key(c):
    """Stable key for matching a config to (sweep_id, exp_index)."""
    return (c.get("dataset"), c.get("method"), c.get("init_seed"), c.get("known_classes"), c.get("epochs_classifier"))


def _find_sweep_exp_index(sweeps, config):
    """Return (sweep_id, exp_index) for this config by scanning sweeps' experiments."""
    key = _config_key(config)
    for s in sweeps:
        exps = db.get_sweep_experiments(s["id"])
        for idx, cfg in enumerate(exps):
            if _config_key(cfg) == key:
                return s["id"], idx
    return None, None


def migrate():
    db.init_db()
    # 1. Sweeps: store params only (from JSON if present)
    if SWEEPS_FILE.exists():
        with open(SWEEPS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        sweeps = data.get("sweeps", [])
        for s in sweeps:
            db.save_sweep({
                "id": s["id"],
                "name": s["name"],
                "created_at": s["created_at"],
                "params": s.get("params", {}),
            })
        print(f"Migrated {len(sweeps)} sweeps from sweeps.json.")
    else:
        sweeps = []
        print("No sweeps.json; sweeps table empty.")

    # 2. Queues and queue_sweeps, queue_results
    if QUEUES_FILE.exists():
        with open(QUEUES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        queues = data.get("queues", [])
        sweep_list = db.load_sweeps()
        for q in queues:
            qid = q["id"]
            with db._conn() as c:
                c.execute(
                    "INSERT OR REPLACE INTO queues (id, name, created_at, status, current_index, current_sweep_id, current_exp_index, "
                    "current_minimal, runner_pid, progress_file, started_at, ended_at, cancel_requested) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        qid,
                        q.get("name", qid),
                        q.get("created_at", ""),
                        q.get("status", "pending"),
                        q.get("current_index", 0),
                        None,
                        None,
                        None,
                        q.get("runner_pid"),
                        q.get("progress_file"),
                        q.get("started_at"),
                        q.get("ended_at"),
                        1 if q.get("cancel_requested") else 0,
                    ),
                )
                c.execute("DELETE FROM queue_sweeps WHERE queue_id = ?", (qid,))
                for pos, sid in enumerate(q.get("sweep_ids") or []):
                    c.execute("INSERT INTO queue_sweeps (queue_id, sweep_id, position) VALUES (?, ?, ?)", (qid, sid, pos))
                # Current: resolve from queue.current (full config) to sweep_id, exp_index
                cur = q.get("current")
                if cur:
                    sid, eidx = _find_sweep_exp_index(sweep_list, cur)
                    if sid is not None:
                        c.execute("UPDATE queues SET current_sweep_id = ?, current_exp_index = ?, current_minimal = ? WHERE id = ?", (sid, eidx, json.dumps(db._minimal_current(cur)), qid))
                # Completed/failed: resolve each to (sweep_id, exp_index) and insert queue_results
                for item in q.get("completed") or []:
                    cfg = item.get("config", item)
                    sid, eidx = _find_sweep_exp_index(sweep_list, cfg)
                    if sid is not None:
                        c.execute(
                            "INSERT INTO queue_results (queue_id, sweep_id, exp_index, status, log_snippet, finished_at) VALUES (?, ?, ?, ?, ?, ?)",
                            (qid, sid, eidx, "completed", (item.get("log_preview") or "")[:1000], datetime.now().isoformat()),
                        )
                for item in q.get("failed") or []:
                    cfg = item.get("config", item)
                    sid, eidx = _find_sweep_exp_index(sweep_list, cfg)
                    if sid is not None:
                        c.execute(
                            "INSERT INTO queue_results (queue_id, sweep_id, exp_index, status, log_snippet, finished_at) VALUES (?, ?, ?, ?, ?, ?)",
                            (qid, sid, eidx, "failed", (item.get("log_preview") or "")[:1000], datetime.now().isoformat()),
                        )
        print(f"Migrated {len(queues)} queues from queues.json.")
    else:
        print("No queues.json; queues table empty.")
    # 3. History
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
        if isinstance(history, list):
            for h in history:
                db.append_history(
                    h.get("queue_id", h.get("run_id", "")),
                    h.get("name", ""),
                    h.get("started_at", ""),
                    h.get("ended_at", ""),
                    h.get("total", 0),
                    h.get("completed_count", 0),
                    h.get("failed_count", 0),
                    h.get("status", "completed"),
                )
            print(f"Migrated {len(history)} history entries from history.json.")
    else:
        print("No history.json.")
    print("Done. dashboard.db is ready.")


if __name__ == "__main__":
    migrate()
