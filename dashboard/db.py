"""
SQLite data layer: sweeps (params only), queues (sweep refs), queue_results (completed/failed by ref).
No redundant experiment config storage — experiments derived from sweep params.
Storage is dashboard.db only; no JSON fallback. Ephemeral current_progress_<queue_id>.json is separate (runner/main.py).
"""
import json
import sqlite3
import sys
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

DASHBOARD_DIR = Path(__file__).resolve().parent
DB_PATH = DASHBOARD_DIR / "dashboard.db"


class DashboardDBNotFoundError(Exception):
    """Raised when dashboard.db is missing. Run the dashboard once to create it."""


def _ensure_db_exists():
    """Create DB file and tables if they don't exist; otherwise no-op."""
    if not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        init_db()

# Lazy import to avoid circular import when config_builder is used from data.py
def _get_config_builder():
    root = str(DASHBOARD_DIR.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from dashboard import config_builder
    except ImportError:
        import config_builder
    return config_builder


@contextmanager
def _conn():
    c = sqlite3.connect(str(DB_PATH), timeout=15)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    """Create DB file and tables if they don't exist. Call this before first use to bootstrap."""
    with _conn() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS sweeps (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                params TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS queues (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                current_index INTEGER NOT NULL DEFAULT 0,
                current_sweep_id TEXT,
                current_exp_index INTEGER,
                current_minimal TEXT,
                runner_pid INTEGER,
                progress_file TEXT,
                started_at TEXT,
                ended_at TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS queue_sweeps (
                queue_id TEXT NOT NULL,
                sweep_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                PRIMARY KEY (queue_id, sweep_id),
                FOREIGN KEY (queue_id) REFERENCES queues(id),
                FOREIGN KEY (sweep_id) REFERENCES sweeps(id)
            );
            CREATE TABLE IF NOT EXISTS queue_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                queue_id TEXT NOT NULL,
                sweep_id TEXT NOT NULL,
                exp_index INTEGER NOT NULL,
                status TEXT NOT NULL,
                log_snippet TEXT,
                finished_at TEXT NOT NULL,
                FOREIGN KEY (queue_id) REFERENCES queues(id),
                FOREIGN KEY (sweep_id) REFERENCES sweeps(id)
            );
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                queue_id TEXT NOT NULL,
                name TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                total INTEGER NOT NULL,
                completed_count INTEGER NOT NULL,
                failed_count INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_queue_results_queue ON queue_results(queue_id);
            CREATE INDEX IF NOT EXISTS idx_queue_sweeps_queue ON queue_sweeps(queue_id);
        """)


def load_sweeps():
    """Return list of {id, name, created_at, params}. No experiments — use get_sweep_experiments(sweep_id)."""
    _ensure_db_exists()
    with _conn() as c:
        rows = c.execute("SELECT id, name, created_at, params FROM sweeps ORDER BY created_at").fetchall()
    return [
        {"id": r["id"], "name": r["name"], "created_at": r["created_at"], "params": json.loads(r["params"])}
        for r in rows
    ]


def get_sweep(sweep_id):
    """Return {id, name, created_at, params} or None."""
    _ensure_db_exists()
    with _conn() as c:
        r = c.execute("SELECT id, name, created_at, params FROM sweeps WHERE id = ?", (sweep_id,)).fetchone()
    if r is None:
        return None
    return {"id": r["id"], "name": r["name"], "created_at": r["created_at"], "params": json.loads(r["params"])}


def get_sweep_experiments(sweep_id):
    """Derive experiment configs from sweep params. Single source of truth."""
    sweep = get_sweep(sweep_id)
    if not sweep:
        return []
    cb = _get_config_builder()
    return cb.params_to_configs(sweep["params"])


def save_sweep(sweep):
    """Save or replace sweep. Expects {id, name, created_at, params}. No experiments stored."""
    _ensure_db_exists()
    params_json = json.dumps(sweep["params"]) if isinstance(sweep["params"], dict) else sweep["params"]
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO sweeps (id, name, created_at, params) VALUES (?, ?, ?, ?)",
            (sweep["id"], sweep["name"], sweep["created_at"], params_json),
        )


def save_sweeps(sweeps):
    """Replace all sweeps (for compatibility). Each item: {id, name, created_at, params}."""
    _ensure_db_exists()
    with _conn() as c:
        c.execute("DELETE FROM sweeps")
        for s in sweeps:
            params = s.get("params", {})
            params_json = json.dumps(params) if isinstance(params, dict) else params
            c.execute(
                "INSERT INTO sweeps (id, name, created_at, params) VALUES (?, ?, ?, ?)",
                (s["id"], s["name"], s["created_at"], params_json),
            )


def load_queues():
    """Return list of queue dicts with sweep_ids, status, current_*, counts. experiments/completed/failed loaded for UI."""
    _ensure_db_exists()
    with _conn() as c:
        rows = c.execute(
            "SELECT id, name, created_at, status, current_index, current_sweep_id, current_exp_index, "
            "current_minimal, runner_pid, progress_file, started_at, ended_at, cancel_requested FROM queues ORDER BY created_at"
        ).fetchall()
        result = []
        for r in rows:
            q = {
                "id": r["id"],
                "name": r["name"],
                "created_at": r["created_at"],
                "status": r["status"],
                "current_index": r["current_index"],
                "current_sweep_id": r["current_sweep_id"],
                "current_exp_index": r["current_exp_index"],
                "runner_pid": r["runner_pid"],
                "progress_file": r["progress_file"],
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
                "cancel_requested": bool(r["cancel_requested"]),
            }
            q["sweep_ids"] = _get_queue_sweep_ids(c, r["id"])
            q["experiments"] = _queue_experiments_list(r["id"], q["sweep_ids"])
            q["current"] = _queue_current_display(r["current_minimal"], r["current_sweep_id"], r["current_exp_index"])
            completed, failed = _get_queue_results(c, r["id"])
            q["completed"] = completed
            q["failed"] = failed
            result.append(q)
    return result


def _get_queue_sweep_ids(c, queue_id):
    rows = c.execute(
        "SELECT sweep_id FROM queue_sweeps WHERE queue_id = ? ORDER BY position", (queue_id,)
    ).fetchall()
    return [r["sweep_id"] for r in rows]


def _queue_experiments_list(queue_id, sweep_ids):
    """Ordered list of full configs for this queue (derived from sweeps)."""
    cb = _get_config_builder()
    experiments = []
    for sid in sweep_ids:
        experiments.extend(cb.params_to_configs(get_sweep(sid)["params"]) if get_sweep(sid) else [])
    return experiments


def _queue_current_display(current_minimal_json, current_sweep_id, current_exp_index):
    """Return config dict for 'current' display (one line). Prefer minimal; else derive from sweep+index."""
    if current_minimal_json:
        try:
            return json.loads(current_minimal_json)
        except Exception:
            pass
    if current_sweep_id is not None and current_exp_index is not None:
        exps = get_sweep_experiments(current_sweep_id)
        if 0 <= current_exp_index < len(exps):
            return exps[current_exp_index]
    return None


def _get_queue_results(c, queue_id):
    """(completed_list, failed_list) each item {config, log_snippet}. Config from sweep+exp_index."""
    completed = []
    failed = []
    for r in c.execute(
        "SELECT sweep_id, exp_index, status, log_snippet FROM queue_results WHERE queue_id = ? ORDER BY id",
        (queue_id,),
    ).fetchall():
        exps = get_sweep_experiments(r["sweep_id"])
        cfg = exps[r["exp_index"]] if r["exp_index"] < len(exps) else {}
        item = {"config": cfg, "log_snippet": r["log_snippet"] or ""}
        if r["status"] == "completed":
            completed.append(item)
        else:
            failed.append(item)
    return completed, failed


def get_queue(queue_id):
    """Single queue with experiments, completed, failed (same shape as load_queues item)."""
    _ensure_db_exists()
    with _conn() as c:
        r = c.execute(
            "SELECT id, name, created_at, status, current_index, current_sweep_id, current_exp_index, "
            "current_minimal, runner_pid, progress_file, started_at, ended_at, cancel_requested FROM queues WHERE id = ?",
            (queue_id,),
        ).fetchone()
        if r is None:
            return None
        sweep_ids = _get_queue_sweep_ids(c, queue_id)
        completed, failed = _get_queue_results(c, queue_id)
    r = dict(r)
    return {
        "id": r["id"],
        "name": r["name"],
        "created_at": r["created_at"],
        "status": r["status"],
        "current_index": r["current_index"],
        "current_sweep_id": r["current_sweep_id"],
        "current_exp_index": r["current_exp_index"],
        "runner_pid": r["runner_pid"],
        "progress_file": r["progress_file"],
        "started_at": r["started_at"],
        "ended_at": r["ended_at"],
        "cancel_requested": bool(r["cancel_requested"]),
        "sweep_ids": sweep_ids,
        "experiments": _queue_experiments_list(queue_id, sweep_ids),
        "current": _queue_current_display(r["current_minimal"], r["current_sweep_id"], r["current_exp_index"]),
        "completed": completed,
        "failed": failed,
    }


def update_queue(queue_id, **updates):
    """Update queue columns. Sweep list via sweep_ids (replaces queue_sweeps). completed/failed not in updates — use append_queue_result."""
    _ensure_db_exists()
    # Map Python names to DB columns
    col_map = {
        "status": "status",
        "current_index": "current_index",
        "current_sweep_id": "current_sweep_id",
        "current_exp_index": "current_exp_index",
        "current_minimal": "current_minimal",
        "current": "current_minimal",  # store minimal json for display
        "runner_pid": "runner_pid",
        "progress_file": "progress_file",
        "started_at": "started_at",
        "ended_at": "ended_at",
        "cancel_requested": "cancel_requested",
    }
    with _conn() as c:
        if "sweep_ids" in updates:
            sweep_ids = updates.pop("sweep_ids")
            c.execute("DELETE FROM queue_sweeps WHERE queue_id = ?", (queue_id,))
            for pos, sid in enumerate(sweep_ids):
                c.execute("INSERT INTO queue_sweeps (queue_id, sweep_id, position) VALUES (?, ?, ?)", (queue_id, sid, pos))
        if "experiments" in updates:
            updates.pop("experiments")  # never persist
        if "completed" in updates or "failed" in updates:
            if updates.get("completed") == [] and updates.get("failed") == []:
                # Must use this connection — nested clear_queue_results() opens another and locks SQLite.
                c.execute("DELETE FROM queue_results WHERE queue_id = ?", (queue_id,))
            updates.pop("completed", None)
            updates.pop("failed", None)
        for k, v in list(updates.items()):
            col = col_map.get(k, k)
            if col not in ("id", "name", "created_at"):
                if col == "current_minimal" and isinstance(v, dict):
                    v = json.dumps(_minimal_current(v)) if v else None
                elif k == "current":
                    v_min = json.dumps(_minimal_current(v)) if v else None
                    if v_min is None:
                        c.execute(
                            "UPDATE queues SET current_minimal = ?, current_sweep_id = ?, current_exp_index = ? WHERE id = ?",
                            (None, None, None, queue_id),
                        )
                    else:
                        c.execute("UPDATE queues SET current_minimal = ? WHERE id = ?", (v_min, queue_id))
                    continue
                elif col == "cancel_requested":
                    v = 1 if v else 0
                c.execute(f"UPDATE queues SET {col} = ? WHERE id = ?", (v, queue_id))
    return get_queue(queue_id)


def _minimal_current(config):
    """Small dict for current experiment display (dataset, method, init_seed, epochs_classifier, num_known_classes)."""
    if not config:
        return None
    k = config.get("known_classes", "")
    nk = config.get("num_known_classes") or (len(k.split(",")) if k else "?")
    return {
        "dataset": config.get("dataset", "?"),
        "method": config.get("method", "?"),
        "init_seed": config.get("init_seed", "?"),
        "epochs_classifier": config.get("epochs_classifier", "?"),
        "num_known_classes": nk,
        "known_classes": k,
    }


def set_queue_current(queue_id, sweep_id, exp_index, config):
    """Set current running experiment; config used for minimal display."""
    minimal = json.dumps(_minimal_current(config)) if config else None
    return update_queue(
        queue_id,
        current_sweep_id=sweep_id,
        current_exp_index=exp_index,
        current_minimal=minimal,
    )


def clear_queue_results(queue_id):
    """Remove all completed/failed entries for this queue."""
    _ensure_db_exists()
    with _conn() as c:
        c.execute("DELETE FROM queue_results WHERE queue_id = ?", (queue_id,))


def get_queue_experiment_timeline(queue_id):
    """Chronological list of finished experiments (order matches insertion / run order)."""
    _ensure_db_exists()
    with _conn() as c:
        rows = c.execute(
            "SELECT sweep_id, exp_index, status, log_snippet, finished_at FROM queue_results "
            "WHERE queue_id = ? ORDER BY id",
            (queue_id,),
        ).fetchall()
    out = []
    for r in rows:
        exps = get_sweep_experiments(r["sweep_id"])
        cfg = exps[r["exp_index"]] if 0 <= r["exp_index"] < len(exps) else {}
        out.append(
            {
                "sweep_id": r["sweep_id"],
                "exp_index": r["exp_index"],
                "config": cfg,
                "status": r["status"],
                "log_snippet": r["log_snippet"] or "",
                "finished_at": r["finished_at"],
            }
        )
    return out


def append_queue_result(queue_id, sweep_id, exp_index, status, log_snippet=None):
    """Record one completed or failed experiment (status 'completed' or 'failed')."""
    _ensure_db_exists()
    with _conn() as c:
        c.execute(
            "INSERT INTO queue_results (queue_id, sweep_id, exp_index, status, log_snippet, finished_at) VALUES (?, ?, ?, ?, ?, ?)",
            (queue_id, sweep_id, exp_index, status, (log_snippet or "")[:1000], datetime.now().isoformat()),
        )


def get_queue_experiments_for_runner(queue_id):
    """List of {sweep_id, exp_index, config} in queue order for runner. No redundancy — config from params."""
    q = get_queue(queue_id)
    if not q:
        return []
    sweep_ids = q.get("sweep_ids") or []
    result = []
    for sid in sweep_ids:
        exps = get_sweep_experiments(sid)
        for idx, cfg in enumerate(exps):
            result.append({"sweep_id": sid, "exp_index": idx, "config": cfg})
    return result


def load_history():
    """List of history entries (newest last)."""
    _ensure_db_exists()
    with _conn() as c:
        rows = c.execute(
            "SELECT queue_id, name, started_at, ended_at, total, completed_count, failed_count, status FROM history ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def append_history(queue_id, name, started_at, ended_at, total, completed_count, failed_count, status):
    _ensure_db_exists()
    with _conn() as c:
        c.execute(
            "INSERT INTO history (queue_id, name, started_at, ended_at, total, completed_count, failed_count, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (queue_id, name, started_at, ended_at, total, completed_count, failed_count, status),
        )


def add_queue(queue_dict):
    """Insert a new queue. Expects id, name, created_at; optional sweep_ids, status, etc."""
    _ensure_db_exists()
    q = queue_dict
    with _conn() as c:
        c.execute(
            "INSERT INTO queues (id, name, created_at, status, current_index, cancel_requested) VALUES (?, ?, ?, ?, 0, 0)",
            (q["id"], q["name"], q["created_at"], q.get("status", "pending")),
        )
        for pos, sid in enumerate(q.get("sweep_ids") or []):
            c.execute("INSERT INTO queue_sweeps (queue_id, sweep_id, position) VALUES (?, ?, ?)", (q["id"], sid, pos))
