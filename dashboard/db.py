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


def _migrate_schema(c):
    """Apply additive SQLite migrations (existing DBs created before new columns)."""
    cols = {row[1] for row in c.execute("PRAGMA table_info(queue_results)").fetchall()}
    if "wall_seconds" not in cols:
        c.execute("ALTER TABLE queue_results ADD COLUMN wall_seconds REAL")


def _ensure_db_exists():
    """Create DB file and tables if they don't exist; run migrations."""
    if not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        init_db()
    with _conn() as c:
        _migrate_schema(c)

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
                wall_seconds REAL,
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


def _get_sweep_experiments_cached(sweep_id, sweep_cache):
    """Return derived configs for one sweep, memoized within the current call."""
    if sweep_id not in sweep_cache:
        sweep = get_sweep(sweep_id)
        if not sweep:
            sweep_cache[sweep_id] = []
        else:
            cb = _get_config_builder()
            sweep_cache[sweep_id] = cb.params_to_configs(sweep["params"])
    return sweep_cache[sweep_id]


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
        sweep_cache = {}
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
            q["experiments"] = _queue_experiments_list(r["id"], q["sweep_ids"], sweep_cache)
            q["current"] = _queue_current_display(r["current_minimal"], r["current_sweep_id"], r["current_exp_index"])
            completed, failed = _get_queue_results(c, r["id"], sweep_cache)
            q["completed"] = completed
            q["failed"] = failed
            result.append(q)
    return result


def _get_queue_sweep_ids(c, queue_id):
    rows = c.execute(
        "SELECT sweep_id FROM queue_sweeps WHERE queue_id = ? ORDER BY position", (queue_id,)
    ).fetchall()
    return [r["sweep_id"] for r in rows]


def _queue_experiments_list(queue_id, sweep_ids, sweep_cache=None):
    """Ordered list of full configs for this queue (derived from sweeps)."""
    if sweep_cache is None:
        sweep_cache = {}
    experiments = []
    for sid in sweep_ids:
        experiments.extend(_get_sweep_experiments_cached(sid, sweep_cache))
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


def _get_queue_results(c, queue_id, sweep_cache=None):
    """(completed_list, failed_list) each item {config, log_snippet}. Config from sweep+exp_index."""
    if sweep_cache is None:
        sweep_cache = {}
    completed = []
    failed = []
    for r in c.execute(
        "SELECT sweep_id, exp_index, status, log_snippet, wall_seconds FROM queue_results WHERE queue_id = ? ORDER BY id",
        (queue_id,),
    ).fetchall():
        exps = _get_sweep_experiments_cached(r["sweep_id"], sweep_cache)
        cfg = exps[r["exp_index"]] if r["exp_index"] < len(exps) else {}
        item = {"config": cfg, "log_snippet": r["log_snippet"] or "", "wall_seconds": r["wall_seconds"]}
        if r["status"] == "completed":
            completed.append(item)
        else:
            failed.append(item)
    return completed, failed


def get_queue(queue_id):
    """Single queue with experiments, completed, failed (same shape as load_queues item)."""
    _ensure_db_exists()
    with _conn() as c:
        sweep_cache = {}
        r = c.execute(
            "SELECT id, name, created_at, status, current_index, current_sweep_id, current_exp_index, "
            "current_minimal, runner_pid, progress_file, started_at, ended_at, cancel_requested FROM queues WHERE id = ?",
            (queue_id,),
        ).fetchone()
        if r is None:
            return None
        sweep_ids = _get_queue_sweep_ids(c, queue_id)
        completed, failed = _get_queue_results(c, queue_id, sweep_cache)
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
        "experiments": _queue_experiments_list(queue_id, sweep_ids, sweep_cache),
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
        sweep_cache = {}
        rows = c.execute(
            "SELECT sweep_id, exp_index, status, log_snippet, finished_at, wall_seconds FROM queue_results "
            "WHERE queue_id = ? ORDER BY id",
            (queue_id,),
        ).fetchall()
    out = []
    for r in rows:
        exps = _get_sweep_experiments_cached(r["sweep_id"], sweep_cache)
        cfg = exps[r["exp_index"]] if 0 <= r["exp_index"] < len(exps) else {}
        out.append(
            {
                "sweep_id": r["sweep_id"],
                "exp_index": r["exp_index"],
                "config": cfg,
                "status": r["status"],
                "log_snippet": r["log_snippet"] or "",
                "finished_at": r["finished_at"],
                "wall_seconds": r["wall_seconds"],
            }
        )
    return out


def get_queue_timing_stats(queue_id):
    """Sum of recorded experiment wall times, grouped by sweep_id."""
    _ensure_db_exists()
    with _conn() as c:
        rows = c.execute(
            "SELECT sweep_id, COALESCE(SUM(wall_seconds), 0) AS s FROM queue_results WHERE queue_id = ? GROUP BY sweep_id",
            (queue_id,),
        ).fetchall()
        total_row = c.execute(
            "SELECT COALESCE(SUM(wall_seconds), 0) FROM queue_results WHERE queue_id = ?",
            (queue_id,),
        ).fetchone()
    by_sweep = {r["sweep_id"]: float(r["s"] or 0) for r in rows}
    total = float((total_row[0] if total_row else 0) or 0)
    return {"total_experiment_seconds": total, "by_sweep_id": by_sweep}


def append_queue_result(queue_id, sweep_id, exp_index, status, log_snippet=None, wall_seconds=None):
    """Record one completed or failed experiment (status 'completed' or 'failed')."""
    _ensure_db_exists()
    with _conn() as c:
        c.execute(
            "INSERT INTO queue_results (queue_id, sweep_id, exp_index, status, log_snippet, finished_at, wall_seconds) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (queue_id, sweep_id, exp_index, status, (log_snippet or "")[:1000], datetime.now().isoformat(), wall_seconds),
        )


def load_timing_events_flat():
    """
    All queue_results rows with experiment config resolved from sweeps.
    Used by Results & Analytics → Time tab (filter by result_dir and sidebar dimensions in the UI).
    """
    _ensure_db_exists()
    with _conn() as c:
        sweep_cache = {}
        rows = c.execute(
            """
            SELECT qr.id, qr.queue_id, qr.sweep_id, qr.exp_index, qr.status, qr.finished_at, qr.wall_seconds,
                   q.name AS queue_name, s.name AS sweep_name
            FROM queue_results qr
            JOIN queues q ON q.id = qr.queue_id
            LEFT JOIN sweeps s ON s.id = qr.sweep_id
            ORDER BY qr.id
            """
        ).fetchall()
    out = []
    for r in rows:
        sid = r["sweep_id"]
        idx = int(r["exp_index"])
        exps = _get_sweep_experiments_cached(sid, sweep_cache)
        if idx < 0 or idx >= len(exps):
            continue
        cfg = exps[idx]
        out.append({
            "id": r["id"],
            "queue_id": r["queue_id"],
            "queue_name": r["queue_name"] or "",
            "sweep_id": sid,
            "sweep_name": r["sweep_name"] or sid,
            "exp_index": idx,
            "status": r["status"],
            "finished_at": r["finished_at"],
            "wall_seconds": r["wall_seconds"],
            "result_dir": (cfg.get("result_dir") or "").strip(),
            "config": cfg,
        })
    return out


def get_queue_experiments_for_runner(queue_id):
    """List of {sweep_id, exp_index, config} in queue order for runner. No redundancy — config from params."""
    q = get_queue(queue_id)
    if not q:
        return []
    sweep_ids = q.get("sweep_ids") or []
    sweep_cache = {}
    result = []
    for sid in sweep_ids:
        exps = _get_sweep_experiments_cached(sid, sweep_cache)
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
