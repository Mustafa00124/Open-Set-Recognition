"""
Cloud queues (Cloud Queue 1–8) live in dashboard/cloud_queues.json, not SQLite.
Runner and dashboard use this module for load/save and experiment ordering.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

DASHBOARD_DIR = Path(__file__).resolve().parent
CLOUD_QUEUES_FILE = DASHBOARD_DIR / "cloud_queues.json"

_file_lock = threading.Lock()


def _load_raw() -> List[Dict[str, Any]]:
    if not CLOUD_QUEUES_FILE.is_file():
        return []
    try:
        raw = json.loads(CLOUD_QUEUES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    return [q for q in raw if isinstance(q, dict) and q.get("id")]


def _save_raw(queues: List[Dict[str, Any]]) -> None:
    CLOUD_QUEUES_FILE.parent.mkdir(parents=True, exist_ok=True)
    CLOUD_QUEUES_FILE.write_text(json.dumps(queues, indent=2), encoding="utf-8")


def is_cloud_queue_id(queue_id: Optional[str]) -> bool:
    return isinstance(queue_id, str) and queue_id.startswith("cloud-")


def get_cloud_queue(queue_id: str) -> Optional[Dict[str, Any]]:
    """Return one cloud queue dict merged with runner/UI defaults, or None."""
    if not is_cloud_queue_id(queue_id):
        return None
    for q in _load_raw():
        if q.get("id") == queue_id:
            return _normalize_cloud_queue(q)
    return None


def _normalize_cloud_queue(q: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(q)
    out.setdefault("current_index", 0)
    out.setdefault("runner_pid", None)
    out.setdefault("cancel_requested", False)
    out.setdefault("started_at", None)
    out.setdefault("ended_at", None)
    out.setdefault("progress_file", None)
    out.setdefault("current_sweep_id", None)
    out.setdefault("current_exp_index", None)
    out.setdefault("sweep_ids", [])
    out.setdefault("status", "idle")
    out.setdefault("name", out.get("id", "cloud"))
    out.setdefault("created_at", "")
    out["cancel_requested"] = bool(out.get("cancel_requested"))
    if out.get("runner_pid") is not None:
        try:
            out["runner_pid"] = int(out["runner_pid"])
        except (TypeError, ValueError):
            out["runner_pid"] = None
    try:
        out["current_index"] = int(out.get("current_index") or 0)
    except (TypeError, ValueError):
        out["current_index"] = 0
    return out


def update_cloud_queue(queue_id: str, **updates) -> bool:
    """Merge updates into the matching cloud queue and save. Returns False if id not found."""
    if not is_cloud_queue_id(queue_id):
        return False
    skip = {"experiments", "completed", "failed"}
    with _file_lock:
        queues = _load_raw()
        found = False
        for i, q in enumerate(queues):
            if q.get("id") != queue_id:
                continue
            found = True
            merged = dict(q)
            for k, v in updates.items():
                if k in skip:
                    continue
                if k == "current" and isinstance(v, dict):
                    try:
                        v = json.loads(json.dumps(v, default=str))
                    except Exception:
                        v = {}
                merged[k] = v
            queues[i] = merged
            break
        if not found:
            return False
        _save_raw(queues)
    return True


def cloud_queue_cancel_requested(queue_id: str) -> bool:
    q = get_cloud_queue(queue_id)
    return bool(q and q.get("cancel_requested"))


def get_cloud_queue_experiments_for_runner(queue_id: str, get_sweep_experiments_fn) -> List[Dict[str, Any]]:
    """Same shape as db.get_queue_experiments_for_runner: {sweep_id, exp_index, config}."""
    q = get_cloud_queue(queue_id)
    if not q:
        return []
    result = []
    for sid in q.get("sweep_ids") or []:
        exps = get_sweep_experiments_fn(sid) or []
        for idx, cfg in enumerate(exps):
            result.append({"sweep_id": sid, "exp_index": idx, "config": cfg})
    return result


def append_cloud_queue_finished(
    queue_id: str,
    sweep_id: str,
    exp_index: int,
    ok: bool,
    log_snippet: Optional[str],
    config: Dict[str, Any],
) -> None:
    """Append to cloud queue JSON completed/failed lists (dashboard Cloud tab)."""
    if not is_cloud_queue_id(queue_id):
        return
    cfg = dict(config) if isinstance(config, dict) else {}
    try:
        cfg = json.loads(json.dumps(cfg, default=str))
    except Exception:
        cfg = {}
    item = {"config": cfg, "log_snippet": log_snippet or ""}
    key = "completed" if ok else "failed"
    with _file_lock:
        queues = _load_raw()
        for q in queues:
            if q.get("id") != queue_id:
                continue
            q.setdefault(key, [])
            q[key].append(
                {
                    "sweep_id": sweep_id,
                    "exp_index": int(exp_index),
                    "config": item["config"],
                    "log_snippet": item["log_snippet"],
                }
            )
            break
        _save_raw(queues)
