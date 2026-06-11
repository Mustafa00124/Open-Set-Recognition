"""Agent-facing experiment queue API.

These helpers are the stable entrypoint for running Home-page experiments from
scripts or agents. They use the same queue records, sweep records, progress
files, and runner process as the Streamlit queue cards, so work launched here
remains visible in the dashboard.
"""

from __future__ import annotations

from typing import Any

from dashboard import data
from dashboard.services.home.queue_state import derive_queue_monitor_state, ensure_fixed_queues
from dashboard.services.home.runner import queue_play_updates, read_progress, reset_queue_to_idle, start_queue_runner
from dashboard.services.home.sweeps import SweepSpec, build_and_enqueue_sweep


def list_home_queues() -> list[dict[str, Any]]:
    """Ensure and return the fixed Home queues in display order."""
    return ensure_fixed_queues()


def resolve_queue_id(queue: str = "Queue A") -> str:
    """Resolve a queue label or id to the persisted queue id."""
    wanted = str(queue or "").strip()
    queues = list_home_queues()
    for item in queues:
        if str(item.get("id")) == wanted or str(item.get("name")) == wanted:
            return str(item["id"])
    labels = ", ".join(str(q.get("name")) for q in queues)
    raise ValueError(f"Unknown queue {wanted!r}. Available queues: {labels}")


def enqueue_sweep(
    spec: SweepSpec | dict[str, Any],
    *,
    queue: str = "Queue A",
    sweep_name: str = "Agent sweep",
) -> dict[str, Any]:
    """Create a sweep and attach it to a Home queue without starting it."""
    queue_id = resolve_queue_id(queue)
    result = build_and_enqueue_sweep(queue_id=queue_id, spec=spec, sweep_name=sweep_name)
    result["queue_id"] = queue_id
    result["queue"] = data.get_queue(queue_id)
    return result


def start_queue(queue: str = "Queue A") -> dict[str, Any]:
    """Start a Home queue runner through the same path as the UI Play button."""
    queue_id = resolve_queue_id(queue)
    queue_row = data.get_queue(queue_id)
    if not queue_row:
        raise ValueError(f"Queue {queue!r} was not found.")
    if not (queue_row.get("sweep_ids") or []):
        raise ValueError(f"Queue {queue_row.get('name') or queue_id} has no sweeps to run.")
    if str(queue_row.get("status") or "").lower() == "running":
        return {"ok": True, "message": "Queue is already running.", "queue_id": queue_id, "queue": queue_row}
    data.update_queue(queue_id, **queue_play_updates(queue_row))
    launch_meta = start_queue_runner(queue_id)
    return {
        "ok": True,
        "message": f"Started {queue_row.get('name') or queue_id}.",
        "queue_id": queue_id,
        "queue": data.get_queue(queue_id),
        "launch": launch_meta,
    }


def enqueue_and_start_sweep(
    spec: SweepSpec | dict[str, Any],
    *,
    queue: str = "Queue A",
    sweep_name: str = "Agent sweep",
) -> dict[str, Any]:
    """Create a sweep, enqueue it, and start the Home queue runner."""
    enqueue_result = enqueue_sweep(spec, queue=queue, sweep_name=sweep_name)
    if not enqueue_result.get("ok"):
        return enqueue_result
    start_result = start_queue(enqueue_result["queue_id"])
    return {
        **enqueue_result,
        "started": bool(start_result.get("ok")),
        "start": start_result,
        "queue": start_result.get("queue") or enqueue_result.get("queue"),
    }


def queue_status(queue: str = "Queue A") -> dict[str, Any]:
    """Return raw queue state plus derived card/progress state."""
    queue_id = resolve_queue_id(queue)
    queue_row = data.get_queue(queue_id)
    if not queue_row:
        raise ValueError(f"Queue {queue!r} was not found.")
    sweeps_by_id = {str(s.get("id")): s for s in (data.load_sweeps() or []) if isinstance(s, dict)}
    progress = read_progress(queue_id)
    derived = derive_queue_monitor_state(queue_row, sweeps_by_id, progress=progress)
    return {"queue_id": queue_id, "queue": queue_row, "progress": progress, "derived": derived}


def reset_home_queue(queue: str = "Queue A") -> dict[str, Any]:
    """Stop and clear a Home queue using the same reset path as the UI."""
    queue_id = resolve_queue_id(queue)
    reset_queue_to_idle(queue_id)
    return {"ok": True, "queue_id": queue_id, "queue": data.get_queue(queue_id)}
