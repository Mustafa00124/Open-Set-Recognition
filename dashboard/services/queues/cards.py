"""Reusable queue-card view models.

Queue cards are rendered by Streamlit today, but the shape of a queue card is
not Streamlit-specific. This module defines plain dataclasses that other pages
can populate and render with their own controls while keeping the same status,
progress, estimate, and current-experiment structure.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueueCardTheme:
    """Colors used by a queue card renderer."""

    background: str
    fill: str
    accent: str


@dataclass(frozen=True)
class QueueCardView:
    """Presentation-ready queue card data independent of any UI framework."""

    queue_id: str
    title: str
    status: str
    progress_pct: int
    current_line: str
    estimate_line: str = ""
    timing_line: str = ""
    total: int = 0
    completed: int = 0
    failed: int = 0
    waiting: int = 0
    theme: QueueCardTheme | None = None


def build_queue_card_view(
    queue,
    *,
    monitor_state,
    current_line,
    estimate_line="",
    timing_line="",
    theme=None,
):
    """Create a reusable queue card view from queue and derived monitor state."""
    total = int(monitor_state.get("total") or 0)
    done = int(monitor_state.get("done_count") or 0)
    progress = 0 if total <= 0 else max(0, min(100, round(100 * done / total)))
    return QueueCardView(
        queue_id=str(queue.get("id") or ""),
        title=str(queue.get("name") or queue.get("id") or "Queue"),
        status=str(queue.get("status") or "idle"),
        progress_pct=progress,
        current_line=current_line or "-",
        estimate_line=estimate_line or "",
        timing_line=timing_line or "",
        total=total,
        completed=int(monitor_state.get("completed_count") or 0),
        failed=int(monitor_state.get("failed_count") or 0),
        waiting=int(monitor_state.get("waiting_count") or 0),
        theme=theme,
    )
