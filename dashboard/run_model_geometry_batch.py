"""Run learned-representation geometry for many saved model runs.

This is launched by the Models page. It executes one ``python -m geometric.rerun``
command per run and writes a compact progress JSON for Streamlit to render.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Manifest must be a JSON object.")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch learned-representation geometry runner.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    args = parser.parse_args()

    manifest = _load_manifest(args.manifest)
    items = manifest.get("items") or []
    if not isinstance(items, list):
        raise SystemExit("Manifest field 'items' must be a list.")

    progress: dict[str, Any] = {
        "status": "running",
        "started_at": _utc_now(),
        "updated_at": _utc_now(),
        "total": len(items),
        "completed": 0,
        "failed": 0,
        "current_index": None,
        "current_label": None,
        "spaces": manifest.get("spaces") or [],
        "metrics": manifest.get("metrics") or [],
        "items": [],
    }
    _write_progress(args.progress, progress)

    exit_code = 0
    for idx, item in enumerate(items):
        label = str(item.get("label") or f"run {idx + 1}")
        cmd = item.get("cmd")
        item_state = {
            "index": idx + 1,
            "label": label,
            "run_dir": item.get("run_dir"),
            "status": "running",
            "started_at": _utc_now(),
            "finished_at": None,
            "returncode": None,
        }
        progress["current_index"] = idx + 1
        progress["current_label"] = label
        progress["items"].append(item_state)
        progress["updated_at"] = _utc_now()
        _write_progress(args.progress, progress)

        try:
            if not isinstance(cmd, list) or not cmd:
                raise ValueError("Missing command list.")
            print(f"\n[{idx + 1}/{len(items)}] {label}", flush=True)
            print(" ".join(str(part) for part in cmd), flush=True)
            started = time.time()
            proc = subprocess.run([str(part) for part in cmd], stdout=sys.stdout, stderr=subprocess.STDOUT)
            item_state["returncode"] = int(proc.returncode)
            item_state["duration_seconds"] = round(time.time() - started, 2)
            if proc.returncode == 0:
                item_state["status"] = "succeeded"
                progress["completed"] += 1
            else:
                item_state["status"] = "failed"
                progress["failed"] += 1
                exit_code = 2
        except Exception as exc:
            item_state["status"] = "failed"
            item_state["error"] = str(exc)
            progress["failed"] += 1
            exit_code = 2
            traceback.print_exc()
        finally:
            item_state["finished_at"] = _utc_now()
            progress["updated_at"] = _utc_now()
            _write_progress(args.progress, progress)

    progress["status"] = "completed_with_failures" if progress["failed"] else "completed"
    progress["current_index"] = None
    progress["current_label"] = None
    progress["finished_at"] = _utc_now()
    progress["updated_at"] = _utc_now()
    _write_progress(args.progress, progress)
    print(f"\nDone. completed={progress['completed']} failed={progress['failed']} total={progress['total']}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
