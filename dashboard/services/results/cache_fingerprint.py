"""Fingerprint and registry helpers for Results derived caches.

The cache registry maps source result JSON files to generated cache artifacts.
It is intentionally independent of Streamlit so cache maintenance can be used
from the dashboard UI or scripts.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_CACHE_ROOT = PROJECT_ROOT / "dashboard" / "cache" / "results"
FINGERPRINT_ROOT = RESULTS_CACHE_ROOT / "fingerprints"
CACHE_INDEX_PATH = FINGERPRINT_ROOT / "cache_index.json"
SOURCE_SNAPSHOT_PATH = FINGERPRINT_ROOT / "main_results_sources.json"
CACHE_INDEX_VERSION = "results_cache_index_v1"


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


def stable_hash(payload: Any) -> str:
    raw = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def source_record(path_text: str | Path) -> dict[str, Any]:
    path = Path(path_text)
    try:
        resolved = path.resolve()
        stat = resolved.stat()
        return {
            "path": str(resolved),
            "mtime_ns": int(stat.st_mtime_ns),
            "size": int(stat.st_size),
            "exists": True,
        }
    except OSError:
        return {
            "path": str(path),
            "exists": False,
        }


def source_fingerprint(source_paths: Iterable[str | Path]) -> dict[str, Any]:
    records = sorted((source_record(p) for p in source_paths), key=lambda r: str(r.get("path", "")))
    return {
        "records": records,
        "hash": stable_hash({"cache_index_version": CACHE_INDEX_VERSION, "records": records}),
    }


def _empty_index() -> dict[str, Any]:
    return {
        "version": CACHE_INDEX_VERSION,
        "generated_at": None,
        "entries": {},
    }


def load_cache_index(index_path: Path = CACHE_INDEX_PATH) -> dict[str, Any]:
    if not index_path.is_file():
        return _empty_index()
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return _empty_index()
    if not isinstance(payload, dict) or payload.get("version") != CACHE_INDEX_VERSION:
        return _empty_index()
    payload.setdefault("entries", {})
    return payload


def save_cache_index(index: dict[str, Any], index_path: Path = CACHE_INDEX_PATH) -> Path:
    out = dict(index)
    out["version"] = CACHE_INDEX_VERSION
    out["generated_at"] = datetime.now(timezone.utc).isoformat()
    out.setdefault("entries", {})
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(out), f, indent=2, sort_keys=True)
    return index_path


def cache_entry_id(kind: str, cache_path: str | Path, parameters: dict[str, Any] | None = None) -> str:
    return stable_hash(
        {
            "kind": kind,
            "cache_path": str(Path(cache_path).resolve()),
            "parameters": parameters or {},
        }
    )


def register_cache_entry(
    *,
    kind: str,
    cache_path: str | Path,
    source_paths: Iterable[str | Path],
    parameters: dict[str, Any] | None = None,
    workspace_key: str = "main_experiments",
    dataset_scope: str = "custom",
    index_path: Path = CACHE_INDEX_PATH,
    source_fingerprint_payload: dict[str, Any] | None = None,
    store_source_records: bool = True,
    store_source_paths: bool = True,
) -> dict[str, Any]:
    cache_path = Path(cache_path)
    source_paths = [str(Path(p).resolve()) for p in source_paths if p]
    fp = source_fingerprint_payload or source_fingerprint(source_paths)
    params = _json_safe(parameters or {})
    entry_id = cache_entry_id(kind, cache_path, params)
    entry = {
        "id": entry_id,
        "kind": kind,
        "workspace_key": workspace_key,
        "dataset_scope": dataset_scope,
        "cache_path": str(cache_path.resolve()),
        "parameters": params,
        "source_paths": source_paths if store_source_paths else [],
        "source_fingerprint": fp["hash"],
        "source_records": fp["records"] if store_source_records else [],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    index = load_cache_index(index_path)
    index.setdefault("entries", {})[entry_id] = entry
    save_cache_index(index, index_path)
    return entry


def classify_cache_entry(entry: dict[str, Any]) -> dict[str, Any]:
    source_paths = entry.get("source_paths") or []
    if source_paths:
        current = source_fingerprint(source_paths)
    else:
        current = {"hash": entry.get("source_fingerprint"), "records": []}
    cache_path = Path(str(entry.get("cache_path") or ""))
    cache_exists = cache_path.is_file()
    recorded = entry.get("source_fingerprint")
    missing_sources = [r.get("path") for r in current["records"] if not r.get("exists")]
    stale = (recorded != current["hash"]) or bool(missing_sources) or not cache_exists
    reason = "fresh"
    if not cache_exists:
        reason = "cache file missing"
    elif missing_sources:
        reason = "source file missing"
    elif recorded != current["hash"]:
        reason = "source file changed"
    return {
        "entry": entry,
        "current_source_fingerprint": current["hash"],
        "current_source_records": current["records"],
        "cache_exists": cache_exists,
        "missing_sources": missing_sources,
        "stale": stale,
        "reason": reason,
    }


def scan_cache_index(index_path: Path = CACHE_INDEX_PATH) -> list[dict[str, Any]]:
    index = load_cache_index(index_path)
    entries = index.get("entries") or {}
    return [classify_cache_entry(entry) for entry in entries.values()]


def refresh_source_snapshot(source_paths: Iterable[str | Path], snapshot_path: Path = SOURCE_SNAPSHOT_PATH) -> dict[str, Any]:
    current = source_fingerprint(source_paths)
    previous = {}
    if snapshot_path.is_file():
        try:
            with open(snapshot_path, "r", encoding="utf-8") as f:
                previous = json.load(f)
        except Exception:
            previous = {}
    previous_records = {r.get("path"): r for r in previous.get("records", []) if isinstance(r, dict)}
    changed = []
    for record in current["records"]:
        old = previous_records.get(record.get("path"))
        if old != record:
            changed.append(record.get("path"))
    out = {
        "version": CACHE_INDEX_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hash": current["hash"],
        "records": current["records"],
        "changed_paths": changed,
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return out


def delete_cache_entries(entry_ids: Iterable[str], index_path: Path = CACHE_INDEX_PATH) -> int:
    index = load_cache_index(index_path)
    entries = index.get("entries") or {}
    deleted = 0
    for entry_id in list(entry_ids):
        entry = entries.pop(entry_id, None)
        if not entry:
            continue
        cache_path = Path(str(entry.get("cache_path") or ""))
        try:
            if cache_path.is_file():
                cache_path.unlink()
                deleted += 1
        except OSError:
            pass
    save_cache_index(index, index_path)
    return deleted


def delete_results_cache_root(cache_root: Path = RESULTS_CACHE_ROOT, keep_readme: bool = True) -> int:
    deleted = 0
    if not cache_root.exists():
        return deleted
    for child in cache_root.iterdir():
        if keep_readme and child.name.lower() == "readme.md":
            continue
        try:
            if child.is_dir():
                count = sum(1 for p in child.rglob("*") if p.is_file())
                shutil.rmtree(child)
                deleted += count
            elif child.is_file():
                child.unlink()
                deleted += 1
        except OSError:
            pass
    return deleted


def cache_file_summary(cache_root: Path = RESULTS_CACHE_ROOT) -> dict[str, Any]:
    files = [p for p in cache_root.rglob("*") if p.is_file()] if cache_root.exists() else []
    total_bytes = sum(p.stat().st_size for p in files if p.exists())
    by_top: dict[str, dict[str, int]] = {}
    for path in files:
        try:
            rel = path.relative_to(cache_root)
        except ValueError:
            continue
        top = rel.parts[0] if rel.parts else "."
        item = by_top.setdefault(top, {"files": 0, "bytes": 0})
        item["files"] += 1
        try:
            item["bytes"] += int(path.stat().st_size)
        except OSError:
            pass
    return {
        "root": str(cache_root),
        "files": len(files),
        "bytes": total_bytes,
        "by_top": by_top,
    }
