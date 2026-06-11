"""
Queue time estimation from recorded experiment wall times.

The estimator intentionally uses only runtime-relevant config dimensions and
assumes classifier epochs scale linearly. If no matching timed run exists for a
combination, that experiment remains unknown and the queue estimate becomes a
lower bound ("ambiguous, more than ...").
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path


DASHBOARD_DIR = Path(__file__).resolve().parents[2]
ESTIMATE_JSON_PATH = DASHBOARD_DIR / "queue_time_estimates.json"

_METHODS_WITH_GRABCUT = {"openmix", "openmix_og", "openmix_bank", "openmix_bank_ra", "negative"}
_SIGNATURE_FIELDS = (
    "result_dir",
    "dataset",
    "method",
    "model",
    "optimizer",
    "batch_size",
    "num_known_classes",
    "ssl_method",
    "ssl_epochs",
    "compute_bls_evt",
    "neg_integration",
    "openmix_max_grabcut",
)

try:
    from dashboard import data as dash_data
except ImportError:
    import data as dash_data  # type: ignore


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_result_dir(value):
    return str(value or "").replace("\\", "/").strip()


def _num_known_classes(cfg):
    nk = cfg.get("num_known_classes")
    if nk is not None:
        try:
            return int(nk)
        except (TypeError, ValueError):
            pass
    known = str(cfg.get("known_classes") or "").strip()
    if not known:
        return 0
    return len([x for x in known.split(",") if str(x).strip()])


def _runtime_signature(cfg):
    method = str(cfg.get("method") or "").strip()
    ssl_method = str(cfg.get("ssl_method") or "none").strip() or "none"
    sig = {
        "result_dir": _normalize_result_dir(cfg.get("result_dir")),
        "dataset": str(cfg.get("dataset") or "").strip(),
        "method": method,
        "model": str(cfg.get("model") or "").strip(),
        "optimizer": str(cfg.get("optimizer") or "").strip(),
        "batch_size": _safe_int(cfg.get("batch_size"), 0),
        "num_known_classes": _num_known_classes(cfg),
        "ssl_method": ssl_method,
        "ssl_epochs": _safe_int(cfg.get("ssl_epochs"), 0) if ssl_method != "none" else 0,
        "compute_bls_evt": bool(cfg.get("compute_bls_evt", True)),
        "neg_integration": str(cfg.get("neg_integration") or "kplus1").strip() or "kplus1",
        "openmix_max_grabcut": (
            _safe_int(cfg.get("openmix_max_grabcut"), 32) if method in _METHODS_WITH_GRABCUT else None
        ),
    }
    return sig


def _runtime_key(cfg):
    sig = _runtime_signature(cfg)
    return tuple(sig.get(field) for field in _SIGNATURE_FIELDS)


def _compact_cfg_summary(cfg):
    return {
        "result_dir": _normalize_result_dir(cfg.get("result_dir")),
        "dataset": cfg.get("dataset"),
        "method": cfg.get("method"),
        "model": cfg.get("model"),
        "optimizer": cfg.get("optimizer"),
        "epochs_classifier": _safe_int(cfg.get("epochs_classifier"), 0),
        "batch_size": _safe_int(cfg.get("batch_size"), 0),
        "cd_lr": _safe_float(cfg.get("cd_lr")),
        "weight_decay": _safe_float(cfg.get("weight_decay")),
        "momentum": _safe_float(cfg.get("momentum")),
        "known_classes": cfg.get("known_classes"),
        "num_known_classes": _num_known_classes(cfg),
        "ssl_method": cfg.get("ssl_method", "none"),
        "ssl_epochs": _safe_int(cfg.get("ssl_epochs"), 0),
        "compute_bls_evt": bool(cfg.get("compute_bls_evt", True)),
        "neg_integration": cfg.get("neg_integration", "kplus1"),
        "openmix_max_grabcut": cfg.get("openmix_max_grabcut"),
    }


def build_observed_time_catalog():
    catalog = {}
    observed_rows = []
    load_fn = getattr(dash_data, "load_timing_events_flat", None)
    if load_fn is None:
        return {"catalog": catalog, "observed_rows": observed_rows}
    for ev in load_fn():
        cfg = ev.get("config") or {}
        wall_seconds = _safe_float(ev.get("wall_seconds"))
        epochs = _safe_int(cfg.get("epochs_classifier"), 0)
        if wall_seconds is None or wall_seconds <= 0 or epochs <= 0:
            continue
        key = _runtime_key(cfg)
        sig = _runtime_signature(cfg)
        entry = catalog.setdefault(
            key,
            {
                "runtime_signature": sig,
                "per_epoch_seconds": [],
                "wall_seconds": [],
                "observed_epochs": set(),
                "samples": 0,
            },
        )
        entry["per_epoch_seconds"].append(wall_seconds / float(epochs))
        entry["wall_seconds"].append(wall_seconds)
        entry["observed_epochs"].add(epochs)
        entry["samples"] += 1
        observed_rows.append(
            {
                "runtime_signature": sig,
                "config": _compact_cfg_summary(cfg),
                "wall_seconds": wall_seconds,
                "per_epoch_seconds": wall_seconds / float(epochs),
                "queue_id": ev.get("queue_id"),
                "sweep_id": ev.get("sweep_id"),
                "exp_index": ev.get("exp_index"),
                "finished_at": ev.get("finished_at"),
            }
        )
    for entry in catalog.values():
        per_epoch = entry.pop("per_epoch_seconds")
        walls = entry.pop("wall_seconds")
        entry["per_epoch_seconds_median"] = statistics.median(per_epoch)
        entry["wall_seconds_median"] = statistics.median(walls)
        entry["observed_epochs"] = sorted(entry["observed_epochs"])
    observed_rows.sort(key=lambda x: (x.get("queue_id") or "", x.get("sweep_id") or "", x.get("exp_index") or 0))
    return {"catalog": catalog, "observed_rows": observed_rows}


def estimate_seconds_for_config(cfg, catalog):
    epochs = _safe_int(cfg.get("epochs_classifier"), 0)
    if epochs <= 0:
        return None, None
    entry = catalog.get(_runtime_key(cfg))
    if not entry:
        return None, None
    estimated = float(entry["per_epoch_seconds_median"]) * float(epochs)
    return estimated, entry


def summarize_queue_time(queue, catalog):
    queue_id = str(queue.get("id") or "")
    exps = list(dash_data.get_queue_experiments_for_runner(queue_id) or [])
    timeline = list(dash_data.get_queue_experiment_timeline(queue_id) or [])
    finished_count = min(len(timeline), len(exps))
    actual_finished_seconds = 0.0
    for row in timeline[:finished_count]:
        wall_seconds = _safe_float(row.get("wall_seconds"))
        if wall_seconds is not None and wall_seconds > 0:
            actual_finished_seconds += wall_seconds

    experiment_rows = []
    estimated_total_seconds = actual_finished_seconds
    estimated_remaining_seconds = 0.0
    unknown_total = 0
    unknown_remaining = 0

    for idx, item in enumerate(exps):
        cfg = item.get("config") or {}
        estimated_seconds, source = estimate_seconds_for_config(cfg, catalog)
        is_finished = idx < finished_count
        actual_wall = None
        if is_finished and idx < len(timeline):
            actual_wall = _safe_float(timeline[idx].get("wall_seconds"))
        if estimated_seconds is None:
            if not is_finished:
                unknown_remaining += 1
            unknown_total += 1
        else:
            if not is_finished:
                estimated_total_seconds += estimated_seconds
                estimated_remaining_seconds += estimated_seconds
        experiment_rows.append(
            {
                "queue_pos": idx + 1,
                "sweep_id": item.get("sweep_id"),
                "exp_index": item.get("exp_index"),
                "finished": is_finished,
                "actual_wall_seconds": actual_wall,
                "estimated_wall_seconds": round(estimated_seconds, 3) if estimated_seconds is not None else "?",
                "runtime_signature": source.get("runtime_signature") if source else _runtime_signature(cfg),
                "config": _compact_cfg_summary(cfg),
            }
        )

    status = "exact"
    if exps and (unknown_total > 0):
        status = "ambiguous"
    if not exps:
        status = "empty"

    return {
        "queue_id": queue_id,
        "queue_name": queue.get("name") or queue_id,
        "status": status,
        "experiments": experiment_rows,
        "total_experiments": len(exps),
        "finished_experiments": finished_count,
        "unknown_experiments": unknown_total,
        "unknown_remaining_experiments": unknown_remaining,
        "known_min_total_seconds": round(estimated_total_seconds, 3),
        "known_min_remaining_seconds": round(estimated_remaining_seconds, 3),
    }


def build_queue_estimate_payload(queues=None):
    observed = build_observed_time_catalog()
    catalog = observed["catalog"]
    if queues is None:
        queues = [q for q in (dash_data.load_queues() or []) if len(q.get("sweep_ids") or []) > 0]
    queue_summaries = [summarize_queue_time(q, catalog) for q in queues if q]
    payload = {
        "generated_at": datetime.now().isoformat(),
        "assumptions": {
            "classifier_epochs_scale_linearly": True,
            "unknown_combinations_use_question_mark": True,
            "relevant_factors": list(_SIGNATURE_FIELDS),
            "ignored_for_matching": ["init_seed", "cd_lr", "weight_decay", "momentum", "known_classes"],
        },
        "observed_timing_rows": len(observed["observed_rows"]),
        "observed_lookup": [
            {
                "runtime_signature": entry["runtime_signature"],
                "samples": entry["samples"],
                "observed_epochs": entry["observed_epochs"],
                "per_epoch_seconds_median": round(entry["per_epoch_seconds_median"], 6),
                "wall_seconds_median": round(entry["wall_seconds_median"], 6),
            }
            for entry in sorted(
                catalog.values(),
                key=lambda x: (
                    str(x["runtime_signature"].get("result_dir") or ""),
                    str(x["runtime_signature"].get("dataset") or ""),
                    str(x["runtime_signature"].get("method") or ""),
                    str(x["runtime_signature"].get("model") or ""),
                ),
            )
        ],
        "queues": queue_summaries,
    }
    return payload


def refresh_queue_time_estimates_json(queues=None, output_path=None):
    payload = build_queue_estimate_payload(queues=queues)
    path = Path(output_path) if output_path else ESTIMATE_JSON_PATH
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {str(q["queue_id"]): q for q in payload.get("queues", [])}


def format_queue_estimate_label(queue_summary, duration_formatter):
    if not queue_summary:
        return ""
    status = queue_summary.get("status")
    total_sec = float(queue_summary.get("known_min_total_seconds") or 0.0)
    rem_sec = float(queue_summary.get("known_min_remaining_seconds") or 0.0)
    unknown_total = int(queue_summary.get("unknown_experiments") or 0)
    unknown_remaining = int(queue_summary.get("unknown_remaining_experiments") or 0)

    if status == "empty":
        return ""
    if status == "exact":
        if unknown_total == 0 and rem_sec > 0:
            return f"Estimate total {duration_formatter(total_sec)} · remaining {duration_formatter(rem_sec)}"
        if unknown_total == 0:
            return f"Estimate total {duration_formatter(total_sec)}"
    if rem_sec > 0 and unknown_remaining > 0:
        return f"Estimate ambiguous · more than {duration_formatter(rem_sec)} remaining"
    if total_sec > 0 and unknown_total > 0:
        return f"Estimate ambiguous · more than {duration_formatter(total_sec)} total"
    return "Estimate ambiguous"
