"""Queue state and display-model services for the Home dashboard.

These helpers derive queue progress, compact experiment labels, fixed queue
slots, and retry-failed sweep records. They return plain dictionaries/strings
so the same state can feed Streamlit cards or future non-Streamlit views.
"""

from __future__ import annotations

import copy
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

from dashboard import cloud_queues_local as cloud_ql
from dashboard import data, db as db_layer
from dashboard.analytics_common import DATASET_DISPLAY_NAMES
from dashboard.pages.Home.constants import MODEL_DISPLAY_NAMES
from dashboard.services.home.runner import terminate_runner_process_tree
from dashboard.services.home.sweeps import save_sweep_to_queue
from study.known_layouts import get_grouped_known_layout
from study.workspaces import WORKSPACE_CONFIGS


DASHBOARD_DIR = Path(__file__).resolve().parents[2]
QUEUE_LABELS = ["Queue A", "Queue B", "Queue C", "Queue D"]
CLOUD_QUEUE_LABELS = [f"Cloud Queue {i}" for i in range(1, 9)]
CLOUD_QUEUE_FILE = DASHBOARD_DIR / "cloud_queues.json"


RERUN_FAILED_REQUIRED_KEYS = (
    "init_seed",
    "dataset",
    "known_classes",
    "method",
    "batch_size",
    "cd_lr",
    "epochs_classifier",
    "model",
    "optimizer",
    "momentum",
    "grid_size",
    "device",
    "datadir",
)


def config_ready_for_runner(cfg):
    if not cfg or not isinstance(cfg, dict):
        return False
    return all(k in cfg and cfg[k] is not None and cfg[k] != "" for k in RERUN_FAILED_REQUIRED_KEYS)


def collect_runnable_failed_configs(queue_id):
    """Chronological runnable configs from failed queue results."""
    timeline = data.get_queue_experiment_timeline(queue_id)
    out = []
    skipped = 0
    for row in timeline:
        if row.get("status") != "failed":
            continue
        cfg = row.get("config") or {}
        if not config_ready_for_runner(cfg):
            skipped += 1
            continue
        out.append(copy.deepcopy(cfg))
    return out, skipped


def enqueue_rerun_failed_sweep(queue_id):
    configs, skipped = collect_runnable_failed_configs(queue_id)
    if not configs:
        if skipped:
            return False, "No restorable failed configs; original sweep may be missing or config rows are incomplete."
        return False, "No failed experiments on this queue."
    params = {"sweep_mode": "explicit", "explicit_experiments": configs}
    ok, msg, _sweep_id = save_sweep_to_queue(
        queue_id,
        f"Rerun failed ({len(configs)})",
        params,
        configs,
        sweep_kind="Rerun failed",
        replace_queue_sweeps=True,
        clear_queue_results=True,
    )
    if ok:
        msg += " This queue now contains only this retry sweep, and queue history was cleared."
    if ok and skipped:
        msg += f" ({skipped} failed row(s) had incomplete config and were skipped.)"
    return ok, msg


def pct(done, total):
    total = max(int(total or 0), 0)
    done = max(int(done or 0), 0)
    if total <= 0:
        return 0
    return max(0, min(100, round(100 * done / total)))


def queue_progress_pct(q):
    total = len(q.get("experiments") or [])
    if total == 0:
        return 0
    done = len(q.get("completed", [])) + len(q.get("failed", []))
    return min(100, round(100 * done / total))


def parse_iso_dt(ts):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        return None


def queue_session_wall_seconds(q):
    start = parse_iso_dt(q.get("started_at"))
    if start is None:
        return None
    status = (q.get("status") or "").strip()
    end_ts = q.get("ended_at")
    end = datetime.now() if status == "running" or not end_ts else (parse_iso_dt(end_ts) or datetime.now())
    return max(0.0, (end - start).total_seconds())


def queue_status_color(status):
    colors = {
        "idle": ("#1a2a3d", "#2d3d5a", "#60a5fa"),
        "running": ("#1a3d1a", "#2d5a2d", "#4ade80"),
        "pending": ("#3d3500", "#5c4d00", "#facc15"),
        "done": ("#1a2a3d", "#2d3d5a", "#60a5fa"),
        "cancelled": ("#3d1a1a", "#5a2d2d", "#f87171"),
    }
    return colors.get(status, ("#2a2a2a", "#3d3d3d", "#94a3b8"))


def derive_queue_monitor_state(queue, sweeps_by_id, progress=None):
    """Derive queue/sweep progress in one place for cards and expanded panels."""
    experiments = list(queue.get("experiments") or [])
    total = len(experiments)
    try:
        current_index = int(queue.get("current_index", 0) or 0)
    except Exception:
        current_index = 0
    current_index = max(0, min(current_index, total))
    current_cfg = queue.get("current") or None
    running_pos = current_index if current_index < total and (queue.get("status") == "running" or current_cfg is not None) else None
    waiting_start = current_index + 1 if running_pos is not None else current_index
    completed_count = len(queue.get("completed") or [])
    failed_count = len(queue.get("failed") or [])
    done_count = min(total, completed_count + failed_count)
    sweeps = []
    exp_offset = 0
    for sid in queue.get("sweep_ids") or []:
        sweep = sweeps_by_id.get(sid) or data.get_sweep(sid)
        sname = (sweep.get("name") or sid) if sweep else sid
        sweep_exps = data.get_sweep_experiments(sid)
        count = len(sweep_exps)
        chunk = experiments[exp_offset : exp_offset + count]
        items = []
        done_in_sweep = 0
        waiting_in_sweep = 0
        running_item = None
        for local_idx, cfg in enumerate(chunk):
            qpos = exp_offset + local_idx
            if qpos < current_index:
                state = "done"
                done_in_sweep += 1
            elif running_pos is not None and qpos == running_pos:
                state = "running"
                running_item = {"config": cfg, "sweep_id": sid, "exp_index": local_idx, "queue_pos": qpos}
            else:
                state = "waiting"
                waiting_in_sweep += 1
            items.append({"config": cfg, "sweep_id": sid, "exp_index": local_idx, "queue_pos": qpos, "state": state})
        exp_offset += count
        sweeps.append(
            {
                "sweep_id": sid,
                "name": sname,
                "total": count,
                "done": done_in_sweep,
                "waiting": waiting_in_sweep,
                "remaining": max(0, count - done_in_sweep),
                "running_item": running_item,
                "items": items,
                "status": "running" if running_item else ("done" if count > 0 and done_in_sweep >= count else ("waiting" if waiting_in_sweep > 0 else "empty")),
            }
        )
    focus_sweep = next((s for s in sweeps if s.get("running_item")), None) or next((s for s in sweeps if s.get("waiting", 0) > 0), None)
    for sweep in sweeps:
        running_item = sweep.get("running_item")
        if running_item and isinstance(running_item.get("config"), dict) and running_item["config"]:
            current_cfg = running_item["config"]
            break
    epoch_now = 0
    epoch_total = 0
    if progress and current_cfg:
        try:
            epoch_now = int(progress.get("epoch", 0) or 0)
        except Exception:
            epoch_now = 0
        try:
            epoch_total = int(progress.get("total_epochs") or current_cfg.get("epochs_classifier") or 0)
        except Exception:
            epoch_total = 0
    elif current_cfg:
        try:
            epoch_total = int(current_cfg.get("epochs_classifier") or 0)
        except Exception:
            epoch_total = 0
    return {
        "total": total,
        "done_count": done_count,
        "failed_count": failed_count,
        "completed_count": completed_count,
        "running_pos": running_pos,
        "current_index": current_index,
        "waiting_start": waiting_start,
        "waiting_count": max(0, total - waiting_start),
        "current_cfg": current_cfg,
        "progress": progress,
        "epoch_now": max(0, epoch_now),
        "epoch_total": max(0, epoch_total),
        "sweeps": sweeps,
        "focus_sweep": focus_sweep,
    }


def format_queue_hp_scalar(value):
    if value is None or value == "":
        return "?"
    try:
        x = float(value)
        if x == 0.0:
            return "0"
        if abs(x) < 1e-6 or abs(x) >= 1e5:
            return f"{x:.2e}"
        return f"{x:.8f}".rstrip("0").rstrip(".") or "0"
    except (TypeError, ValueError):
        return str(value)


def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def known_preset_label(token):
    if "/" not in str(token):
        return str(token)
    count_folder, variant = str(token).split("/", 1)
    n = count_folder.replace("_known", "")
    v = "1" if variant == "variant1" else "2"
    return f"{n}KV{v}"


def method_train_to_sidebar_label_map():
    out = {}
    for ws_key in ("main_experiments", "hp_ablation", "negative_ablation", "positive_ablation"):
        cfg = WORKSPACE_CONFIGS.get(ws_key, {})
        alias_to_ablation = cfg.get("method_alias_to_ablation") or {}
        ablation_to_train = cfg.get("ablation_to_train_method") or {}
        for alias, ablation in alias_to_ablation.items():
            train = ablation_to_train.get(ablation, ablation)
            out.setdefault(train, alias)
        for method in cfg.get("available_methods") or []:
            out.setdefault(method, method)
    out.setdefault("openmix_bank", "Negative")
    out.setdefault("negative", "Negative")
    out.setdefault("openmix_bank_ra", "Combined")
    return out


def queue_method_sidebar_label(train_method):
    method = str(train_method or "").strip()
    return method_train_to_sidebar_label_map().get(method, method or "?")


def queue_uses_pool_terms(config):
    if not config or not isinstance(config, dict):
        return False
    dataset = str(config.get("dataset", "")).strip().lower()
    if dataset in {"cifar10-100", "mnist-emnist", "cifar10+cifar100", "tiny-imagenet", "imagenet"}:
        return True
    return any((str(config.get("pool") or "").strip(), str(config.get("pool_version") or "").strip(), int(safe_int(config.get("max_train_samples_per_known_class")) or 0) > 0))


def queue_pool_sidebar_label(config):
    pool = str((config or {}).get("pool") or "").strip()
    if not pool:
        return "?"
    return "A" if pool.lower() == "full" else (pool.upper() if len(pool) == 1 else pool)


def queue_pool_variant_sidebar_label(config):
    version = str((config or {}).get("pool_version") or "").strip()
    if version.lower() in {"v1000", "v500"}:
        return version
    max_per_class = int(safe_int((config or {}).get("max_train_samples_per_known_class")) or 0)
    return "Low sample" if version == "2" or max_per_class > 0 else "Standard"


def queue_known_sidebar_label(config):
    if not config or not isinstance(config, dict):
        return "?"
    dataset = str(config.get("dataset", "")).strip().lower()
    known_raw = config.get("known_classes")
    if known_raw is None or str(known_raw).strip() == "":
        nk = config.get("num_known_classes")
        return f"{nk} cls" if nk is not None else "?"
    known = str(known_raw).strip()
    if "/" in known and "_known" in known:
        return known_preset_label(known)
    try:
        ints = [int(part.strip()) for part in known.replace(",", " ").split() if part.strip()]
    except ValueError:
        return known if len(known) <= 16 else known[:13] + "..."
    if not ints:
        return "?"
    layout = get_grouped_known_layout(dataset, ints)
    if layout:
        count_folder, variant = layout
        return known_preset_label(f"{count_folder}/{variant}")
    joined = ",".join(str(x) for x in ints)
    return joined if len(joined) <= 14 else joined[:11] + "..."


def compact_exp_line(config):
    if not config or not isinstance(config, dict):
        return "-"
    dataset_raw = config.get("dataset", "?")
    dataset = DATASET_DISPLAY_NAMES.get(str(dataset_raw).strip(), str(dataset_raw))
    method = queue_method_sidebar_label(config.get("method"))
    model_raw = config.get("model", "?")
    model = MODEL_DISPLAY_NAMES.get(str(model_raw).strip(), str(model_raw))
    scope_bits = [f"Pool {queue_pool_sidebar_label(config)}", f"Pool variant {queue_pool_variant_sidebar_label(config)}"] if queue_uses_pool_terms(config) else [f"known {queue_known_sidebar_label(config)}"]
    opt_raw = str(config.get("optimizer", "?")).strip().lower()
    mom = config.get("momentum")
    opt_disp = f"sgd_{format_queue_hp_scalar(mom)}" if opt_raw == "sgd" and mom is not None and str(mom).strip() != "" else str(config.get("optimizer", "?"))
    return " | ".join(
        [
            str(dataset),
            str(method),
            str(model),
            *scope_bits,
            f"seed {config.get('init_seed', '?')}",
            f"wd: {format_queue_hp_scalar(config.get('weight_decay'))}",
            f"bs: {config.get('batch_size', '?')}",
            opt_disp,
            f"lr: {format_queue_hp_scalar(config.get('cd_lr'))}",
        ]
    )


def queue_slot_q_tag(queue_dict):
    if not queue_dict:
        return "Q1"
    name = (queue_dict.get("name") or "").strip()
    try:
        return f"Q{QUEUE_LABELS.index(name) + 1}"
    except ValueError:
        qid = str(queue_dict.get("id") or "x")
        return f"Q-{qid[:8]}"


def next_sweep_index_for_q_tag(q_tag):
    fn = getattr(data, "next_sweep_index_for_q_tag", None)
    if callable(fn):
        return int(fn(q_tag))
    import re

    pat = re.compile(rf"^sweep-(\d+)-{re.escape(str(q_tag).strip())}$", re.IGNORECASE)
    nmax = 0
    for sweep in data.load_sweeps() or []:
        m = pat.match(str((sweep or {}).get("id", "")))
        if m:
            nmax = max(nmax, int(m.group(1)))
    return nmax + 1


def ensure_fixed_queues():
    """Ensure Queue A-D exist in DB and return them in fixed order."""
    runner_start_grace_seconds = 20

    def created_at_key(q):
        try:
            return datetime.fromisoformat(q.get("created_at")) if q.get("created_at") else datetime.min
        except Exception:
            return datetime.min

    def pid_alive(pid):
        try:
            pid = int(pid)
        except Exception:
            return False
        if pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, 0, ctypes.c_ulong(pid))
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except OSError:
            return False

    def seconds_since_iso(ts):
        parsed = parse_iso_dt(ts)
        return None if parsed is None else (datetime.now() - parsed).total_seconds()

    def load_queues_safe():
        try:
            return [q for q in (data.load_queues() or []) if isinstance(q, dict) and q.get("id")]
        except Exception:
            try:
                return [q for q in (db_layer.load_queues() or []) if isinstance(q, dict) and q.get("id")]
            except Exception:
                return []

    queues = load_queues_safe()
    by_name = {}
    for queue in queues:
        name = (queue.get("name") or "").strip()
        if name and (name not in by_name or created_at_key(queue) >= created_at_key(by_name[name])):
            by_name[name] = queue

    changed = False
    for label in QUEUE_LABELS:
        queue = by_name.get(label)
        if not queue:
            continue
        if queue.get("status") == "running" and not pid_alive(queue.get("runner_pid")):
            if not queue.get("runner_pid") and seconds_since_iso(queue.get("started_at")) is not None and seconds_since_iso(queue.get("started_at")) < runner_start_grace_seconds:
                continue
            progress_file = queue.get("progress_file")
            if progress_file:
                try:
                    Path(progress_file).unlink(missing_ok=True)
                except Exception:
                    pass
            data.update_queue(queue["id"], status="pending" if (queue.get("sweep_ids") or []) else "idle", runner_pid=None, cancel_requested=False, current=None, progress_file=None, ended_at=datetime.now().isoformat())
            changed = True
        elif queue.get("status") == "pending" and not (queue.get("sweep_ids") or []):
            data.update_queue(queue["id"], status="idle")
            changed = True

    for label in QUEUE_LABELS:
        if label not in by_name:
            db_layer.add_queue({"id": str(uuid.uuid4())[:8], "name": label, "created_at": datetime.now().isoformat(), "sweep_ids": [], "status": "idle"})
            changed = True

    if changed:
        queues = load_queues_safe()
        by_name = {(q.get("name") or "").strip(): q for q in queues if (q.get("name") or "").strip()}
    return [q for q in [by_name.get(label) for label in QUEUE_LABELS] if isinstance(q, dict) and q.get("id")]


def cloud_queue_label_to_tag(label):
    try:
        return f"CQ{CLOUD_QUEUE_LABELS.index(str(label).strip()) + 1}"
    except ValueError:
        return "CQ1"


def default_cloud_queues():
    now = datetime.now().isoformat()
    return [{"id": f"cloud-q{i}", "name": label, "created_at": now, "status": "idle", "sweep_ids": [], "current": None, "completed": [], "failed": []} for i, label in enumerate(CLOUD_QUEUE_LABELS, start=1)]


def load_cloud_queues():
    if not CLOUD_QUEUE_FILE.exists():
        return []
    try:
        raw = CLOUD_QUEUE_FILE.read_text(encoding="utf-8")
        import json

        data_raw = json.loads(raw)
    except Exception:
        return []
    return [q for q in data_raw if isinstance(q, dict) and q.get("id")] if isinstance(data_raw, list) else []


def save_cloud_queues(queues):
    import json

    try:
        CLOUD_QUEUE_FILE.write_text(json.dumps(list(queues), indent=2), encoding="utf-8")
    except Exception:
        pass


def ensure_cloud_queues():
    queues = load_cloud_queues()
    by_name = {(q.get("name") or "").strip(): q for q in queues if (q.get("name") or "").strip()}
    changed = False
    for i, label in enumerate(CLOUD_QUEUE_LABELS, start=1):
        if label not in by_name:
            by_name[label] = {"id": f"cloud-q{i}", "name": label, "created_at": datetime.now().isoformat(), "status": "idle", "sweep_ids": [], "current": None, "completed": [], "failed": []}
            changed = True
    ordered = [q for q in [by_name.get(label) for label in CLOUD_QUEUE_LABELS] if isinstance(q, dict) and q.get("id")]
    if len(ordered) != len(CLOUD_QUEUE_LABELS):
        ordered = default_cloud_queues()
        changed = True
    if changed:
        save_cloud_queues(ordered)
    return ordered

