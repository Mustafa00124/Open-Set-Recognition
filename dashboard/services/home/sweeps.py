"""Sweep creation and queue-enqueue services for Home experiments.

This module converts validated experiment selections into sweep records and
attaches those sweeps to local or cloud queues. It keeps storage mutations out
of Streamlit rendering code, which lets the dashboard and agents create the
same experiment work items through one path.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from dashboard import config_builder, data
from dashboard.services.home.config_schema import resolve_workspace_methods


@dataclass
class SweepSpec:
    """Agent-friendly sweep input object.

    Values mirror the dashboard selections. List-valued fields create a sweep
    over the Cartesian product handled by ``dashboard.config_builder``.
    """

    workspace: str = "main_experiments"
    selected_methods: list[str] = field(default_factory=lambda: ["Basic"])
    datasets: list[str] = field(default_factory=lambda: ["cifar10-100"])
    known_classes: list[str] = field(default_factory=lambda: ["5_known/variant1"])
    seeds: list[int] = field(default_factory=lambda: [2])
    epochs: list[int] = field(default_factory=lambda: [100])
    batch_sizes: list[int] = field(default_factory=lambda: [64])
    lrs: list[float] = field(default_factory=lambda: [0.001])
    weight_decays: list[float] = field(default_factory=lambda: [0.0])
    dropout: list[float] = field(default_factory=lambda: [0.0])
    label_smoothing: list[float] = field(default_factory=lambda: [0.0])
    sampling_modes: list[str] = field(default_factory=lambda: ["uniform"])
    use_batchnorm: list[int] = field(default_factory=lambda: [1])
    models: list[str] = field(default_factory=lambda: ["SimpleCNN2"])
    optimizers: list[str] = field(default_factory=lambda: ["sgd"])
    momentum: list[float] = field(default_factory=lambda: [0.9])
    grid_sizes: list[int] = field(default_factory=lambda: [2])
    neg_integration: list[str] = field(default_factory=lambda: ["kplus1"])
    contrastive_lambda: list[float] = field(default_factory=lambda: [0.1])
    contrastive_margin: list[float] = field(default_factory=lambda: [1.0])
    ssl_method: str = "none"
    ssl_epochs: int = 10
    ssl_lr: float = 1e-3
    ssl_weight_decay: float = 1e-5
    ssl_temperature: float = 0.2
    ssl_mask_ratio: float = 0.4
    ssl_mask_block_size: int = 4
    ssl_freeze_backbone: bool = False
    compute_bls_evt: bool = True
    device: str = "cuda:0"
    datadir: str = "data"
    save_results: bool = True
    save_classifier: bool = False
    result_dir: str = "results/main_experiments/large"
    save_sample_images: bool = False
    sweep_mode: str = "full"
    hp_sample_size: int | None = None
    hp_sample_seed: int = 0


def sweep_spec_from_mapping(values: dict[str, Any]) -> SweepSpec:
    """Build a ``SweepSpec`` from a dict, ignoring unknown keys."""
    allowed = set(SweepSpec.__dataclass_fields__.keys())
    return SweepSpec(**{k: v for k, v in dict(values or {}).items() if k in allowed})


def spec_to_params(spec: SweepSpec | dict[str, Any]) -> dict[str, Any]:
    """Convert a typed spec into the params dict persisted in sweep storage."""
    if isinstance(spec, dict):
        spec = sweep_spec_from_mapping(spec)
    method_list = resolve_workspace_methods(spec.workspace, spec.selected_methods)
    return {
        "workspace": spec.workspace,
        "sweep_mode": spec.sweep_mode,
        "hp_sample_size": int(spec.hp_sample_size) if spec.hp_sample_size is not None else None,
        "hp_sample_seed": int(spec.hp_sample_seed),
        "selected_method_list": list(spec.selected_methods),
        "method_list": method_list,
        "dataset_list": list(spec.datasets),
        "known_classes_list_str": " ".join(str(x) for x in spec.known_classes),
        "init_seed_list_str": " ".join(str(x) for x in spec.seeds),
        "epochs_classifier_list_str": " ".join(str(x) for x in spec.epochs),
        "batchsize_list_str": " ".join(str(x) for x in spec.batch_sizes),
        "cd_lr_list_str": " ".join(str(x) for x in spec.lrs),
        "weight_decay_list_str": " ".join(str(x) for x in spec.weight_decays),
        "dropout_list_str": " ".join(str(x) for x in spec.dropout),
        "label_smoothing_list_str": " ".join(str(x) for x in spec.label_smoothing),
        "sampling_mode_list_str": " ".join(str(x) for x in spec.sampling_modes),
        "use_batchnorm_list_str": " ".join(str(int(x)) for x in spec.use_batchnorm),
        "model_list_str": " ".join(str(x) for x in spec.models),
        "optimizer_list_str": " ".join(str(x) for x in spec.optimizers),
        "momentum_list_str": " ".join(str(x) for x in spec.momentum),
        "grid_size_list_str": " ".join(str(x) for x in spec.grid_sizes),
        "neg_integration_list_str": " ".join(str(x) for x in spec.neg_integration),
        "contrastive_lambda_list_str": " ".join(str(x) for x in spec.contrastive_lambda),
        "contrastive_margin_list_str": " ".join(str(x) for x in spec.contrastive_margin),
        "ssl_method": spec.ssl_method,
        "ssl_epochs": int(spec.ssl_epochs),
        "ssl_lr": float(spec.ssl_lr),
        "ssl_weight_decay": float(spec.ssl_weight_decay),
        "ssl_temperature": float(spec.ssl_temperature),
        "ssl_mask_ratio": float(spec.ssl_mask_ratio),
        "ssl_mask_block_size": int(spec.ssl_mask_block_size),
        "ssl_freeze_backbone": bool(spec.ssl_freeze_backbone),
        "compute_bls_evt": bool(spec.compute_bls_evt),
        "device": spec.device,
        "datadir": spec.datadir,
        "save_results": bool(spec.save_results),
        "save_classifier": bool(spec.save_classifier if spec.save_results else False),
        "result_dir": spec.result_dir,
        "save_sample_images": bool(spec.save_sample_images),
    }


def params_to_experiments(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Build experiment configs from persisted sweep params."""
    return list(config_builder.params_to_configs(params) or [])


def spec_to_experiments(spec: SweepSpec | dict[str, Any]) -> list[dict[str, Any]]:
    """Build experiment configs directly from an agent/dashboard sweep spec."""
    return params_to_experiments(spec_to_params(spec))


def queue_slot_q_tag(queue_dict):
    """Q1..Q4 from fixed queue names; otherwise a short id-based tag."""
    if not queue_dict:
        return "Q1"
    name = (queue_dict.get("name") or "").strip()
    labels = ["Queue A", "Queue B", "Queue C", "Queue D"]
    try:
        return f"Q{labels.index(name) + 1}"
    except ValueError:
        qid = str(queue_dict.get("id") or "x")
        return f"Q-{qid[:8]}"


def next_sweep_index_for_q_tag(q_tag):
    fn = getattr(data, "next_sweep_index_for_q_tag", None)
    if callable(fn):
        return int(fn(q_tag))
    pat = re.compile(rf"^sweep-(\d+)-{re.escape(str(q_tag).strip())}$", re.IGNORECASE)
    nmax = 0
    for sweep in data.load_sweeps() or []:
        m = pat.match(str((sweep or {}).get("id", "")))
        if m:
            nmax = max(nmax, int(m.group(1)))
    return nmax + 1


def save_sweep_to_queue(
    queue_id,
    sweep_name,
    params,
    experiments,
    sweep_kind="Sweep",
    *,
    replace_queue_sweeps=False,
    clear_queue_results=False,
):
    """Persist a sweep and attach it to a local queue."""
    target_queue = data.get_queue(queue_id)
    if not target_queue:
        return False, "Could not resolve the target queue for this sweep.", None
    q_tag = queue_slot_q_tag(target_queue)
    n = next_sweep_index_for_q_tag(q_tag)
    sweep_id = f"sweep-{n}-{q_tag}"
    name = (sweep_name or "").strip() or f"{sweep_kind} {n} - {q_tag}"
    sweep = {"id": sweep_id, "name": name, "created_at": datetime.now().isoformat(), "params": params}
    sweeps = data.load_sweeps()
    sweeps.append(sweep)
    data.save_sweeps(sweeps)
    new_sweep_ids = [sweep_id] if replace_queue_sweeps else list(target_queue.get("sweep_ids") or []) + [sweep_id]
    updates = {"sweep_ids": new_sweep_ids}
    if clear_queue_results:
        updates["completed"] = []
        updates["failed"] = []
    if replace_queue_sweeps:
        updates.update(
            {
                "current_index": 0,
                "current": None,
                "runner_pid": None,
                "progress_file": None,
                "cancel_requested": False,
                "ended_at": None,
                "started_at": None,
            }
        )
    status = target_queue.get("status")
    if new_sweep_ids and status in ("idle", "done", "cancelled"):
        updates["status"] = "pending"
    elif not replace_queue_sweeps and status == "idle":
        updates["status"] = "pending"
    data.update_queue(queue_id, **updates)
    return True, f"**Sweep created:** {name} ({len(experiments)} experiments).", sweep_id


def build_and_enqueue_sweep(queue_id, spec: SweepSpec | dict[str, Any], sweep_name=""):
    """Agent-friendly one-call path: spec -> params -> experiments -> local queue."""
    params = spec_to_params(spec)
    experiments = params_to_experiments(params)
    if not experiments:
        return {"ok": False, "message": "No experiments generated.", "params": params, "experiments": []}
    ok, msg, sweep_id = save_sweep_to_queue(queue_id, sweep_name, params, experiments)
    return {
        "ok": ok,
        "message": msg,
        "sweep_id": sweep_id,
        "params": params,
        "experiments": experiments,
        "spec": asdict(spec) if isinstance(spec, SweepSpec) else dict(spec or {}),
    }
