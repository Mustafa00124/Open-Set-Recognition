"""
Model Bank: discover saved checkpoints under all workspace result dirs, grouped by
dataset → architecture (model) → method (path folder). UI helpers for the Model Bank page.
"""
from __future__ import annotations

import hashlib
import html
import importlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from dashboard.analytics_common import format_run_cell_mean_std, metric_value_for_display

DASHBOARD_DIR = Path(__file__).resolve().parent
EVAL_JOBS_DIR = DASHBOARD_DIR / "eval_jobs"
GEO_JOBS_DIR = DASHBOARD_DIR / "geom_jobs"
LATENT_PNG_JOBS_DIR = DASHBOARD_DIR / "latent_png_jobs"

# Fixed runtime settings for Model Bank compute actions (no UI).
MB_FIXED_DATADIR = "./data"
MB_FIXED_DEVICE = "cuda"
MB_FIXED_NO_BLS_EVT = True
MB_MODEL_GEOMETRY_SPACES = ("penultimate", "logits", "classifier", "circuit")
MB_GEOMETRY_SPACE_LABELS = {
    "penultimate": "Penultimate",
    "logits": "Logits",
    "classifier": "Classifier",
    "circuit": "Circuit",
    "dino": "DINO",
    "dino_penultimate": "DINO / penultimate ratios",
}


def _geometry_metric_options_for_spaces(spaces: Iterable[str]) -> list[str]:
    try:
        from geometric import rerun as geometric_rerun

        section_metrics = getattr(geometric_rerun, "SECTION_METRICS", {})
    except Exception:
        section_metrics = {}
    out: list[str] = []
    for space in spaces:
        for metric_key in section_metrics.get(str(space), []):
            metric_key = str(metric_key)
            if metric_key and metric_key not in out:
                out.append(metric_key)
    return out


def _geometry_metric_label_map() -> dict[str, dict[str, str]]:
    try:
        from geometric import learned_metrics as ga
    except Exception:
        return {}
    return {
        "penultimate": {k: v for k, v in getattr(ga, "LATENT_SPACE_METRIC_ROWS", ())},
        "logits": {k: v for k, v in getattr(ga, "LATENT_SPACE_METRIC_ROWS", ())},
        "classifier": {k: v for k, v in getattr(ga, "CLASSIFIER_SCALAR_ROWS", ())},
        "dino": {k: v for k, v in getattr(ga, "DINO_METRIC_ROWS", ())},
        "dino_penultimate": {k: v for k, v in getattr(ga, "DINO_PENULTIMATE_RATIO_ROWS", ())},
        "circuit": {
            "gated_pattern_count": "Gated pattern count",
            "weight_entropy": "Weight entropy",
        },
    }


def _geometry_metric_category(metric_key: str) -> str:
    key = str(metric_key)
    if key.startswith("prototype_") or key.startswith("weight_") or key == "condition_number" or key in {"gated_pattern_count", "weight_entropy"}:
        return "Circuit / classifier"
    if key in {"within_class_spread", "within_class_spread_macro", "within_class_spread_by_class"} or "intra" in key or "spread" in key or "density" in key or "intrinsic_dimension" in key:
        return "Intra-class"
    if (
        key.startswith("inter_centroid")
        or key in {"inter_centroid_distance", "min_centroid_distance", "separation_ratio"}
        or "neighborhood_purity" in key
        or "class_margin" in key
        or "purity_gain" in key
    ):
        return "Inter-class"
    if "isotropy" in key or "participation" in key or "jacobian" in key:
        return "Intra-class"
    return "Intra-class"


def _geometry_metric_display_label(metric_key: str, spaces: Iterable[str]) -> str:
    label_map = _geometry_metric_label_map()
    labels: list[str] = []
    for space in spaces:
        label = label_map.get(str(space), {}).get(str(metric_key))
        if label and label not in labels:
            labels.append(label)
    label = labels[0] if labels else str(metric_key)
    return f"{_geometry_metric_category(str(metric_key))}: {label}"

# Latent PNG section: short markdown per reduction (Model Bank run detail).
MB_LATENT_REDUCTION_HELP: dict[str, str] = {
    "tsne": (
        "**t-SNE** — non-linear embedding that emphasizes local neighborhoods; good for cluster structure. "
        "Tune perplexity and iterations below. Cached: `penultimate_tsne.png`, `logits_tsne.png`."
    ),
    "pca": (
        "**PCA** — fast linear projection onto leading variance directions; useful baseline. "
        "Cached: `penultimate_pca.png`, `logits_pca.png`."
    ),
    "umap": (
        "**UMAP** — non-linear; often preserves local and some global structure. Requires `umap-learn`. "
        "Cached: `penultimate_umap.png`, `logits_umap.png`."
    ),
}


def _render_mb_latent_png_preview(
    st_module: Any,
    lv_dir: Optional[Path],
    rid: str,
    plot_space: str,
) -> None:
    """Show cached penultimate/logits PNGs for one reduction (`tsne` / `pca` / `umap`)."""
    if lv_dir is None:
        st_module.caption("No `latent_visualization/…` folder for this seed yet — run **Recompute** below.")
        return
    pen_f = lv_dir / f"penultimate_{rid}.png"
    log_f = lv_dir / f"logits_{rid}.png"
    if plot_space in ("penultimate", "both"):
        st_module.markdown(f"**Penultimate** (`{rid}`)")
        if pen_f.is_file():
            st_module.image(str(pen_f), use_container_width=True)
        else:
            st_module.caption(f"No `{pen_f.name}` yet.")
    if plot_space in ("logits", "both"):
        st_module.markdown(f"**Logits** (`{rid}`)")
        if log_f.is_file():
            st_module.image(str(log_f), use_container_width=True)
        else:
            st_module.caption(f"No `{log_f.name}` yet.")


def _render_mb_saved_run_graphs(st_module: Any, run: "ModelRun", seed: int) -> None:
    """Show exact saved per-run graph PNGs for the selected checkpoint seed."""
    artifacts = [
        (
            "Loss and scores",
            run.base_dir / "graphs" / f"loss_and_scores_seed_{int(seed)}.png",
        ),
        (
            "Confusion matrix",
            run.base_dir / "confusion_matrix" / f"confusion_matrix_seed_{int(seed)}.png",
        ),
        (
            "Known/Unknown AUROC matrix",
            run.base_dir
            / "known_unknown_auroc_matrix"
            / f"known_unknown_auroc_matrix_seed_{int(seed)}.png",
        ),
    ]
    found = [(title, path) for title, path in artifacts if path.is_file()]
    if not found:
        st_module.info("No saved run graph PNGs found for this seed yet.")
        return
    tabs = st_module.tabs([title for title, _path in found])
    for tab, (title, path) in zip(tabs, found):
        with tab:
            st_module.caption(f"`{path}`")
            st_module.image(str(path), use_container_width=True)


try:
    from study.workspaces import WORKSPACE_CONFIGS, normalize_result_dir
except ImportError:
    normalize_result_dir = lambda p: str(p or "").strip() or ""

    WORKSPACE_CONFIGS = {
        "main_experiments": {
            "label": "Main Experiments",
            "result_dir": "results/main_experiments/large",
            "result_scan_dir": "results/main_experiments",
        },
        "hp_ablation": {
            "label": "HP Ablation",
            "result_dir": "results/hp_ablation/large",
            "result_scan_dir": "results/hp_ablation",
        },
        "negative_ablation": {
            "label": "Neg Ablation",
            "result_dir": "results/negative_ablation/large",
            "result_scan_dir": "results/negative_ablation",
        },
    }

_CLI_MODEL_FOLDER_TO_CANONICAL = {
    "vgg16": "VGG16BN",
    "resnet18": "ResNet18Custom",
    "simplecnnimagenet": "SimpleCNNImageNet",
    "simplecnn2imagenet": "SimpleCNN2ImageNet",
    "simplecnn3imagenet": "SimpleCNN3ImageNet",
    "simplecnn4imagenet": "SimpleCNN4ImageNet",
    "simplecnn5imagenet": "SimpleCNN5ImageNet",
}


def _canonical_model_name_mb(name: Any) -> str:
    if name is None:
        return ""
    s = str(name).strip()
    low = s.lower()
    if low in _CLI_MODEL_FOLDER_TO_CANONICAL:
        return _CLI_MODEL_FOLDER_TO_CANONICAL[low]
    return s


def _workspace_method_maps(workspace_key: str) -> tuple[dict, dict, dict]:
    ws_cfg = WORKSPACE_CONFIGS.get(workspace_key, {})
    alias_to_ablation = ws_cfg.get("method_alias_to_ablation", {}) or {}
    ablation_to_train = ws_cfg.get("ablation_to_train_method", {}) or {}
    train_to_alias: dict[str, str] = {}
    for alias, ablation in alias_to_ablation.items():
        train = ablation_to_train.get(ablation, ablation)
        train_to_alias[train] = alias
        train_to_alias[ablation] = alias
    return alias_to_ablation, ablation_to_train, train_to_alias


def disk_path_method_to_cli_method(disk_method: str, workspace_key: str) -> str:
    """Map on-disk result folder method name to CLI --method (same idea as Results & Analytics)."""
    alias_to_ablation, ablation_to_train, train_to_alias = _workspace_method_maps(workspace_key)
    base = str(disk_method or "").strip()
    for suffix in ("_kplus1", "_kk"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base == "negative":
        return "openmix_bank"
    if base == "combined":
        return "openmix_bank_ra"
    alias_for_base = train_to_alias.get(base)
    if alias_for_base:
        ablation = alias_to_ablation.get(alias_for_base, alias_for_base)
        return str(ablation_to_train.get(ablation, ablation))
    for alias, ablation in alias_to_ablation.items():
        train = ablation_to_train.get(ablation, ablation)
        if train == base or ablation == base:
            return str(train)
    return base


def _parse_hparams_ordered_dict(hparams_ordered: tuple[str, ...]) -> dict[str, Any]:
    """Parse path tokens under epochs_*/hparams/ (same rules as main._hparam_tokens_apply_to_args)."""
    d: dict[str, Any] = {}
    for t in hparams_ordered:
        if not isinstance(t, str):
            continue
        if t.startswith("batch_size_"):
            try:
                d["batch_size"] = int(t.split("_", 2)[2])
            except (IndexError, ValueError):
                pass
        elif t.startswith("lr_"):
            try:
                d["cd_lr"] = float(t[3:])
            except ValueError:
                pass
        elif t.startswith("weight_decay_"):
            try:
                d["weight_decay"] = float(t[len("weight_decay_") :])
            except ValueError:
                pass
        elif t.startswith("momentum_"):
            try:
                d["momentum"] = float(t[len("momentum_") :])
            except ValueError:
                pass
    return d


def _round_hp_float(x: Any) -> float:
    try:
        return round(float(x), 9)
    except (TypeError, ValueError):
        return 0.0


def _known_classes_normalized_csv(csv: str) -> str:
    return ",".join(x.strip() for x in str(csv or "").replace(" ", "").split(",") if x.strip())


def _queue_cfg_wall_signature(cfg: dict[str, Any]) -> Optional[tuple[Any, ...]]:
    try:
        rd = normalize_result_dir((cfg.get("result_dir") or "").strip())
        ds = str(cfg.get("dataset") or "")
        cm = str(cfg.get("method") or "").strip()
        mod = _canonical_model_name_mb(cfg.get("model"))
        opt = str(cfg.get("optimizer") or "")
        ep = int(cfg.get("epochs_classifier"))
        kc = _known_classes_normalized_csv(str(cfg.get("known_classes") or ""))
        bs = int(cfg.get("batch_size"))
        lr = _round_hp_float(cfg.get("cd_lr"))
        wd = _round_hp_float(cfg.get("weight_decay"))
        mom = _round_hp_float(cfg.get("momentum", 0.0))
        return (rd, ds, cm, mod, opt, ep, kc, bs, lr, wd, mom)
    except (TypeError, ValueError):
        return None


def _hp_from_run_for_wall_match(run: ModelRun) -> dict[str, Any]:
    d = _parse_hparams_ordered_dict(run.hparams_ordered)
    need_bs_lr_wd = ("batch_size", "cd_lr", "weight_decay")
    if d and all(k in d for k in need_bs_lr_wd):
        d.setdefault("momentum", 0.0)
        return d
    if not run.seeds:
        return {}
    js = run.base_dir / "result_json" / f"results_seed_{int(run.seeds[0])}.json"
    if not js.is_file():
        return d
    try:
        with open(js, "r", encoding="utf-8") as f:
            data = json.load(f)
        out = {
            "batch_size": int(data.get("batch_size", 0)),
            "cd_lr": float(data.get("cd_lr", 0.0)),
            "weight_decay": float(data.get("weight_decay", 0.0)),
            "momentum": float(data.get("momentum", 0.0)),
        }
        return out
    except Exception:
        return d


def _run_wall_signature(run: ModelRun, kc_csv: str, hp: dict[str, Any]) -> Optional[tuple[Any, ...]]:
    if not kc_csv or not hp or "batch_size" not in hp or "cd_lr" not in hp or "weight_decay" not in hp:
        return None
    try:
        cli = disk_path_method_to_cli_method(run.path_method, run.workspace_key)
        mod = _canonical_model_name_mb(run.model)
        rd = normalize_result_dir(run.result_dir)
        kc = _known_classes_normalized_csv(kc_csv)
        return (
            rd,
            str(run.dataset),
            str(cli).strip(),
            mod,
            str(run.optimizer),
            int(run.epochs),
            kc,
            int(hp["batch_size"]),
            _round_hp_float(hp.get("cd_lr")),
            _round_hp_float(hp.get("weight_decay")),
            _round_hp_float(hp.get("momentum", 0.0)),
        )
    except (TypeError, ValueError):
        return None


def build_queue_wall_time_lookup() -> dict[tuple[Any, ...], float]:
    """Map full signature including init_seed -> wall_seconds from dashboard queue_results."""
    out: dict[tuple[Any, ...], float] = {}
    try:
        from dashboard import data as dash_data
    except ImportError:
        try:
            import data as dash_data  # type: ignore
        except ImportError:
            return out
    if not hasattr(dash_data, "load_timing_events_flat"):
        return out
    for ev in dash_data.load_timing_events_flat():
        cfg = ev.get("config") or {}
        w = ev.get("wall_seconds")
        if w is None:
            continue
        try:
            seed = int(cfg.get("init_seed"))
        except (TypeError, ValueError):
            continue
        base = _queue_cfg_wall_signature(cfg)
        if base is None:
            continue
        try:
            out[(*base, seed)] = float(w)
        except (TypeError, ValueError):
            pass
    return out


def wall_seconds_list_for_run(run: ModelRun, lookup: dict[tuple[Any, ...], float]) -> list[float]:
    """Wall times for each saved seed that matches a queue-completed experiment."""
    if not run.seeds or not lookup:
        return []
    kc = known_classes_csv_for_latent(run, int(run.seeds[0]))
    if not kc:
        return []
    hp = _hp_from_run_for_wall_match(run)
    base = _run_wall_signature(run, kc, hp)
    if base is None:
        return []
    found: list[float] = []
    for seed in run.seeds:
        key = (*base, int(seed))
        if key in lookup:
            found.append(float(lookup[key]))
    return found


def format_wall_train_summary(walls: list[float]) -> str:
    if not walls:
        return ""
    if len(walls) == 1:
        return f"{walls[0]:.1f} s"
    import statistics

    m = statistics.mean(walls)
    sd = statistics.stdev(walls) if len(walls) > 1 else 0.0
    return f"{m:.1f} ± {sd:.1f} s (n={len(walls)})"

try:
    from dashboard.services.results.metrics import metric_value_from_result_json
except ImportError:
    metric_value_from_result_json = None

classifier_geometry_wide_frame = None  # type: ignore[misc, assignment]
geometry_metrics_wide_frame = None  # type: ignore[misc, assignment]


def _import_latent_metrics_geometry_builders(
    project_root: Optional[Path] = None,
) -> tuple[Any, Any, Optional[str]]:
    """
    Return (geometry_metrics_wide_frame, classifier_geometry_wide_frame, error).

    Uses import + reload when helpers are missing so Streamlit reruns pick up an updated
    geometric.learned_metrics (otherwise sys.modules keeps a stale module and
    ``from geometric.learned_metrics import classifier_geometry_wide_frame`` fails).
    """
    if project_root is not None:
        root = str(project_root.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
    try:
        from geometric import learned_metrics as lmu
    except ImportError as e:
        return None, None, str(e)
    if not (
        hasattr(lmu, "geometry_metrics_wide_frame")
        and hasattr(lmu, "classifier_geometry_wide_frame")
    ):
        try:
            lmu = importlib.reload(lmu)
        except ImportError as e:
            return None, None, str(e)
    _ggf = getattr(lmu, "geometry_metrics_wide_frame", None)
    _cgf = getattr(lmu, "classifier_geometry_wide_frame", None)
    if _ggf is None or _cgf is None:
        return None, None, (
            "geometric.learned_metrics missing geometry_metrics_wide_frame or classifier_geometry_wide_frame "
            f"(module: {getattr(lmu, '__file__', '?')})"
        )
    return _ggf, _cgf, None


_ggf_init, _cgf_init, _ = _import_latent_metrics_geometry_builders()
if _ggf_init is not None:
    geometry_metrics_wide_frame = _ggf_init
    classifier_geometry_wide_frame = _cgf_init


def _lazy_import_geometry_builders(project_root: Path) -> tuple[Any, Any, Optional[str]]:
    """
    Build geometry DataFrames only if geometric.learned_metrics imports. Ensures project root is on sys.path
    first (module-level import of model_bank can run before pages add PROJECT_ROOT, leaving globals None).
    """
    return _import_latent_metrics_geometry_builders(project_root)


@dataclass(frozen=True)
class ModelRun:
    """One saved run: folder that contains model_weights/ and optional result_json/."""

    workspace_key: str
    workspace_label: str
    result_dir: str
    path_method: str
    dataset: str
    known_folder: str
    model: str
    optimizer: str
    epochs: int
    hparams_ordered: tuple[str, ...]
    base_dir: Path
    seeds: tuple[int, ...]

    @property
    def card_id(self) -> str:
        return str(self.base_dir.resolve())


def _parse_saved_run_parts(rel_parts: tuple[str, ...]) -> Optional[tuple]:
    rel = tuple(rel_parts)
    if len(rel) >= 2 and rel[0] in ("small", "large"):
        rel = rel[1:]
    if len(rel) < 7:
        return None
    epochs_idx = None
    for i, part in enumerate(rel):
        if str(part).startswith("epochs_"):
            epochs_idx = i
            break
    if epochs_idx is None or epochs_idx < 5:
        return None
    path_method = rel[0]
    dataset = rel[1]
    known_folder = "/".join(rel[2 : epochs_idx - 2])
    model = rel[epochs_idx - 2]
    optimizer = rel[epochs_idx - 1]
    if not known_folder:
        return None
    epochs_folder = rel[epochs_idx]
    try:
        epochs = int(str(epochs_folder).split("_", 1)[1])
    except (IndexError, ValueError):
        return None
    after_epochs = rel[epochs_idx + 1 :]
    if after_epochs and after_epochs[0] == "hparams":
        hparams_ordered = tuple(after_epochs[1:])
    else:
        hparams_ordered = tuple(after_epochs)
    return path_method, dataset, known_folder, model, optimizer, epochs, hparams_ordered


def discover_model_runs(project_root: Path) -> list[ModelRun]:
    """Scan all workspace result directories for model_weights folders."""
    out: list[ModelRun] = []
    seen: set[str] = set()
    for ws_key, cfg in WORKSPACE_CONFIGS.items():
        scan_rel = cfg.get("result_scan_dir") or cfg.get("result_dir", "")
        if not scan_rel:
            continue
        result_path = project_root / scan_rel
        if not result_path.is_dir():
            continue
        label = cfg.get("label", ws_key)
        for mw in result_path.rglob("model_weights"):
            if not mw.is_dir():
                continue
            try:
                rel = mw.parent.relative_to(result_path).parts
            except ValueError:
                continue
            parsed = _parse_saved_run_parts(rel)
            if parsed is None:
                continue
            path_method, dataset, known_folder, model, optimizer, epochs, hparams_ordered = parsed
            seeds: list[int] = []
            for f in mw.glob("model_seed_*.pt"):
                try:
                    seeds.append(int(f.stem.replace("model_seed_", "")))
                except ValueError:
                    continue
            if not seeds:
                continue
            base_dir = mw.parent
            cid = str(base_dir.resolve())
            if cid in seen:
                continue
            seen.add(cid)
            out.append(
                ModelRun(
                    workspace_key=ws_key,
                    workspace_label=label,
                    result_dir=(cfg.get("result_dir") or scan_rel).replace("\\", "/"),
                    path_method=path_method,
                    dataset=dataset,
                    known_folder=known_folder,
                    model=model,
                    optimizer=optimizer,
                    epochs=epochs,
                    hparams_ordered=hparams_ordered,
                    base_dir=base_dir,
                    seeds=tuple(sorted(seeds)),
                )
            )
    out.sort(
        key=lambda r: (
            r.dataset,
            r.model,
            r.path_method,
            r.known_folder,
            r.optimizer,
            r.epochs,
            r.hparams_ordered,
            r.result_dir,
        )
    )
    return out


def group_runs_by_dataset_method_arch(
    runs: Iterable[ModelRun],
) -> dict[str, dict[str, dict[str, list[ModelRun]]]]:
    """dataset -> path_method (result folder) -> model (architecture) -> list of runs."""
    tree: dict[str, dict[str, dict[str, list[ModelRun]]]] = {}
    for r in runs:
        tree.setdefault(r.dataset, {}).setdefault(r.path_method, {}).setdefault(r.model, []).append(r)
    return tree


def format_hparams_line(hparams: tuple[str, ...]) -> str:
    if not hparams:
        return "—"
    return " → ".join(hparams)


def format_hparams_line_for_card(hparams: tuple[str, ...]) -> str:
    """HP path for cards: same order as on disk but omit grid_size_* (not needed on the card)."""
    filtered = [str(t) for t in hparams if not str(t).startswith("grid_size_")]
    pretty = []
    for tok in filtered:
        if tok.startswith("batch_size_"):
            pretty.append("bs_" + tok[len("batch_size_") :])
        elif tok.startswith("weight_decay_"):
            pretty.append("wd_" + tok[len("weight_decay_") :])
        elif tok.startswith("momentum_"):
            pretty.append("mom_" + tok[len("momentum_") :])
        elif tok.startswith("neg_integration_"):
            pretty.append("integration_" + tok[len("neg_integration_") :])
        else:
            pretty.append(tok)
    return format_hparams_line(tuple(pretty))


def format_known_label(known_folder: str) -> str:
    parts = str(known_folder).replace("\\", "/").split("/")
    leaf = parts[-1]
    if leaf.startswith("Known_"):
        leaf = leaf[len("Known_") :].replace("_", ", ")
    prefix = " / ".join(p.replace("_", " ") for p in parts[:-1])
    return f"{prefix} / {leaf}" if prefix else leaf


def grid_size_from_hparams(hparams: tuple[str, ...]) -> int:
    for t in hparams:
        ts = str(t)
        if ts.startswith("grid_size_"):
            try:
                return int(ts.rsplit("_", 1)[-1])
            except ValueError:
                pass
    return 4


def known_classes_csv_for_latent(run: ModelRun, seed: int) -> Optional[str]:
    """
    Comma-separated class indices for `python -m geometric.utils.latent_visualization --known_classes`.
    Prefer result_json (ground truth); else study.known_layouts for grouped presets.
    """
    js = run.base_dir / "result_json" / f"results_seed_{int(seed)}.json"
    if js.is_file():
        try:
            with open(js, "r", encoding="utf-8") as f:
                data = json.load(f)
            kc = data.get("known_classes")
            if isinstance(kc, list) and kc:
                return ",".join(str(int(x)) for x in kc)
        except Exception:
            pass
    try:
        from study.known_layouts import resolve_known_classes_value
    except ImportError:
        resolve_known_classes_value = None
    if resolve_known_classes_value is not None:
        rel = resolve_known_classes_value(run.dataset, str(run.known_folder).replace("\\", "/"))
        if rel:
            return rel
    return None


def resolve_latent_visualization_run_dir(project_root: Path, run: ModelRun, seed: int) -> Optional[Path]:
    """
    Directory under latent_visualization/.../<run_id>/ for this run (first existing candidate).
    Same candidates as latent PNG output resolution.
    """
    kf_parts = tuple(p for p in str(run.known_folder).replace("\\", "/").split("/") if p)
    if not kf_parts:
        return None
    run_id = f"{run.model}_{run.optimizer}_epochs_{run.epochs}_seed_{int(seed)}"
    for pm in (run.path_method, f"{run.path_method}_kplus1"):
        base = project_root / "latent_visualization" / pm / run.dataset / Path(*kf_parts) / run_id
        if base.is_dir():
            return base
    return None


def latent_metrics_json_path(project_root: Path, run: ModelRun, seed: int) -> Optional[Path]:
    """
    Path to geometric/<seed>.json for this run + seed, if it exists.
    """
    geometric_path = run.base_dir / "geometric" / f"geometric_seed_{int(seed)}.json"
    if geometric_path.is_file():
        return geometric_path
    return None


def load_geometry_metrics_by_seed(project_root: Path, run: ModelRun) -> dict[int, Optional[dict[str, Any]]]:
    """Full geometry payload per seed (or None if missing / unreadable)."""
    out: dict[int, Optional[dict[str, Any]]] = {}
    for seed in run.seeds:
        path = latent_metrics_json_path(project_root, run, seed)
        if path is None:
            out[seed] = None
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                out[seed] = json.load(f)
        except Exception:
            out[seed] = None
    return out


def load_seed_metrics(base_dir: Path, seeds: Iterable[int]) -> dict[int, dict[str, Any]]:
    """Load key metrics from result_json/results_seed_*.json per seed."""
    out: dict[int, dict[str, Any]] = {}
    rj = base_dir / "result_json"
    if not rj.is_dir():
        return out
    keys = (
        "auroc",
        "oscr",
        "cs_accuracy",
        "os_accuracy",
        "unknown_accuracy",
        "fpr95",
    )
    for seed in seeds:
        p = rj / f"results_seed_{seed}.json"
        if not p.is_file():
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                js = json.load(f)
        except Exception:
            continue
        row: dict[str, Any] = {}
        for k in keys:
            if metric_value_from_result_json:
                v = metric_value_from_result_json(js, k)
            else:
                v = js.get(k)
            if v is not None:
                row[k] = v
        if row:
            out[seed] = row
    return out


def _format_mb_factor_value(dim: str, value: Any) -> str:
    if value is None:
        return ""
    if dim in {"cd_lr", "weight_decay", "momentum"}:
        try:
            return f"{float(value):.4g}"
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _model_bank_config_rows(run: ModelRun, metrics: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    hp = _hp_from_run_for_wall_match(run)
    rows: list[dict[str, Any]] = []
    for seed in run.seeds:
        metric_row = metrics.get(int(seed), {})
        row = {
            "dataset": run.dataset,
            "method": run.path_method,
            "known_pool": format_known_label(run.known_folder),
            "model": run.model,
            "optimizer": run.optimizer,
            "epochs": run.epochs,
            "batch_size": hp.get("batch_size"),
            "cd_lr": hp.get("cd_lr"),
            "weight_decay": hp.get("weight_decay"),
            "momentum": hp.get("momentum"),
            "seed": int(seed),
        }
        row.update(metric_row)
        rows.append(row)
    return rows


def _render_model_bank_config_tables(st_module: Any, run: ModelRun, metrics: dict[int, dict[str, Any]]) -> None:
    try:
        import pandas as pd
    except ImportError:
        st_module.info("Install pandas to view configuration tables.")
        return
    rows = _model_bank_config_rows(run, metrics)
    if not rows:
        st_module.info("No result metrics available for configuration tables.")
        return
    df = pd.DataFrame(rows)
    metric_options = [k for k in ("auroc", "oscr", "cs_accuracy", "os_accuracy", "unknown_accuracy", "fpr95") if k in df.columns and df[k].notna().any()]
    if not metric_options:
        st_module.info("No supported metric columns found for configuration tables.")
        return
    dims = [
        ("dataset", "Dataset"),
        ("method", "Method"),
        ("known_pool", "Known pool"),
        ("model", "Model"),
        ("optimizer", "Optimizer"),
        ("epochs", "Epochs"),
        ("batch_size", "BS"),
        ("cd_lr", "LR"),
        ("weight_decay", "WD"),
        ("momentum", "Momentum"),
        ("seed", "Seed"),
    ]
    metric_key = st_module.selectbox(
        "Metric",
        options=metric_options,
        key=f"mb_config_table_metric_{hashlib.md5(run.card_id.encode('utf-8')).hexdigest()[:12]}",
        format_func=lambda k: k.replace("_", " ").upper() if k in {"auroc", "oscr"} else k.replace("_", " ").title(),
    )
    c1, c2 = st_module.columns(2)
    with c1:
        row_dim = st_module.selectbox(
            "Rows",
            options=[d for d, _label in dims],
            index=10 if len(dims) > 10 else 0,
            key=f"mb_config_table_row_{hashlib.md5(run.card_id.encode('utf-8')).hexdigest()[:12]}",
            format_func=lambda d: dict(dims).get(d, d),
        )
    with c2:
        col_candidates = [d for d, _label in dims if d != row_dim]
        col_dim = st_module.selectbox(
            "Columns",
            options=col_candidates,
            index=0,
            key=f"mb_config_table_col_{hashlib.md5(run.card_id.encode('utf-8')).hexdigest()[:12]}",
            format_func=lambda d: dict(dims).get(d, d),
        )
    row_label = dict(dims)[row_dim]
    table_map: dict[tuple[Any, Any], list[float]] = {}
    for row in rows:
        val = row.get(metric_key)
        if val is None or pd.isna(val):
            continue
        key = (row.get(row_dim), row.get(col_dim))
        table_map.setdefault(key, []).append(float(val))
    row_values = sorted({k[0] for k in table_map}, key=lambda v: _format_mb_factor_value(row_dim, v))
    col_values = sorted({k[1] for k in table_map}, key=lambda v: _format_mb_factor_value(col_dim, v))
    out_rows = []
    numeric_rows = []
    for rv in row_values:
        out = {row_label: _format_mb_factor_value(row_dim, rv)}
        numeric = {row_label: _format_mb_factor_value(row_dim, rv)}
        for cv in col_values:
            col_label = _format_mb_factor_value(col_dim, cv)
            vals = table_map.get((rv, cv), [])
            if not vals:
                out[col_label] = "-"
                numeric[col_label] = None
                continue
            ser = pd.Series(vals, dtype=float)
            mean = float(ser.mean())
            std = float(ser.std(ddof=0)) if len(ser) > 1 else 0.0
            out[col_label] = format_run_cell_mean_std(metric_key, mean, std, int(len(ser)))
            numeric[col_label] = mean
        out_rows.append(out)
        numeric_rows.append(numeric)
    if not out_rows:
        st_module.info("No table rows matched the selected layout.")
        return
    table_df = pd.DataFrame(out_rows)
    st_module.dataframe(table_df, use_container_width=True, hide_index=True)


def _seed_availability_status(run: ModelRun, expected_seed_count: int) -> str:
    """
    Seed-only status:
      - complete: run has all expected seeds for this tab bucket
      - partial: run has some expected seeds but not all
      - none: no seeds (or no overlap with expected set)
    """
    present_count = len(run.seeds or ())
    if present_count <= 0:
        return "none"
    if expected_seed_count <= 0:
        return "none"
    if present_count >= expected_seed_count:
        return "complete"
    if present_count > 0:
        return "partial"
    return "none"


def _eval_status_style(status: str) -> dict[str, str]:
    styles = {
        "complete": {
            "label": "complete",
            "accent": "#22c55e",
            "card_bg": "#16291d",
            "fill": "#1f3a29",
        },
        "partial": {
            "label": "partial",
            "accent": "#f59e0b",
            "card_bg": "#2b2416",
            "fill": "#3b311a",
        },
        "none": {
            "label": "none",
            "accent": "#9ca3af",
            "card_bg": "#1f2530",
            "fill": "#2a3342",
        },
    }
    return styles.get(status, styles["none"])


def _render_eval_status_legend() -> None:
    import streamlit as st

    legend = [
        ("complete", "Run has max seed count in this tab"),
        ("partial", "Run has fewer seeds than max in this tab"),
        ("none", "Run has no saved seeds"),
    ]
    cols = st.columns(len(legend))
    for i, (status, desc) in enumerate(legend):
        s = _eval_status_style(status)
        cols[i].markdown(
            (
                "<div style='padding:6px 8px;border:1px solid #e5e7eb;border-radius:8px;'>"
                f"<div style='display:flex;align-items:center;gap:6px;font-size:0.82rem;'>"
                f"<span style='width:10px;height:10px;border-radius:999px;display:inline-block;background:{s['accent']};'></span>"
                f"<span><strong>{html.escape(s['label'])}</strong></span></div>"
                f"<div style='font-size:0.74rem;color:#4b5563;margin-top:2px;'>{html.escape(desc)}</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def _render_run_cards_grid(
    matched: list[ModelRun],
    key_prefix: str,
    wall_lookup: Optional[dict[tuple[Any, ...], float]] = None,
) -> None:
    """Four columns; all runs visible (no pagination)."""
    import streamlit as st

    if not matched:
        st.info("No runs in this bucket.")
        return

    st.caption(
        f"**{len(matched)}** run(s) — config only; use **Open** for metrics and actions. "
        "**Train wall** shows queue-recorded time when the run matches a dashboard queue experiment."
    )
    expected_seed_count = max((len(r.seeds or ()) for r in matched), default=0)
    wl = wall_lookup or {}
    for row_start in range(0, len(matched), 4):
        row = st.columns(4)
        for col_idx in range(4):
            idx = row_start + col_idx
            if idx >= len(matched):
                break
            run = matched[idx]
            uid = hashlib.md5(run.card_id.encode("utf-8")).hexdigest()[:16]
            with row[col_idx]:
                with st.container():
                    status = _seed_availability_status(run, expected_seed_count)
                    style = _eval_status_style(status)
                    hp = format_hparams_line_for_card(run.hparams_ordered)
                    known = format_known_label(run.known_folder)
                    hp_short = hp if len(hp) <= 78 else hp[:75] + "..."
                    wall_summary = format_wall_train_summary(wall_seconds_list_for_run(run, wl))
                    wall_row = ""
                    if wall_summary:
                        wall_row = (
                            f"<div style='font-size:0.72rem;color:rgba(255,255,255,0.82);margin-top:5px;line-height:1.2;'>"
                            f"Train wall: {html.escape(wall_summary)}</div>"
                        )
                    st.markdown(
                        (
                            f"<div style='border-radius:10px;border:1px solid rgba(255,255,255,0.18);"
                            f"box-sizing:border-box;min-height:196px;padding:12px 14px;background:{style['card_bg']};margin-bottom:10px;"
                            f"position:relative;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.2);"
                            f"display:flex;flex-direction:column;'>"
                            f"<div style='position:absolute;left:0;top:0;bottom:0;width:100%;background:{style['fill']};opacity:0.40;'></div>"
                            "<div style='position:relative;z-index:1;flex:1;display:flex;flex-direction:column;min-height:0;'>"
                            f"<div style='font-size:0.92rem;color:rgba(255,255,255,0.96);font-weight:700;line-height:1.25;'>"
                            f"Known: {html.escape(known)}</div>"
                            f"<div style='font-size:0.75rem;color:rgba(255,255,255,0.88);margin-top:6px;line-height:1.25;'>"
                            f"Opt: {html.escape(run.optimizer)} | Epochs: {run.epochs} | Seeds: {len(run.seeds)}</div>"
                            f"{wall_row}"
                            f"<div style='font-size:0.74rem;color:rgba(255,255,255,0.78);margin-top:6px;line-height:1.3;flex:1;min-height:0;"
                            f"overflow:hidden;display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;word-break:break-word;'>"
                            f"HP: {html.escape(hp_short)}</div>"
                            "</div>"
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )
                    btn_key = f"{key_prefix}_{uid}_{idx}"
                    if st.button("Open", key=btn_key, use_container_width=True):
                        st.session_state["mb_selected_id"] = run.card_id
                        st.rerun()


def build_eval_cli(
    project_root: Path,
    run: ModelRun,
    seed: int,
    datadir: str,
    device: str,
    no_bls_evt: bool,
) -> list[str]:
    """CLI for main.py --eval_only (load checkpoint, run evaluate_centralized_osr, write result_json)."""
    import sys

    cmd = [
        sys.executable,
        str(project_root / "main.py"),
        "--eval_only",
        "--run_dir",
        str(run.base_dir.resolve()),
        "--init_seed",
        str(int(seed)),
        "--datadir",
        datadir,
        "--device",
        device,
    ]
    if no_bls_evt:
        cmd.append("--no_bls_evt")
    return cmd


def _pid_alive(pid: Optional[int]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _read_log_tail(path: Optional[str], max_chars: int = 3200) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:] if len(text) > max_chars else text


def _infer_job_outcome(log_text: str) -> str:
    if not log_text.strip():
        return "unknown"
    low = log_text.lower()
    if "failed to start:" in low or "traceback" in low:
        return "failed"
    if "error:" in low and "userwarning" not in low:
        return "failed"
    if "metrics saved to" in low or ("saved to" in low and "result_json" in low):
        return "succeeded"
    if "plots saved to" in low:
        return "succeeded"
    if "eval_only" in low or "results_seed" in low:
        return "succeeded"
    return "finished"


def _start_eval_background_job(project_root: Path, cmd: list[str]) -> tuple[str, Path, Optional[int]]:
    import subprocess
    import sys
    import uuid
    from datetime import datetime

    EVAL_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    log_path = EVAL_JOBS_DIR / f"{job_id}.log"
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logf = open(log_path, "w", encoding="utf-8")
    pid: Optional[int] = None
    try:
        logf.write(" ".join(cmd) + "\n\n")
        logf.flush()
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        pid = proc.pid
    except Exception as e:
        logf.write(f"Failed to start: {e}\n")
        logf.flush()
    return job_id, log_path, pid


def build_geometry_metrics_cli(
    project_root: Path,
    run: ModelRun,
    seed: int,
    datadir: str,
    device: str,
    grid_size: int,
    spaces: Iterable[str] | None = None,
    metric_keys: Iterable[str] | None = None,
) -> tuple[list[str], Optional[str]]:
    """
    geometric.rerun: loads checkpoint, runs learned-representation/circuit metrics,
    writes per-run geometric JSON. Data/DINO diversity metrics are handled on the Data page.
    Returns (argv, error_message).
    """
    import sys

    kc = known_classes_csv_for_latent(run, seed)
    if not kc:
        return [], (
            "Could not resolve **known_classes** (need **result_json** for this seed, or a grouped preset path like "
            "`5_known/variant1` under experiments/known_layouts)."
        )
    cmd = [
        sys.executable,
        "-m",
        "geometric.rerun",
        "--run_dir",
        str(run.base_dir),
        "--seed",
        str(int(seed)),
        "--datadir",
        datadir,
        "--device",
        device,
        "--spaces",
        *(list(spaces or MB_MODEL_GEOMETRY_SPACES)),
    ]
    for metric_key in metric_keys or []:
        if str(metric_key).strip():
            cmd.extend(["--metric", str(metric_key).strip()])
    return cmd, None


def _start_geometry_background_job(project_root: Path, cmd: list[str]) -> tuple[str, Path, Optional[int]]:
    import subprocess
    import sys
    import uuid
    from datetime import datetime

    GEO_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = f"geom_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    log_path = GEO_JOBS_DIR / f"{job_id}.log"
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logf = open(log_path, "w", encoding="utf-8")
    pid: Optional[int] = None
    try:
        logf.write(" ".join(cmd) + "\n\n")
        logf.flush()
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        pid = proc.pid
    except Exception as e:
        logf.write(f"Failed to start: {e}\n")
        logf.flush()
    return job_id, log_path, pid


def build_latent_png_cli(
    project_root: Path,
    run: ModelRun,
    seed: int,
    *,
    reduction: str,
    tsne_perplexity: float,
    tsne_n_iter: int,
    max_per_class: Optional[int],
    max_per_class_pct: Optional[float],
    plot_space: str,
) -> tuple[list[str], Optional[str]]:
    """Full latent visualization run for PNG output."""
    import sys

    kc = known_classes_csv_for_latent(run, seed)
    if not kc:
        return [], (
            "Could not resolve **known_classes** (need **result_json** for this seed, or a grouped preset path)."
        )
    g = grid_size_from_hparams(run.hparams_ordered)
    cmd: list[str] = [
        sys.executable,
        "-m",
        "geometric.utils.latent_visualization",
        "--reduction",
        reduction.lower().strip(),
        "--result_dir",
        run.result_dir,
        "--method",
        run.path_method,
        "--dataset",
        run.dataset,
        "--known_classes",
        kc,
        "--model",
        run.model,
        "--optimizer",
        run.optimizer,
        "--epochs_classifier",
        str(run.epochs),
        "--init_seed",
        str(int(seed)),
        "--datadir",
        MB_FIXED_DATADIR,
        "--device",
        MB_FIXED_DEVICE,
        "--grid_size",
        str(g),
        "--include_synthetic",
        "0",
        "--tsne_perplexity",
        str(tsne_perplexity),
        "--tsne_n_iter",
        str(int(tsne_n_iter)),
        "--plot_space",
        plot_space,
    ]
    if max_per_class_pct is not None:
        cmd.extend(["--max_per_class_pct", str(max_per_class_pct)])
    else:
        cmd.extend(["--max_per_class", str(int(max_per_class) if max_per_class is not None else 10)])
    return cmd, None


def _start_latent_png_background_job(project_root: Path, cmd: list[str]) -> tuple[str, Path, Optional[int]]:
    import subprocess
    import sys
    import uuid
    from datetime import datetime

    LATENT_PNG_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = f"lpng_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    log_path = LATENT_PNG_JOBS_DIR / f"{job_id}.log"
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    logf = open(log_path, "w", encoding="utf-8")
    pid: Optional[int] = None
    try:
        logf.write(" ".join(cmd) + "\n\n")
        logf.flush()
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        pid = proc.pid
    except Exception as e:
        logf.write(f"Failed to start: {e}\n")
        logf.flush()
    return job_id, log_path, pid


def _render_mb_job_mini_card(st: Any, _rid: str, kind: str, title: str) -> None:
    """Small vertical job card per compute action (eval / geom / latent_png)."""
    try:
        from streamlit_autorefresh import st_autorefresh
    except ImportError:
        st_autorefresh = None

    job = st.session_state.get(f"mb_job_{kind}_{_rid}")
    if job and _pid_alive(job.get("pid")) and st_autorefresh is not None:
        st_autorefresh(interval=2000, key=f"mb_job_autorefresh_{kind}_{_rid}")

    if not job:
        st.markdown(
            "<div style='border-radius:8px;border:1px solid rgba(255,255,255,0.18);padding:10px 12px;"
            "background:#212936;margin-bottom:8px;min-height:96px;'>"
            f"<div style='font-weight:700;font-size:0.86rem;color:rgba(255,255,255,0.95);'>{html.escape(title)}</div>"
            "<div style='font-size:0.74rem;color:rgba(255,255,255,0.68);margin-top:6px;'>idle</div></div>",
            unsafe_allow_html=True,
        )
        return

    seed = job.get("seed", "—")
    log_path = job.get("log_path", "")
    tail = _read_log_tail(str(log_path) if log_path else None)
    alive = _pid_alive(job.get("pid"))

    if alive:
        status_key = "running"
        accent = "#22d3ee"
        fill = "#164e63"
        pct = 52
        sub = "Process is running…"
    else:
        outcome = _infer_job_outcome(tail)
        if outcome == "failed":
            status_key = "failed"
            accent = "#f87171"
            fill = "#7f1d1d"
        else:
            status_key = "done"
            accent = "#4ade80"
            fill = "#14532d"
        pct = 100
        if outcome != "failed":
            if kind == "latent_png":
                sub = "Finished — press **Refresh** in this section (or reload the page) to update the PNG preview."
            elif kind == "geom":
                sub = "Finished — press **Refresh** in this section (or reload the page) to reload geometry tables."
            else:
                sub = "Finished — press **Refresh** in this section (or reload the page) to reload evaluation metrics."
        else:
            sub = "Finished with errors — see log."

    bg = "#1f2530"
    st.markdown(
        f"<div style='border-radius:8px;border:1px solid rgba(255,255,255,0.2);padding:10px 12px;background:{bg};"
        f"margin-bottom:8px;position:relative;overflow:hidden;min-height:96px;'>"
        f"<div style='position:absolute;left:0;top:0;bottom:0;width:{pct}%;background:{fill};opacity:0.5;'></div>"
        f"<div style='position:relative;z-index:1;'>"
        f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;'>"
        f"<span style='font-weight:700;font-size:0.86rem;color:rgba(255,255,255,0.96);'>{html.escape(title)}</span>"
        f"<span style='font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:{accent};"
        f"background:rgba(0,0,0,0.35);padding:2px 8px;border-radius:6px;'>{html.escape(status_key)}</span>"
        f"</div>"
        f"<div style='font-size:0.76rem;color:rgba(255,255,255,0.9);'>seed {html.escape(str(seed))}</div>"
        f"<div style='font-size:0.72rem;color:rgba(255,255,255,0.75);margin-top:5px;'>{html.escape(sub)}</div>"
        f"<div style='font-size:0.68rem;color:rgba(255,255,255,0.55);margin-top:4px;'>"
        f"{html.escape(job.get('job_id', ''))}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )
    if log_path:
        with st.expander("Log tail", expanded=False):
            st.code(tail or "(empty)", language="text")


def render_run_detail(
    project_root: Path,
    run: ModelRun,
    wall_lookup: Optional[dict[tuple[Any, ...], float]] = None,
) -> None:
    """Full run view: metrics, eval/geometry/latent PNG actions, and config."""
    import streamlit as st

    try:
        import pandas as pd
    except ImportError:
        pd = None

    st.subheader("Run details")
    _rid = hashlib.md5(run.card_id.encode("utf-8")).hexdigest()[:12]

    _mb_ds = html.escape(f"{run.dataset} · {run.model} · {run.path_method}")
    _mb_kn = html.escape(format_known_label(run.known_folder))
    _mb_hp = html.escape(format_hparams_line(run.hparams_ordered) or "—")
    wl = wall_lookup if wall_lookup is not None else build_queue_wall_time_lookup()
    _wall_sum = format_wall_train_summary(wall_seconds_list_for_run(run, wl))
    _wall_line = (
        f"<div style='color:#ea580c;margin-top:3px;'>Queue train wall <span style='opacity:0.75'>→</span> {html.escape(_wall_sum)}</div>"
        if _wall_sum
        else ""
    )
    st.markdown(
        f"<div style='font-size:0.76rem;color:#ea580c;line-height:1.5;margin:0 0 14px 0;"
        f"border-left:3px solid #f97316;padding:8px 12px;background:rgba(249,115,22,0.06);border-radius:0 8px 8px 0;'>"
        f"<div style='font-weight:600;color:#c2410c;margin-bottom:6px;letter-spacing:0.02em;'>{_mb_ds}</div>"
        f"<div style='color:#ea580c;'>Known <span style='opacity:0.75'>→</span> {_mb_kn}</div>"
        f"<div style='color:#ea580c;margin-top:3px;'>HP <span style='opacity:0.75'>→</span> {_mb_hp}</div>"
        f"{_wall_line}"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Seed")
    _seed_opts = [str(s) for s in run.seeds]
    if hasattr(st, "pills") and _seed_opts:
        _picked = st.pills(
            "Checkpoint seed",
            options=_seed_opts,
            selection_mode="single",
            default=_seed_opts[0],
            key=f"mb_seed_pills_{_rid}",
        )
    else:
        _picked = (
            st.radio("Checkpoint seed", _seed_opts, horizontal=True, key=f"mb_seed_radio_{_rid}") if _seed_opts else None
        )
    shared_seed = int(_picked) if _picked is not None else int(run.seeds[0])

    _gfix = grid_size_from_hparams(run.hparams_ordered)
    geom_cli, geom_err = build_geometry_metrics_cli(
        project_root, run, shared_seed, MB_FIXED_DATADIR, MB_FIXED_DEVICE, _gfix
    )
    eval_cli = build_eval_cli(
        project_root, run, shared_seed, MB_FIXED_DATADIR, MB_FIXED_DEVICE, MB_FIXED_NO_BLS_EVT
    )

    # --- OSR evaluation (above geometric) ---
    _h_ev, _r_ev = st.columns([5, 1])
    with _h_ev:
        st.markdown("### OSR evaluation")
    with _r_ev:
        if st.button("Refresh", key=f"mb_refresh_eval_{_rid}", help="Reload evaluation metrics from disk"):
            st.rerun()

    st.caption(
        f"Fixed: datadir **{MB_FIXED_DATADIR}**, device **{MB_FIXED_DEVICE}**, "
        f"BLS/EVT **{'skipped' if MB_FIXED_NO_BLS_EVT else 'on'}**."
    )
    metrics = load_seed_metrics(run.base_dir, run.seeds)
    if metrics and pd is not None:
        rows = []
        for s in run.seeds:
            m = metrics.get(s) if metrics else None
            row_d: dict[str, Any] = {"seed": s}
            if m:
                for k in (
                    "auroc",
                    "oscr",
                    "cs_accuracy",
                    "os_accuracy",
                    "unknown_accuracy",
                    "fpr95",
                ):
                    if k in m:
                        v = m[k]
                        row_d[k] = metric_value_for_display("auroc", v) if k == "auroc" else v
            rows.append(row_d)
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No metric rows to display.")
    else:
        st.info("No **result_json** metrics yet. Run **OSR evaluation** below after a job finishes.")

    st.markdown("### Configuration tables")
    st.caption("Detailed tables for this selected model/run. Choose any row/column layout for the available seed metrics.")
    _render_model_bank_config_tables(st, run, metrics)

    st.markdown("### Saved run graphs")
    st.caption("Exact saved PNGs for the selected seed. Averaged comparison graphs live on the Results page.")
    _render_mb_saved_run_graphs(st, run, shared_seed)

    _render_mb_job_mini_card(st, _rid, "eval", "Evaluation job")
    st.caption("**main.py --eval_only** → `result_json` + confusion outputs.")
    if st.button("Run evaluation (background)", type="primary", key=f"mb_eval_run_{_rid}"):
        job_id, log_path, pid = _start_eval_background_job(project_root, eval_cli)
        st.session_state[f"mb_job_eval_{_rid}"] = {
            "job_id": job_id,
            "log_path": str(log_path),
            "pid": pid,
            "seed": shared_seed,
        }
        st.success(f"Started `{job_id}`.")

    # --- Geometric metrics ---
    _h_geo, _r_geo = st.columns([5, 1])
    with _h_geo:
        st.markdown("### Learned representation geometry")
    with _r_geo:
        if st.button("Refresh", key=f"mb_refresh_geom_{_rid}", help="Reload geometry tables from disk"):
            st.rerun()

    st.caption(
        "Metrics here are computed on trained OSR representations, logits, and classifier weights. "
        "Input-data geometry metrics live on the Data page. "
        "From each run's **geometric/geometric_seed_<seed>.json**. "
        "Geometry cache: "
        + " · ".join(
            f"seed {_s}: **cached**" if latent_metrics_json_path(project_root, run, _s) else f"seed {_s}: **missing**"
            for _s in run.seeds
        )
    )
    if geom_err:
        st.warning(geom_err)

    _ggf, _cgf, _geom_imp_err = _lazy_import_geometry_builders(project_root)
    if _ggf is None:
        _ggf = geometry_metrics_wide_frame
    if _cgf is None:
        _cgf = classifier_geometry_wide_frame

    if _ggf is not None and _cgf is not None and pd is not None:
        geo_by_seed = load_geometry_metrics_by_seed(project_root, run)
        if not any(v is not None for v in geo_by_seed.values()):
            st.info(
                "No geometric JSON for this run yet. Use **Run learned representation geometry** below."
            )
        else:
            df_pen = _ggf(geo_by_seed, "penultimate")
            df_log = _ggf(geo_by_seed, "logits")
            df_cls = _cgf(geo_by_seed)
            st.markdown("#### Penultimate latent geometry")
            if df_pen is not None and not df_pen.empty:
                st.dataframe(df_pen, use_container_width=True, hide_index=True)
            else:
                st.caption("No penultimate metrics in saved file(s).")
            st.markdown("#### Logits latent geometry")
            if df_log is not None and not df_log.empty:
                st.dataframe(df_log, use_container_width=True, hide_index=True)
            else:
                st.caption("No logits metrics in saved file(s).")
            st.markdown("#### Classifier geometry (weight space)")
            if df_cls is not None and not df_cls.empty:
                st.dataframe(df_cls, use_container_width=True, hide_index=True)
            else:
                st.caption("No classifier metrics in saved file(s).")
    else:
        _missing: list[str] = []
        if pd is None:
            _missing.append("pandas (install with `pip install pandas` or use the same env as Streamlit)")
        if _ggf is None or _cgf is None:
            _missing.append("geometric.learned_metrics (needs project root on PYTHONPATH and working torch/numpy/sklearn)")
        _detail = f" Import error: `{_geom_imp_err}`" if _geom_imp_err else ""
        st.warning(
            "Could not build the geometry **tables** in the dashboard (background jobs can still write geometric JSON). "
            + " ".join(_missing)
            + _detail
        )

    _render_mb_job_mini_card(st, _rid, "geom", "Geometric job")
    st.caption("**python -m geometric.rerun** -> `geometric/geometric_seed_<seed>.json`")
    _space_options = list(MB_MODEL_GEOMETRY_SPACES)
    _selected_geo_spaces = st.multiselect(
        "Geometric spaces",
        options=_space_options,
        default=list(MB_MODEL_GEOMETRY_SPACES),
        key=f"mb_geom_spaces_{_rid}",
        format_func=lambda x: MB_GEOMETRY_SPACE_LABELS.get(str(x), str(x)),
    )
    if not _selected_geo_spaces:
        _selected_geo_spaces = list(MB_MODEL_GEOMETRY_SPACES)
    _metric_options = _geometry_metric_options_for_spaces(_selected_geo_spaces)
    _selected_geo_metrics = st.multiselect(
        "Metric keys",
        options=_metric_options,
        default=[],
        key=f"mb_geom_metric_keys_{_rid}",
        format_func=lambda key: _geometry_metric_display_label(str(key), _selected_geo_spaces),
        help="Leave empty to recompute every learned-representation metric in the selected spaces.",
    )
    geom_cli, geom_err = build_geometry_metrics_cli(
        project_root,
        run,
        shared_seed,
        MB_FIXED_DATADIR,
        MB_FIXED_DEVICE,
        _gfix,
        spaces=_selected_geo_spaces,
        metric_keys=_selected_geo_metrics,
    )
    if geom_err:
        st.warning(geom_err)
    if st.button(
        "Run learned representation geometry (background)",
        type="primary",
        key=f"mb_geom_run_{_rid}",
        disabled=not bool(geom_cli),
    ):
        if geom_cli:
            job_id, log_path, pid = _start_geometry_background_job(project_root, geom_cli)
            st.session_state[f"mb_job_geom_{_rid}"] = {
                "job_id": job_id,
                "log_path": str(log_path),
                "pid": pid,
                "seed": shared_seed,
            }
            st.success(f"Started `{job_id}`.")

    # --- Latent visualization (PNG): one tab per reduction (preview + recompute) ---
    _h_lv, _r_lv = st.columns([5, 1])
    with _h_lv:
        st.markdown("### Latent visualization (PNG)")
    with _r_lv:
        if st.button("Refresh", key=f"mb_refresh_latent_{_rid}", help="Reload PNG preview from disk"):
            st.rerun()

    st.caption(
        "Outputs under `latent_visualization/.../` for the selected **Seed**. "
        "Use a tab to read about that reduction, view its cached PNGs, and **Recompute** only that reduction. "
        "Plot layout and sample limits below apply to all three."
    )

    _ps_choice = st.radio(
        "Plot layout (all tabs)",
        ["Penultimate", "Logits", "Both"],
        horizontal=True,
        index=2,
        key=f"mb_lv_plot_{_rid}",
    )
    _ps_map = {"Penultimate": "penultimate", "Logits": "logits", "Both": "both"}
    _plot_space = _ps_map[_ps_choice]

    _sam_mode = st.radio(
        "PNG sample limit (per class & point type)",
        ["Count per class", "Fraction of per-class pool"],
        horizontal=True,
        key=f"mb_lv_sam_{_rid}",
    )
    if _sam_mode == "Count per class":
        _mpc = int(
            st.number_input(
                "Max points per class (0 = no subsampling on the 2D plot)",
                min_value=0,
                max_value=5000,
                value=10,
                key=f"mb_lv_mpc_{_rid}",
            )
        )
        _mpct: Optional[float] = None
    else:
        _mpct = float(
            st.slider(
                "Fraction of available points per class (0–1)",
                min_value=0.01,
                max_value=1.0,
                value=0.1,
                step=0.01,
                key=f"mb_lv_mpf_{_rid}",
            )
        )
        _mpc = None

    _lv_dir = resolve_latent_visualization_run_dir(project_root, run, shared_seed)

    _, _latent_png_err_probe = build_latent_png_cli(
        project_root,
        run,
        shared_seed,
        reduction="tsne",
        tsne_perplexity=30.0,
        tsne_n_iter=1000,
        max_per_class=_mpc if _sam_mode == "Count per class" else None,
        max_per_class_pct=_mpct if _sam_mode == "Fraction of per-class pool" else None,
        plot_space=_plot_space,
    )
    if _latent_png_err_probe:
        st.warning(_latent_png_err_probe)

    _tab_tsne, _tab_pca, _tab_umap = st.tabs(["t-SNE", "PCA", "UMAP"])
    with _tab_tsne:
        st.markdown(MB_LATENT_REDUCTION_HELP["tsne"])
        _render_mb_latent_png_preview(st, _lv_dir, "tsne", _plot_space)
        _tp = st.number_input(
            "t-SNE perplexity", min_value=0.1, value=30.0, step=0.5, key=f"mb_lv_ppx_{_rid}"
        )
        _ti = st.number_input(
            "t-SNE iterations", min_value=1, value=1000, step=100, key=f"mb_lv_iter_{_rid}"
        )
        _cli_tsne, _ = build_latent_png_cli(
            project_root,
            run,
            shared_seed,
            reduction="tsne",
            tsne_perplexity=float(_tp),
            tsne_n_iter=int(_ti),
            max_per_class=_mpc if _sam_mode == "Count per class" else None,
            max_per_class_pct=_mpct if _sam_mode == "Fraction of per-class pool" else None,
            plot_space=_plot_space,
        )
        if st.button(
            "Recompute t-SNE PNGs (background)",
            type="primary",
            key=f"mb_lv_png_{_rid}_tsne",
            disabled=not bool(_cli_tsne),
        ):
            if _cli_tsne:
                job_id, log_path, pid = _start_latent_png_background_job(project_root, _cli_tsne)
                st.session_state[f"mb_job_latent_png_{_rid}"] = {
                    "job_id": job_id,
                    "log_path": str(log_path),
                    "pid": pid,
                    "seed": shared_seed,
                }
                st.success(f"Started `{job_id}` (t-SNE).")

    with _tab_pca:
        st.markdown(MB_LATENT_REDUCTION_HELP["pca"])
        _render_mb_latent_png_preview(st, _lv_dir, "pca", _plot_space)
        _cli_pca, _ = build_latent_png_cli(
            project_root,
            run,
            shared_seed,
            reduction="pca",
            tsne_perplexity=30.0,
            tsne_n_iter=1000,
            max_per_class=_mpc if _sam_mode == "Count per class" else None,
            max_per_class_pct=_mpct if _sam_mode == "Fraction of per-class pool" else None,
            plot_space=_plot_space,
        )
        st.caption("PCA has no extra hyperparameters here (CLI still receives default t-SNE args unused by PCA).")
        if st.button(
            "Recompute PCA PNGs (background)",
            type="primary",
            key=f"mb_lv_png_{_rid}_pca",
            disabled=not bool(_cli_pca),
        ):
            if _cli_pca:
                job_id, log_path, pid = _start_latent_png_background_job(project_root, _cli_pca)
                st.session_state[f"mb_job_latent_png_{_rid}"] = {
                    "job_id": job_id,
                    "log_path": str(log_path),
                    "pid": pid,
                    "seed": shared_seed,
                }
                st.success(f"Started `{job_id}` (PCA).")

    with _tab_umap:
        st.markdown(MB_LATENT_REDUCTION_HELP["umap"])
        _render_mb_latent_png_preview(st, _lv_dir, "umap", _plot_space)
        _cli_umap, _ = build_latent_png_cli(
            project_root,
            run,
            shared_seed,
            reduction="umap",
            tsne_perplexity=30.0,
            tsne_n_iter=1000,
            max_per_class=_mpc if _sam_mode == "Count per class" else None,
            max_per_class_pct=_mpct if _sam_mode == "Fraction of per-class pool" else None,
            plot_space=_plot_space,
        )
        st.caption("UMAP requires `umap-learn`. Default t-SNE CLI args are passed but ignored for UMAP.")
        if st.button(
            "Recompute UMAP PNGs (background)",
            type="primary",
            key=f"mb_lv_png_{_rid}_umap",
            disabled=not bool(_cli_umap),
        ):
            if _cli_umap:
                job_id, log_path, pid = _start_latent_png_background_job(project_root, _cli_umap)
                st.session_state[f"mb_job_latent_png_{_rid}"] = {
                    "job_id": job_id,
                    "log_path": str(log_path),
                    "pid": pid,
                    "seed": shared_seed,
                }
                st.success(f"Started `{job_id}` (UMAP).")

    _render_mb_job_mini_card(st, _rid, "latent_png", "Latent PNG job")


def render_model_bank(project_root: Path, *, show_title: bool = True) -> None:
    """Streamlit body: nested tabs dataset → method → architecture, then all cards in a 4-column grid."""
    import streamlit as st

    if show_title:
        st.title("Model bank")
    else:
        st.subheader("Model Bank")
    st.caption(
        "Use **tabs**: dataset → method (result folder) → architecture (model). "
        "All runs for that triple are listed below the tabs. **Open** a card for metrics, PNG latent plots, and compute actions."
    )

    bank_keys: list[str] = [
        k for k in ("main_experiments", "hp_ablation", "negative_ablation", "positive_ablation") if k in WORKSPACE_CONFIGS
    ]
    if not bank_keys:
        bank_keys = list(WORKSPACE_CONFIGS.keys())
    if "mb_bank_workspace_selected" not in st.session_state or st.session_state["mb_bank_workspace_selected"] not in bank_keys:
        st.session_state["mb_bank_workspace_selected"] = bank_keys[0]
    if "mb_bank_workspace_applied" not in st.session_state or st.session_state["mb_bank_workspace_applied"] not in bank_keys:
        st.session_state["mb_bank_workspace_applied"] = st.session_state["mb_bank_workspace_selected"]

    with st.sidebar:
        st.markdown("### Model bank source")
        if hasattr(st, "pills"):
            st.pills(
                "Workspace",
                options=bank_keys,
                selection_mode="single",
                key="mb_bank_workspace_selected",
                format_func=lambda k: WORKSPACE_CONFIGS.get(k, {}).get("label", k),
            )
        else:
            st.selectbox(
                "Workspace",
                options=bank_keys,
                index=bank_keys.index(st.session_state["mb_bank_workspace_selected"]),
                key="mb_bank_workspace_selected",
                format_func=lambda k: WORKSPACE_CONFIGS.get(k, {}).get("label", k),
            )
        if st.button("Select bank", key="mb_select_bank_btn", use_container_width=True):
            st.session_state["mb_bank_workspace_applied"] = st.session_state["mb_bank_workspace_selected"]
            st.session_state.pop("mb_selected_id", None)
            st.rerun()

    active_bank_key = st.session_state["mb_bank_workspace_applied"]
    active_bank_cfg = WORKSPACE_CONFIGS.get(active_bank_key, {})
    active_result_dir = normalize_result_dir(active_bank_cfg.get("result_dir", ""))
    st.caption(f"Active bank: **{active_bank_cfg.get('label', active_bank_key)}** (`{active_result_dir}`)")

    runs = discover_model_runs(project_root)
    runs = [r for r in runs if normalize_result_dir(r.result_dir) == active_result_dir]
    if not runs:
        st.warning("No saved **model_weights** found for the selected bank.")
        st.stop()

    wall_lookup = build_queue_wall_time_lookup()

    sel_id = st.session_state.get("mb_selected_id")
    if sel_id:
        selected = next((r for r in runs if r.card_id == sel_id), None)
        if selected is None:
            st.session_state.pop("mb_selected_id", None)
            st.rerun()
        else:
            if st.button("← Back to grid", key="mb_back"):
                st.session_state.pop("mb_selected_id", None)
                st.rerun()
            render_run_detail(project_root, selected, wall_lookup)
            return

    tree = group_runs_by_dataset_method_arch(runs)
    datasets = sorted(tree.keys())

    _render_eval_status_legend()
    st.divider()
    ds_tabs = st.tabs(datasets)
    for di, ds in enumerate(datasets):
        with ds_tabs[di]:
            methods_map = tree[ds]
            methods = sorted(methods_map.keys())
            if not methods:
                st.caption("No methods under this dataset.")
                continue
            m_tabs = st.tabs(methods)
            for mi, met in enumerate(methods):
                with m_tabs[mi]:
                    arch_map = methods_map[met]
                    archs = sorted(arch_map.keys())
                    if not archs:
                        st.caption("No architectures for this method.")
                        continue
                    a_tabs = st.tabs(archs)
                    for ai, arch in enumerate(archs):
                        with a_tabs[ai]:
                            matched = arch_map[arch]
                            leaf_key = hashlib.md5(
                                f"{ds}|{met}|{arch}".encode("utf-8")
                            ).hexdigest()[:16]
                            _render_run_cards_grid(matched, f"mb_{leaf_key}", wall_lookup)

