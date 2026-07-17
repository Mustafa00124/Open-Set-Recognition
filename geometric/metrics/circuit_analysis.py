import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from dataloading.dataloader import get_osr_centralized_loaders
from main import _parse_saved_run_parts, build_model

try:
    from sklearn.cluster import DBSCAN
except Exception:
    DBSCAN = None


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _decode_known_classes(payload: dict):
    known = payload.get("known_classes", [])
    if isinstance(known, str):
        known = [int(x.strip()) for x in known.split(",") if x.strip()]
    return [int(x) for x in known]


def _run_from_result_root(result_root: Path, run_dir: Path):
    rel = run_dir.relative_to(result_root)
    parsed = _parse_saved_run_parts(rel.parts)
    if parsed is None:
        raise ValueError(f"Could not parse run dir: {run_dir}")
    return parsed


def _out_dim_from_state_dict(state_dict, default_k):
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None:
        return int(default_k)
    return int(classifier_weight.shape[0])


def _hamming_similarity(a: np.ndarray, b: np.ndarray):
    # a: [N, D], b: [M, D]
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    xor = np.logical_xor(a[:, None, :], b[None, :, :])
    dist = xor.mean(axis=2, dtype=np.float32)
    return 1.0 - dist


def _majority_binary(x: np.ndarray):
    if x.size == 0:
        return np.zeros((x.shape[1],), dtype=np.uint8)
    return (x.mean(axis=0) >= 0.5).astype(np.uint8)


class ReLUCatcher:
    def __init__(self):
        self._chunks = []

    def __call__(self, x, *args, **kwargs):
        out = self._orig_relu(x, *args, **kwargs)
        if torch.is_tensor(out) and out.ndim >= 2:
            flat = (out.detach() > 0).reshape(out.shape[0], -1).to(torch.uint8).cpu()
            self._chunks.append(flat)
        return out

    def capture_forward(self, model, x):
        self._chunks = []
        self._orig_relu = F.relu
        with mock.patch("torch.nn.functional.relu", self):
            _ = model(x)
        return self._chunks


def _collect_gates(model, loader, device, known_classes):
    catcher = ReLUCatcher()
    layer_acc = None
    labels_all, known_flags = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            chunks = catcher.capture_forward(model, x)
            if layer_acc is None:
                layer_acc = [[] for _ in range(len(chunks))]
            if len(chunks) != len(layer_acc):
                raise RuntimeError("Inconsistent number of ReLU activations across batches.")
            for i, c in enumerate(chunks):
                layer_acc[i].append(c.numpy())
            y_np = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
            labels_all.append(y_np.astype(np.int64))
            known_flags.append(np.isin(y_np, known_classes))
    if layer_acc is None:
        return [], np.array([], dtype=np.int64), np.array([], dtype=bool), np.zeros((0, 0), dtype=np.uint8)
    layer_vecs = [np.concatenate(v, axis=0).astype(np.uint8) for v in layer_acc]
    overall = np.concatenate(layer_vecs, axis=1).astype(np.uint8)
    labels = np.concatenate(labels_all, axis=0)
    known = np.concatenate(known_flags, axis=0)
    return layer_vecs, labels, known, overall


def _dbscan_cluster(binary_train: np.ndarray, eps: float, min_samples: int):
    if DBSCAN is None:
        return np.full((binary_train.shape[0],), -1, dtype=np.int64)
    if binary_train.shape[0] == 0:
        return np.array([], dtype=np.int64)
    db = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="hamming")
    return db.fit_predict(binary_train)


def _dense_cluster_summary(train_gates, test_gates, test_known_mask, labels, min_dense_size):
    out = {
        "num_train": int(train_gates.shape[0]),
        "num_test": int(test_gates.shape[0]),
        "num_clusters": 0,
        "num_dense_clusters": 0,
        "noise_points": 0,
        "dense_cluster_sizes": [],
        "known_test_mean_similarity_to_dense": None,
        "unknown_test_mean_similarity_to_dense": None,
        "known_test_median_similarity_to_dense": None,
        "unknown_test_median_similarity_to_dense": None,
        "known_minus_unknown_mean_gap": None,
    }
    if train_gates.shape[0] == 0 or test_gates.shape[0] == 0:
        return out
    uniq = sorted(int(c) for c in np.unique(labels) if int(c) >= 0)
    out["num_clusters"] = int(len(uniq))
    out["noise_points"] = int((labels < 0).sum())
    if not uniq:
        return out
    dense = []
    sizes = []
    for cid in uniq:
        idx = np.where(labels == cid)[0]
        sz = int(idx.size)
        if sz >= int(min_dense_size):
            dense.append(_majority_binary(train_gates[idx]))
            sizes.append(sz)
    out["dense_cluster_sizes"] = sizes
    out["num_dense_clusters"] = int(len(sizes))
    if not dense:
        return out
    dense_mat = np.stack(dense, axis=0)
    sim = _hamming_similarity(test_gates, dense_mat)
    best = sim.max(axis=1)
    known_best = best[test_known_mask]
    unknown_best = best[~test_known_mask]
    if known_best.size:
        out["known_test_mean_similarity_to_dense"] = float(np.mean(known_best))
        out["known_test_median_similarity_to_dense"] = float(np.median(known_best))
    if unknown_best.size:
        out["unknown_test_mean_similarity_to_dense"] = float(np.mean(unknown_best))
        out["unknown_test_median_similarity_to_dense"] = float(np.median(unknown_best))
    if known_best.size and unknown_best.size:
        out["known_minus_unknown_mean_gap"] = float(np.mean(known_best) - np.mean(unknown_best))
    return out


def _resolve_result_root(project_root: Path, result_dir: str):
    rp = Path(result_dir)
    if rp.is_absolute():
        return rp
    return (project_root / rp).resolve()


def main():
    p = argparse.ArgumentParser(description="Circuit gating analysis from saved model.")
    p.add_argument("--run_dir", type=str, required=True, help="Path to run folder (.../epochs_x[/hparams/...]).")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--result_dir", type=str, default="results/main_experiments/small")
    p.add_argument("--datadir", type=str, default="./data")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--train_bs", type=int, default=128)
    p.add_argument("--test_bs", type=int, default=256)
    p.add_argument("--dbscan_eps", type=float, default=0.25)
    p.add_argument("--dbscan_min_samples", type=int, default=20)
    p.add_argument("--dense_min_cluster_size", type=int, default=50)
    p.add_argument("--save_raw_gates", action="store_true")
    args = p.parse_args()

    project_root = Path.cwd().resolve()
    result_root = _resolve_result_root(project_root, args.result_dir)
    run_dir = Path(args.run_dir).resolve()
    path_method, dataset, known_folder, model_name, optimizer_name, epochs, _hparams = _run_from_result_root(result_root, run_dir)

    model_path = run_dir / "model_weights" / f"model_seed_{args.seed}.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    result_json_path = run_dir / "result_json" / f"results_seed_{args.seed}.json"
    if not result_json_path.is_file():
        raise FileNotFoundError(f"Result JSON not found: {result_json_path}")
    result_payload = _load_json(result_json_path)
    known_classes = _decode_known_classes(result_payload)
    if not known_classes:
        raise ValueError(f"No known classes in {result_json_path}")

    channels, size = (
        (3, 32) if dataset in ["svhn", "cifar10", "cifar10-100", "cifar100"] else
        (3, 28) if dataset in ["mnist", "fashion-mnist"] else
        (3, 32) if dataset == "tiny-imagenet" else
        (3, 128) if dataset == "imagenet" else
        (3, 224)
    )

    state = torch.load(model_path, map_location="cpu")
    out_dim = _out_dim_from_state_dict(state, default_k=len(known_classes))
    build_args = SimpleNamespace(
        model=model_name,
        dataset=dataset,
        dropout=float(result_payload.get("dropout", 0.0)),
        use_batchnorm=int(result_payload.get("use_batchnorm", 1)),
    )
    model = build_model(build_args, channels, size, out_dim)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    dl_args = SimpleNamespace(method=path_method, model=model_name, dataset=dataset, pool=result_payload.get("pool"), pool_version=result_payload.get("pool_version"))
    train_loader, test_loader, _ = get_osr_centralized_loaders(
        dataset=dataset,
        datadir=args.datadir,
        known_classes=known_classes,
        train_bs=int(args.train_bs),
        test_bs=int(args.test_bs),
        drop_last=False,
        positive_aug="none",
        args=dl_args,
    )

    train_layers, train_labels, train_known, train_overall = _collect_gates(model, train_loader, device, known_classes)
    test_layers, test_labels, test_known, test_overall = _collect_gates(model, test_loader, device, known_classes)

    if len(train_layers) != len(test_layers):
        raise RuntimeError("Train/Test layer mismatch in captured ReLU activations.")

    overall_labels = _dbscan_cluster(train_overall, args.dbscan_eps, args.dbscan_min_samples)
    overall_summary = _dense_cluster_summary(
        train_overall, test_overall, test_known, overall_labels, args.dense_min_cluster_size
    )

    layer_summaries = []
    for i, (tr_l, te_l) in enumerate(zip(train_layers, test_layers), start=1):
        lbl = _dbscan_cluster(tr_l, args.dbscan_eps, args.dbscan_min_samples)
        s = _dense_cluster_summary(tr_l, te_l, test_known, lbl, args.dense_min_cluster_size)
        s["layer_name"] = f"ReLU_{i}"
        s["layer_index"] = int(i)
        s["gate_dim"] = int(tr_l.shape[1]) if tr_l.ndim == 2 else 0
        layer_summaries.append(s)

    out_dir = project_root / "latent_visualization" / path_method / dataset / known_folder / f"{model_name}_{optimizer_name}_epochs_{epochs}_seed_{args.seed}"
    out_path = out_dir / "circuit_analysis.json"
    payload = {
        "dataset": dataset,
        "method": path_method,
        "known_folder": known_folder,
        "known_classes": known_classes,
        "model": model_name,
        "optimizer": optimizer_name,
        "epochs": int(epochs),
        "seed": int(args.seed),
        "dbscan": {
            "eps": float(args.dbscan_eps),
            "min_samples": int(args.dbscan_min_samples),
            "dense_min_cluster_size": int(args.dense_min_cluster_size),
            "metric": "hamming",
        },
        "num_relu_layers": int(len(train_layers)),
        "overall_gate_dim": int(train_overall.shape[1]) if train_overall.ndim == 2 else 0,
        "overall": overall_summary,
        "layers": layer_summaries,
    }
    _save_json(out_path, payload)

    if args.save_raw_gates:
        raw_dir = out_dir / "circuit_gates"
        raw_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            raw_dir / "overall_train_test.npz",
            train_overall=train_overall,
            test_overall=test_overall,
            train_labels=train_labels,
            test_labels=test_labels,
            train_known=train_known.astype(np.uint8),
            test_known=test_known.astype(np.uint8),
        )
        for i, (tr_l, te_l) in enumerate(zip(train_layers, test_layers), start=1):
            np.savez_compressed(
                raw_dir / f"layer_{i}.npz",
                train=tr_l,
                test=te_l,
            )

    print(f"Circuit analysis saved: {out_path}")


if __name__ == "__main__":
    main()
