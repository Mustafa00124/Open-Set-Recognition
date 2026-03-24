"""
Latent space visualization for saved OSR models (t-SNE, PCA, or UMAP).

Loads a saved model from the chosen setting (method, dataset, known classes, etc.),
runs test data (and optionally training synthetic negatives) through the model,
and saves 2D reduction plots of the penultimate layer and raw logits to the latent_visualization/ folder.
Output filenames include the reduction method: penultimate_tsne.png, logits_pca.png, etc.

Usage:
  python latent_visualization.py --reduction tsne --method n_ra_2 --dataset cifar10 --known_classes 5 --model SimpleCNN2 \\
                --optimizer adam --epochs_classifier 20 --init_seed 1 --max_per_class 10
  python latent_visualization.py --reduction pca ...   # PCA (fast)
  python latent_visualization.py --reduction umap ...  # UMAP (requires: pip install umap-learn)

  python latent_visualization.py --list  # list available saved runs (with model_weights) under --result_dir
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from dataloader import get_osr_centralized_loaders
from algorithms import parse_negative_method, build_negative_generator
from main import parse_method, build_model as main_build_model


def _unwrap_logits(out):
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def get_args():
    parser = argparse.ArgumentParser(
        description="Latent space plots for saved OSR models (t-SNE, PCA, or UMAP)."
    )
    parser.add_argument('--reduction', type=str, default='tsne', choices=['tsne', 'pca', 'umap'],
                        help='Dimensionality reduction method for 2D visualization')
    parser.add_argument('--result_dir', type=str, default='results', help='Results root (where method/dataset/... live)')
    parser.add_argument('--init_seed', type=int, default=0, help='Seed of the run (model_seed_<N>.pt)')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Dataset')
    parser.add_argument('--datadir', type=str, default='./data', help='Data directory')
    parser.add_argument('--model', type=str, default='SimpleCNN2',
                        help='Model name (SimpleCNN, SimpleCNN2, ..., alex, lenet, largecnn)')
    parser.add_argument('--method', type=str, default='none',
                        help='Method string as in main (e.g. n_ra_2, b_sh_fup_2, none)')
    parser.add_argument('--num_known_classes', type=int, default=None,
                        help='Number of known classes (first N). Ignored if --known_classes set.')
    parser.add_argument('--known_classes', type=str, default=None,
                        help='Known classes: comma-separated (e.g. "0,1,2,3,4") or single N for first N')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'])
    parser.add_argument('--epochs_classifier', type=int, default=10, help='Epochs of the saved run')
    parser.add_argument('--grid_size', type=int, default=4, help='Grid size for shuffle (only used if generating synthetic negs)')
    parser.add_argument('--permutation_path', type=str, default='permutations.pt')
    parser.add_argument('--neg_epsilon', type=float, default=0.5)
    parser.add_argument('--neg_alpha', type=float, default=0.002)
    parser.add_argument('--neg_iters', type=int, default=5)
    parser.add_argument('--neg_iters_until_positive', type=int, default=100)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--max_per_class', type=int, default=10,
                        help='Max samples per (type, label) for static PNG rendering (0 = no limit). Full embeddings are still saved to JSON.')
    parser.add_argument('--max_per_class_pct', type=float, default=None,
                        help='Alternative to --max_per_class: use this fraction (0-1) of available per class, e.g. 0.1 for 10%%')
    parser.add_argument('--include_synthetic', type=int, default=0,
                        help='Number of training batches to add as synthetic negatives (0 = test set only)')
    parser.add_argument('--synthetic_neg_method', type=str, default=None,
                        help='Type of synthetic negatives to generate: n_cp, n_sh, n_ra_2, etc. Ignored if --include_synthetic 0')
    parser.add_argument('--tsne_perplexity', type=float, default=30.0)
    parser.add_argument('--tsne_n_iter', type=int, default=1000)
    parser.add_argument('--force_recompute_embeddings', action='store_true',
                        help='Recompute reduction and overwrite embeddings JSON even if it already exists.')
    parser.add_argument('--list', action='store_true', help='List available saved runs (with model_weights) and exit')
    return parser.parse_args()


def _num_classes_total(dataset):
    if dataset == 'tiny-imagenet':
        return 200
    if dataset == 'cifar100':
        return 100
    return 10


def _parse_known_classes(known_str, num_known, num_classes_total):
    """
    For visualization we interpret --known_classes literally as a list of class indices,
    e.g. \"0,1,2,3,4\" or \"0\" -> [0]. We do NOT use the \"first N\" convention here.
    """
    if known_str:
        parts = [c.strip() for c in known_str.split(',') if c.strip()]
        if not parts:
            raise ValueError("--known_classes must be non-empty")
        known_classes = [int(c) for c in parts]
        for c in known_classes:
            if c < 0 or c >= num_classes_total:
                raise ValueError(f"Each class must be in [0, {num_classes_total - 1}]")
        return known_classes
    if num_known is not None and num_known >= 1:
        return list(range(num_known))
    return list(range(5))  # default first 5 classes


def _resolve_base_dir(result_dir, method, dataset, known_folder, model, optimizer, epochs, seed):
    """Return (base_dir, path_method_used) where model_weights/model_seed_<seed>.pt exists; else (None, None)."""
    result_path = Path(result_dir)
    known_folder_str = known_folder if isinstance(known_folder, str) else "Known_" + "_".join(str(c) for c in known_folder)
    sub = f"{dataset}/{known_folder_str}/{model}/{optimizer}/epochs_{epochs}"
    # Try without _kplus1 then with
    for path_method in [method, f"{method}_kplus1"]:
        base = result_path / path_method / sub
        model_weights_dir = base / "model_weights"
        model_path = model_weights_dir / f"model_seed_{seed}.pt"
        if model_path.exists():
            return base, path_method
        pattern = f"{dataset}/**/{known_folder_str}/{model}/{optimizer}/epochs_{epochs}/model_weights/model_seed_{seed}.pt"
        matches = sorted((result_path / path_method).glob(pattern))
        if matches:
            model_path = matches[0]
            return model_path.parent.parent, path_method
    return None, None


def _parse_saved_run_parts(rel_parts):
    """Parse saved-run relative path parts for flat and grouped known layouts."""
    rel = tuple(rel_parts)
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
    known_folder = "/".join(rel[2:epochs_idx - 2])
    model = rel[epochs_idx - 2]
    optimizer = rel[epochs_idx - 1]
    if not known_folder:
        return None
    return path_method, dataset, known_folder, model, optimizer, rel[epochs_idx]


def list_saved_runs(result_dir):
    """List (path_method, dataset, known_folder, model, optimizer, epochs, seeds) for runs that have saved model."""
    result_path = Path(result_dir)
    if not result_path.exists():
        print(f"Result dir does not exist: {result_path}")
        return
    runs = []
    for mw in result_path.rglob("model_weights"):
        if not mw.is_dir():
            continue
        epochs_dir = mw.parent
        parsed = _parse_saved_run_parts(epochs_dir.relative_to(result_path).parts)
        if parsed is None:
            continue
        path_method, dataset, known_folder, model, optimizer, epochs_folder = parsed
        try:
            epochs = int(str(epochs_folder).split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        seeds = []
        for f in mw.glob("model_seed_*.pt"):
            try:
                s = int(f.stem.replace("model_seed_", ""))
                seeds.append(s)
            except ValueError:
                pass
        if seeds:
            runs.append((path_method, dataset, known_folder, model, optimizer, epochs, sorted(seeds)))
    for r in runs:
        print(f"  {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | epochs_{r[5]} | seeds={r[6]}")
    return runs


def _load_result_json(base_dir, seed):
    """Load result JSON to get known_classes and kplus1 if available."""
    json_path = base_dir / "result_json" / f"results_seed_{seed}.json"
    if not json_path.exists():
        return None
    with open(json_path) as f:
        return json.load(f)


def collect_embeddings(model, loader, device, known_classes,
                       include_synthetic=0, neg_gen=None, train_loader=None, args=None):
    """
    Collect penultimate features and logits, and labels for plotting.

    Returns:
      feats: (N, D) penultimate
      logits: (N, C) logits
      types: list of 'known' | 'synthetic_neg' | 'real_neg'
      display_labels: list of int (class index for symbol)
    """
    known_set = set(int(c) for c in known_classes)
    num_total = _num_classes_total(args.dataset) if args else 10

    feats_list, logits_list, types_list, labels_list = [], [], [], []

    def add_batch(f, lgt, typ, disp_label):
        f = f.cpu().numpy()
        lgt = lgt.cpu().numpy()
        for i in range(f.shape[0]):
            feats_list.append(f[i])
            logits_list.append(lgt[i])
            types_list.append(typ)
            labels_list.append(int(disp_label[i]) if hasattr(disp_label, '__len__') else int(disp_label))

    model.eval()
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            # y from test loader = original dataset labels
            feat = model.produce_feature(X)
            out = _unwrap_logits(model(X))
            y_np = y.numpy() if hasattr(y, 'numpy') else np.array(y)
            for i in range(X.size(0)):
                true_label = int(y_np[i])
                if true_label in known_set:
                    feats_list.append(feat[i].cpu().numpy())
                    logits_list.append(out[i].cpu().numpy())
                    types_list.append('known')
                    labels_list.append(true_label)
                else:
                    feats_list.append(feat[i].cpu().numpy())
                    logits_list.append(out[i].cpu().numpy())
                    types_list.append('real_neg')
                    labels_list.append(true_label)

    # Optional: add synthetic negatives from training
    if include_synthetic > 0 and neg_gen is not None and train_loader is not None and args is not None:
        count = 0
        for X, y in train_loader:
            if count >= include_synthetic:
                break
            X, y = X.to(device), y.to(device)
            if X.size(0) < 2:
                continue
            x_neg = neg_gen(X, y)
            if x_neg is None or x_neg.size(0) == 0:
                continue
            # y is 0..k-1 (train remapped); source class = known_classes[y]
            with torch.no_grad():
                feat_neg = model.produce_feature(x_neg)
                out_neg = _unwrap_logits(model(x_neg))
            y_cpu = y.cpu().numpy()
            k = len(known_classes)
            source_classes = np.array([known_classes[yi] for yi in y_cpu])
            n_neg = min(x_neg.size(0), len(source_classes))
            for i in range(n_neg):
                feats_list.append(feat_neg[i].detach().cpu().numpy())
                logits_list.append(out_neg[i].detach().cpu().numpy())
                types_list.append('synthetic_neg')
                labels_list.append(int(source_classes[i]))
            count += 1

    feats = np.array(feats_list)
    logits = np.array(logits_list)
    types = types_list
    display_labels = labels_list
    return feats, logits, types, display_labels


def global_participation_ratio(Z):
    """Participation ratio of covariance eigenvalues (effective dimensionality)."""
    Z = Z - Z.mean(dim=0, keepdim=True)
    cov = Z.T @ Z / Z.shape[0]
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.clamp(eigvals, min=1e-12)
    pr = (eigvals.sum() ** 2) / (eigvals.pow(2).sum())
    return pr.item()


def global_isotropy(Z):
    """Ratio of min to max eigenvalue (isotropy)."""
    Z = Z - Z.mean(dim=0, keepdim=True)
    cov = Z.T @ Z / Z.shape[0]
    eigvals = torch.linalg.eigvalsh(cov)
    return (eigvals.min() / eigvals.max()).item()


def local_participation_ratio(Z, k=20):
    """Average participation ratio over local neighborhoods."""
    from sklearn.neighbors import NearestNeighbors
    Z_np = Z.detach().cpu().numpy()
    n_neighbors = min(k, Z_np.shape[0] - 1)
    if n_neighbors < 1:
        return float("nan")
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(Z_np)
    indices = nbrs.kneighbors(return_distance=False)
    prs = []
    for idx in indices:
        local = Z[idx]
        local = local - local.mean(dim=0, keepdim=True)
        cov = local.T @ local / local.shape[0]
        eigvals = torch.linalg.eigvalsh(cov)
        eigvals = torch.clamp(eigvals, min=1e-12)
        pr = (eigvals.sum() ** 2) / (eigvals.pow(2).sum())
        prs.append(pr.item())
    return sum(prs) / len(prs)


def _compute_metrics_dict(feats, logits):
    """Compute global/local metrics on penultimate and logits. feats, logits are numpy (N, D)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pen = torch.as_tensor(feats, dtype=torch.float32, device=device)
    log = torch.as_tensor(logits, dtype=torch.float32, device=device)
    out = {
        "penultimate": {
            "global_participation_ratio": global_participation_ratio(pen),
            "global_isotropy": global_isotropy(pen),
            "local_participation_ratio": local_participation_ratio(pen, k=20),
        },
        "logits": {
            "global_participation_ratio": global_participation_ratio(log),
            "global_isotropy": global_isotropy(log),
            "local_participation_ratio": local_participation_ratio(log, k=20),
        },
    }
    return out


def subsample_by_class(feats, logits, types, display_labels, rng, max_per_class=None, max_per_class_pct=None):
    """
    Subsample so each (type, display_label) has at most N samples.
    N is either max_per_class (int) or max(1, int(max_per_class_pct * available)) when max_per_class_pct is set.
    If max_per_class <= 0, no subsampling is applied.
    """
    from collections import defaultdict
    if max_per_class is None and max_per_class_pct is None:
        max_per_class = 10
    if max_per_class is not None and max_per_class <= 0 and max_per_class_pct is None:
        return feats, logits, types, display_labels
    indices_by_key = defaultdict(list)
    for i, (t, l) in enumerate(zip(types, display_labels)):
        indices_by_key[(t, l)].append(i)
    keep = []
    for key, inds in indices_by_key.items():
        n_avail = len(inds)
        if max_per_class_pct is not None:
            limit = max(1, int(max_per_class_pct * n_avail))
            limit = min(limit, n_avail)
        else:
            limit = max_per_class
        if n_avail <= limit:
            keep.extend(inds)
        else:
            keep.extend(rng.choice(inds, size=limit, replace=False).tolist())
    keep = np.array(keep)
    return feats[keep], logits[keep], [types[i] for i in keep], [display_labels[i] for i in keep]


def reduce_2d(data, reduction, args):
    """Reduce data to 2D using the chosen method. Returns (N, 2) array."""
    if reduction == 'tsne':
        # scikit-learn 1.8+: TSNE uses max_iter instead of n_iter
        reducer = TSNE(
            n_components=2,
            perplexity=args.tsne_perplexity,
            max_iter=args.tsne_n_iter,
            random_state=42,
        )
        return reducer.fit_transform(data)
    if reduction == 'pca':
        reducer = PCA(n_components=2, random_state=42)
        return reducer.fit_transform(data)
    if reduction == 'umap':
        try:
            import umap
        except ImportError:
            raise ImportError("UMAP requires: pip install umap-learn")
        reducer = umap.UMAP(n_components=2, random_state=42)
        return reducer.fit_transform(data)
    raise ValueError(f"Unknown reduction: {reduction}")


def _axis_label(reduction):
    """Display name for axes (e.g. 't-SNE', 'PCA', 'UMAP')."""
    return {'tsne': 't-SNE', 'pca': 'PCA', 'umap': 'UMAP'}.get(reduction, reduction.upper())


def plot_latent(embeddings_2d, types, display_labels, title, out_path, reduction):
    """
    Plot 2D latent space with numerical symbols: each point is the class number (0, 1, 2, ...).
      known: blue digits
      synthetic_neg: grey digits (source class number)
      real_neg: red digits (unknown class number)
    """
    axis_label = _axis_label(reduction)
    fig, ax = plt.subplots(figsize=(10, 8))
    uniq_keys = sorted(set(zip(types, display_labels)))
    for (t, lbl) in uniq_keys:
        mask = np.array([ty == t and dl == lbl for ty, dl in zip(types, display_labels)])
        x = embeddings_2d[mask, 0]
        y = embeddings_2d[mask, 1]
        if t == 'known':
            color = 'blue'
        elif t == 'synthetic_neg':
            color = 'black'
        else:
            color = 'red'
        ax.scatter(x, y, c=color, alpha=0.8, s=120, marker=r'${}$'.format(lbl), edgecolors='none')
    ax.set_title(title)
    ax.set_xlabel(f'{axis_label} 1')
    ax.set_ylabel(f'{axis_label} 2')
    ax.legend(handles=[
        plt.Line2D([0], [0], marker='$0$', color='blue', linestyle='', markersize=10, label='Known (blue digits)'),
        plt.Line2D([0], [0], marker='$0$', color='black', linestyle='', markersize=10, label='Synthetic neg (black digits)'),
        plt.Line2D([0], [0], marker='$0$', color='red', linestyle='', markersize=10, label='Real unknown (red digits)'),
    ])
    fig.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def _load_2d_embeddings_from_json(emb_json_path):
    with open(emb_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    points = data.get("points") or {}
    pen = points.get("penultimate") or []
    log = points.get("logits") or []
    if not pen or not log:
        raise ValueError(f"Missing penultimate/logits points in {emb_json_path}")
    emb_pen = np.asarray([[float(p["x"]), float(p["y"])] for p in pen], dtype=np.float32)
    emb_logits = np.asarray([[float(p["x"]), float(p["y"])] for p in log], dtype=np.float32)
    types = [str(p["type"]) for p in pen]
    display_labels = [int(p["label"]) for p in pen]
    if len(emb_pen) != len(emb_logits):
        raise ValueError("Penultimate and logits point counts differ in embeddings JSON")
    return emb_pen, emb_logits, types, display_labels


def main():
    args = get_args()

    if args.list:
        list_saved_runs(args.result_dir)
        return

    num_classes_total = _num_classes_total(args.dataset)
    known_classes = _parse_known_classes(args.known_classes, args.num_known_classes, num_classes_total)
    k = len(known_classes)
    known_folder = "Known_" + "_".join(str(c) for c in known_classes)

    full_method = args.method
    negative_method, positive_aug = parse_method(args.method)
    neg_types = parse_negative_method(negative_method) or []

    base_dir, path_method_used = _resolve_base_dir(
        args.result_dir, full_method, args.dataset, known_folder,
        args.model, args.optimizer, args.epochs_classifier, args.init_seed
    )
    if base_dir is None:
        base_dir, path_method_used = _resolve_base_dir(
            args.result_dir, f"{full_method}_kplus1", args.dataset, known_folder,
            args.model, args.optimizer, args.epochs_classifier, args.init_seed
        )
    if base_dir is None:
        print(f"No saved model found for: method={full_method} (or {full_method}_kplus1), dataset={args.dataset}, "
              f"known={known_folder}, model={args.model}, optimizer={args.optimizer}, "
              f"epochs={args.epochs_classifier}, seed={args.init_seed}")
        print("Run with --list to see available runs.")
        return

    # Output dir: use path_method_used so dashboard can find plots under method or method_kplus1
    out_dir = Path("latent_visualization") / path_method_used / args.dataset / known_folder / f"{args.model}_{args.optimizer}_epochs_{args.epochs_classifier}_seed_{args.init_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    reduction = args.reduction.lower()
    emb_json_path = out_dir / f"embeddings_{reduction}.json"
    pen_path = out_dir / f"penultimate_{reduction}.png"
    logits_path = out_dir / f"logits_{reduction}.png"
    axis_label = _axis_label(reduction)
    rng = np.random.default_rng(42)

    if emb_json_path.exists() and not args.force_recompute_embeddings:
        with open(emb_json_path, "r", encoding="utf-8") as f:
            emb_meta = json.load(f)
        emb_pen, emb_logits, types, display_labels = _load_2d_embeddings_from_json(emb_json_path)
        has_synthetic_in_json = any(t == "synthetic_neg" for t in types)
        needs_synthetic = args.include_synthetic > 0
        synth_mismatch = (
            emb_meta.get("synthetic_neg_method") != args.synthetic_neg_method
            or int(emb_meta.get("include_synthetic", 0)) != int(args.include_synthetic)
            or int(emb_meta.get("grid_size", -1)) != int(args.grid_size)
        )
        if needs_synthetic and (not has_synthetic_in_json or synth_mismatch):
            print("Existing embeddings JSON does not match requested synthetic settings; recomputing embeddings.")
        else:
            emb_pen_plot, emb_logits_plot, types_plot, labels_plot = subsample_by_class(
                emb_pen, emb_logits, types, display_labels, rng,
                max_per_class=args.max_per_class,
                max_per_class_pct=args.max_per_class_pct,
            )
            plot_latent(
                emb_pen_plot, types_plot, labels_plot,
                title=f"{axis_label} (penultimate) - {path_method_used} {args.dataset} {known_folder}",
                out_path=pen_path,
                reduction=reduction,
            )
            plot_latent(
                emb_logits_plot, types_plot, labels_plot,
                title=f"{axis_label} (logits) - {path_method_used} {args.dataset} {known_folder}",
                out_path=logits_path,
                reduction=reduction,
            )
            print(f"Reused existing embeddings JSON: {emb_json_path}")
            print(f"Plots saved to {out_dir} ({pen_path.name}, {logits_path.name})")
            return

    model_weights_dir = base_dir / "model_weights"
    model_path = model_weights_dir / f"model_seed_{args.init_seed}.pt"
    meta = _load_result_json(base_dir, args.init_seed)
    if meta and 'known_classes' in meta:
        known_classes = meta['known_classes']
        k = len(known_classes)
    use_kplus1 = meta.get('kplus1', False) if meta else False
    neg_integration = meta.get('neg_integration', ('kplus1' if use_kplus1 else 'k')) if meta else ('kplus1' if use_kplus1 else 'k')
    has_negatives = neg_types is not None and len(neg_types) > 0
    if has_negatives and neg_integration == 'kplus1':
        out_dim = k + 1
    elif has_negatives and neg_integration == 'kk':
        out_dim = 2 * k
    else:
        out_dim = k

    channels, size = (
        (3, 32) if args.dataset in ['svhn', 'cifar10', 'cifar100']
        else (3, 28) if args.dataset in ['mnist', 'fashion-mnist']
        else (3, 32) if args.dataset == 'tiny-imagenet'
        else (3, 224)
    )
    args_for_build = argparse.Namespace(
        model=args.model, dataset=args.dataset,
        grid_size=args.grid_size, permutation_path=args.permutation_path,
        neg_epsilon=args.neg_epsilon, neg_alpha=args.neg_alpha,
        neg_iters=args.neg_iters, neg_iters_until_positive=args.neg_iters_until_positive,
        no_kplus1=not use_kplus1, neg_loss_lambda=1.0, neg_integration=neg_integration,
    )
    model = main_build_model(args_for_build, channels, size, out_dim)
    state = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    train_loader, test_loader, _ = get_osr_centralized_loaders(
        args.dataset, args.datadir, known_classes=known_classes,
        train_bs=64, test_bs=256, drop_last=False,
        positive_aug=positive_aug, args=args,
    )
    neg_gen = None
    synthetic_method = getattr(args, 'synthetic_neg_method', None)
    if args.include_synthetic > 0:
        method_for_synthetic = (synthetic_method if synthetic_method else negative_method)
        if parse_negative_method(method_for_synthetic) is None and synthetic_method:
            raise ValueError(f"--synthetic_neg_method must be a negative method (e.g. n_cp, n_sh, n_ra_2), got: {synthetic_method}")
        args_for_build.method = method_for_synthetic
        args_for_build.kplus1 = use_kplus1
        neg_gen = build_negative_generator(method_for_synthetic, model, device, args_for_build)

    feats, logits, types, display_labels = collect_embeddings(
        model, test_loader, device, known_classes,
        include_synthetic=args.include_synthetic, neg_gen=neg_gen,
        train_loader=train_loader if args.include_synthetic else None,
        args=args,
    )
    metrics_path = out_dir / "metrics.json"

    # Metrics: load if already computed, else compute and save
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics_dict = json.load(f)
        except Exception:
            metrics_dict = _compute_metrics_dict(feats, logits)
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics_dict, f, indent=2)
    else:
        metrics_dict = _compute_metrics_dict(feats, logits)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2)

    emb_pen = reduce_2d(feats, reduction, args)
    emb_logits = reduce_2d(logits, reduction, args)

    # Save 2D embeddings + labels/types so the dashboard can render interactive plots
    embeddings = {
        "reduction": reduction,
        "method": path_method_used,
        "dataset": args.dataset,
        "known_folder": known_folder,
        "model": args.model,
        "optimizer": args.optimizer,
        "epochs_classifier": args.epochs_classifier,
        "init_seed": args.init_seed,
        "include_synthetic": int(args.include_synthetic),
        "synthetic_neg_method": args.synthetic_neg_method,
        "grid_size": int(args.grid_size),
        "points": {
            "penultimate": [
                {
                    "x": float(emb_pen[i, 0]),
                    "y": float(emb_pen[i, 1]),
                    "type": types[i],
                    "label": int(display_labels[i]),
                }
                for i in range(len(types))
            ],
            "logits": [
                {
                    "x": float(emb_logits[i, 0]),
                    "y": float(emb_logits[i, 1]),
                    "type": types[i],
                    "label": int(display_labels[i]),
                }
                for i in range(len(types))
            ],
        },
    }
    with open(emb_json_path, "w", encoding="utf-8") as f:
        json.dump(embeddings, f, indent=2)

    # Keep full embeddings in JSON; only subsample for static PNG rendering.
    emb_pen_plot, emb_logits_plot, types_plot, labels_plot = subsample_by_class(
        emb_pen, emb_logits, types, display_labels, rng,
        max_per_class=args.max_per_class,
        max_per_class_pct=args.max_per_class_pct,
    )

    plot_latent(
        emb_pen_plot, types_plot, labels_plot,
        title=f"{axis_label} (penultimate) - {path_method_used} {args.dataset} {known_folder}",
        out_path=pen_path,
        reduction=reduction,
    )
    plot_latent(
        emb_logits_plot, types_plot, labels_plot,
        title=f"{axis_label} (logits) - {path_method_used} {args.dataset} {known_folder}",
        out_path=logits_path,
        reduction=reduction,
    )
    print(f"Plots saved to {out_dir} ({pen_path.name}, {logits_path.name})")
    print(f"Metrics saved to {metrics_path}")
    print(f"Embeddings saved to {emb_json_path}")


if __name__ == '__main__':
    main()

