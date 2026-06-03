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
from geometric_analysis import collect_embeddings, compute_metrics_dict, metrics_payload_complete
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
                        help='Model name (SimpleCNN..5, vgg11, vgg13, vgg16, resnet18, resnet34, resnet50)')
    parser.add_argument('--method', type=str, default='none',
                        help='Method string as in main (e.g. n_ra_2, b_sh_fup_2, none)')
    parser.add_argument('--num_known_classes', type=int, default=None,
                        help='Number of known classes (first N). Ignored if --known_classes set.')
    parser.add_argument('--known_classes', type=str, default=None,
                        help='Known classes: comma-separated (e.g. "0,1,2,3,4") or single N for first N')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'])
    parser.add_argument('--epochs_classifier', type=int, default=10, help='Epochs of the saved run')
    parser.add_argument('--grid_size', type=int, default=2, help='Grid size for shuffle (only used if generating synthetic negs)')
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
                        help='Legacy flag name; now forces recomputation of metrics and PNG plots.')
    parser.add_argument('--metrics_only', action='store_true',
                        help='Compute and save metrics.json only; skip 2D reductions and PNG plots.')
    parser.add_argument(
        '--plot_space',
        type=str,
        default='both',
        choices=['penultimate', 'logits', 'both'],
        help='Which 2D PNGs to write after reduction (same --reduction for each).',
    )
    parser.add_argument('--list', action='store_true', help='List available saved runs (with model_weights) and exit')
    return parser.parse_args()


def _num_classes_total(dataset):
    if dataset == 'tiny-imagenet':
        return 200
    if dataset == 'cifar100':
        return 100
    return 10  # includes cifar10, cifar10-100, mnist, …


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


def _resolve_base_dir(result_dir, method, dataset, known_classes, model, optimizer, epochs, seed):
    """
    Return (base_dir, path_method_used, known_rel) where model_weights/model_seed_<seed>.pt exists.

    Tries ``iter_known_rel_paths_for_results`` (new ``N_known/variantX`` first, then legacy
    ``.../Known_*``) per experiments.known_layouts.
    """
    from experiments.known_layouts import iter_known_rel_paths_for_results

    result_path = Path(result_dir)
    for known_rel in iter_known_rel_paths_for_results(dataset, known_classes):
        sub = f"{dataset}/{known_rel}/{model}/{optimizer}/epochs_{epochs}"
        for path_method in [method, f"{method}_kplus1"]:
            base = result_path / path_method / sub
            model_path = base / "model_weights" / f"model_seed_{seed}.pt"
            if model_path.exists():
                return base, path_method, known_rel
    return None, None, None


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


def main():
    args = get_args()

    if args.list:
        list_saved_runs(args.result_dir)
        return

    num_classes_total = _num_classes_total(args.dataset)
    known_classes = _parse_known_classes(args.known_classes, args.num_known_classes, num_classes_total)
    k = len(known_classes)
    known_folder_label = "Known_" + "_".join(str(c) for c in known_classes)

    full_method = args.method
    negative_method, positive_aug = parse_method(args.method)
    neg_types = parse_negative_method(negative_method) or []

    base_dir, path_method_used, known_rel = _resolve_base_dir(
        args.result_dir, full_method, args.dataset, known_classes,
        args.model, args.optimizer, args.epochs_classifier, args.init_seed
    )
    if base_dir is None:
        print(f"No saved model found for: method={full_method} (tries {full_method}_kplus1), dataset={args.dataset}, "
              f"known={known_folder_label}, model={args.model}, optimizer={args.optimizer}, "
              f"epochs={args.epochs_classifier}, seed={args.init_seed}")
        print("Run with --list to see available runs.")
        return

    # Output dir: match resolved layout (grouped preset path or flat Known_*).
    out_dir = Path("latent_visualization") / path_method_used / args.dataset
    for p in known_rel.split("/"):
        out_dir = out_dir / p
    out_dir = out_dir / f"{args.model}_{args.optimizer}_epochs_{args.epochs_classifier}_seed_{args.init_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    reduction = args.reduction.lower()
    pen_path = out_dir / f"penultimate_{reduction}.png"
    logits_path = out_dir / f"logits_{reduction}.png"
    axis_label = _axis_label(reduction)
    rng = np.random.default_rng(42)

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
        (3, 32) if args.dataset in ['svhn', 'cifar10', 'cifar10-100', 'cifar100']
        else (3, 28) if args.dataset in ['mnist', 'mnist-emnist', 'fashion-mnist']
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
            if not metrics_payload_complete(metrics_dict):
                metrics_dict = compute_metrics_dict(feats, logits, types, display_labels)
                with open(metrics_path, "w", encoding="utf-8") as f:
                    json.dump(metrics_dict, f, indent=2)
        except Exception:
            metrics_dict = compute_metrics_dict(feats, logits, types, display_labels)
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics_dict, f, indent=2)
    else:
        metrics_dict = compute_metrics_dict(feats, logits, types, display_labels)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2)

    if args.metrics_only:
        print(f"Metrics saved to {metrics_path}")
        return

    plot_space = getattr(args, 'plot_space', None) or 'both'

    if plot_space == 'both':
        emb_pen = reduce_2d(feats, reduction, args)
        emb_logits = reduce_2d(logits, reduction, args)
        emb_pen_plot, emb_logits_plot, types_plot, labels_plot = subsample_by_class(
            emb_pen, emb_logits, types, display_labels, rng,
            max_per_class=args.max_per_class,
            max_per_class_pct=args.max_per_class_pct,
        )
    elif plot_space == 'penultimate':
        emb_pen = reduce_2d(feats, reduction, args)
        emb_pen_plot, _, types_plot, labels_plot = subsample_by_class(
            emb_pen, emb_pen, types, display_labels, rng,
            max_per_class=args.max_per_class,
            max_per_class_pct=args.max_per_class_pct,
        )
        emb_logits_plot = None
    else:
        emb_logits = reduce_2d(logits, reduction, args)
        _, emb_logits_plot, types_plot, labels_plot = subsample_by_class(
            emb_logits, emb_logits, types, display_labels, rng,
            max_per_class=args.max_per_class,
            max_per_class_pct=args.max_per_class_pct,
        )
        emb_pen_plot = None

    saved = []
    if plot_space in ('penultimate', 'both'):
        plot_latent(
            emb_pen_plot, types_plot, labels_plot,
            title=f"{axis_label} (penultimate) - {path_method_used} {args.dataset} {known_rel}",
            out_path=pen_path,
            reduction=reduction,
        )
        saved.append(pen_path.name)
    if plot_space in ('logits', 'both'):
        plot_latent(
            emb_logits_plot, types_plot, labels_plot,
            title=f"{axis_label} (logits) - {path_method_used} {args.dataset} {known_rel}",
            out_path=logits_path,
            reduction=reduction,
        )
        saved.append(logits_path.name)
    print(f"Plots saved to {out_dir} ({', '.join(saved)})")
    print(f"Metrics saved to {metrics_path}")


if __name__ == '__main__':
    main()

