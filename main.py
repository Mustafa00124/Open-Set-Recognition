"""
Centralized Open Set Recognition (OSR).

Train on a subset of classes (known_classes). Unknown = all other classes.
Methods: none (baseline), pos (positive only), n_<types> (negative only), b_<types> (both). Types: cp, f, fup, sh, ssh.
  - none: baseline (no augmentations).
  - negative_<types>: only negative augmentations, e.g. negative_cutpaste_fgsm. Positive aug = none.
  - positive_<aug>: only positive (no negatives). Positive aug: rand-augment only (p_ra or positive_rand-augment).
  - pos: positive only (RandAugment), no config. n_<types> / b_<types>: negative or both; only negative types after underscore (cp, f, fup, sh, ssh).

Evaluation: (1) accuracy on unknown classes (rejection rate), (2) AUROC from energy/unknownness scores.
"""
import os
# Allow duplicate OpenMP runtime (e.g. PyTorch + NumPy) to avoid crash before saving results
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataloader import get_osr_centralized_loaders
from experiments.known_layouts import get_known_path_parts
from models import (
    SimpleCNN,
    SimpleCNN2,
    SimpleCNN3,
    SimpleCNN4,
    SimpleCNN5,
    AlexNetStyleCNN,
    LeNet5,
    LargeCNN,
    VGG16BN,
    ResNet18Custom,
)
from algorithms import (
    train_osr_centralized,
    parse_negative_method,
    ssl_pretrain_backbone,
)
from evaluation import evaluate_centralized_osr
try:
    from augmentations.negative_augmentations import generate_permutations
except ImportError:
    from negative_augmentations import generate_permutations


# Short positive token -> internal name for get_transform (positive aug)
POS_SHORT_TO_INTERNAL = {"ra": "rand-augment"}
# Internal name -> full display name (for augmentations_full in JSON)
AUGMENTATION_FULL_NAMES = {
    "cutpaste": "CutPaste",
    "fgsm": "FGSM",
    "fgsm_until_positive": "FGSM until positive",
    "shuffle": "Shuffle",
    "smoothshuffle": "Smooth shuffle",
    "rand-augment": "RandAugment",
    "randaug_neg": "RandAug (negatives)",
}


def _normalize_positive_aug(pos_token):
    """Map pos/ra/rand-augment to internal positive aug name. Only rand-augment supported."""
    if not pos_token or pos_token == "none":
        return "none"
    if pos_token in ("pos", "ra") or pos_token in POS_SHORT_TO_INTERNAL:
        return "rand-augment"
    if pos_token == "rand-augment":
        return "rand-augment"
    return "none"


def parse_method(method_str):
    """
    Parse method into (negative_method, positive_aug).
    - none -> ('none', 'none')
    - pos -> ('none', 'rand-augment')   # positive only, no config
    - n_cp, n_sh, n_cp_f, n_sh_fup -> ('n_*', 'none')   # negative only; types after n_
    - b_cp, b_sh, b_cp_f, b_sh_fup -> ('n_*', 'rand-augment')   # both; types after b_ are negatives only, pos implied
    Long names (negative_*, positive_*, both_*_positive_*) still accepted.
    """
    s = method_str.strip()
    if s == "none":
        return "none", "none"
    # Positive only: pos (no suffix; positive has no config)
    if s == "pos":
        return "none", "rand-augment"
    # Short: n_<neg_types>
    if s.startswith("n_"):
        return s, "none"
    # Long: negative_*
    if s.startswith("negative_"):
        return s, "none"
    if s.startswith("negatives_"):
        return s, "none"
    # Legacy: p_ra, positive_*
    if s.startswith("p_"):
        return "none", _normalize_positive_aug(s[2:].strip() or "ra")
    if s.startswith("positive_"):
        return "none", _normalize_positive_aug(s[len("positive_"):].strip() or "rand-augment")
    # Both: b_<neg_types> — rest is negative types only; positive is always pos (RandAugment)
    if s.startswith("b_"):
        rest = s[2:].strip()
        if rest:
            neg_method = "n_" + rest if not rest.startswith("n_") else rest
            return neg_method, "rand-augment"
        return "none", "none"
    # Long: both_*_positive_*
    if s.startswith("both_"):
        rest = s[len("both_"):].strip()
        if "_positive_" in rest:
            idx = rest.index("_positive_")
            neg_part = rest[:idx].strip()
            if neg_part and not neg_part.startswith("n_") and not neg_part.startswith("negative_"):
                neg_part = "n_" + neg_part
            return neg_part or "none", _normalize_positive_aug(rest[idx + len("_positive_"):].strip())
        if rest:
            return "n_" + rest if not rest.startswith("n_") else rest, "rand-augment"
        return "none", "none"
    return s, "none"


def get_augmentations_full(method_str):
    """
    Return a list of full augmentation names used by this method (for JSON augmentations_full).
    E.g. 'n_cp_f' -> ['CutPaste', 'FGSM']; 'pos' -> ['RandAugment']; 'b_sh_fup' -> ['Shuffle', 'FGSM until positive', 'RandAugment'].
    """
    from algorithms import parse_negative_method
    neg_method, pos_aug = parse_method(method_str)
    full_list = []
    if neg_method and neg_method != "none":
        neg_types = parse_negative_method(neg_method)
        if neg_types:
            full_list.extend(AUGMENTATION_FULL_NAMES.get(t, t) for t in neg_types)
    if pos_aug and pos_aug != "none":
        full_list.append(AUGMENTATION_FULL_NAMES.get(pos_aug, pos_aug))
    return full_list


def _fmt_float_for_path(x):
    """Compact, filesystem-safe float token (e.g. 0.001 -> 1e-03)."""
    try:
        return f"{float(x):.3g}"
    except Exception:
        return str(x)


def _hyperparam_path_token(args, has_negatives, integration_mode):
    """
    Build a stable folder name that captures key run hyperparameters.
    Keeps paths readable while separating runs that would otherwise collide.
    """
    parts = [
        f"bs_{args.batch_size}",
        f"lr_{_fmt_float_for_path(args.cd_lr)}",
        f"wd_{_fmt_float_for_path(args.weight_decay)}",
        f"mom_{_fmt_float_for_path(args.momentum)}",
        f"grid_{args.grid_size}",
    ]
    if has_negatives:
        parts.append(f"neg_{integration_mode}")
        if integration_mode == "contrastive":
            parts.append(f"cl_{_fmt_float_for_path(args.contrastive_lambda)}")
            parts.append(f"cm_{_fmt_float_for_path(args.contrastive_margin)}")
    if args.ssl_method != "none":
        parts.append(f"ssl_{args.ssl_method}")
        parts.append(f"se_{args.ssl_epochs}")
        parts.append(f"slr_{_fmt_float_for_path(args.ssl_lr)}")
    return "__".join(parts)


def _method_label_for_saved_results(method_str, result_dir):
    """
    Normalize method labels for saved outputs in main experiments.
    Keeps UI/storage aligned with dashboard aliases: none, pos, neg, both.
    """
    rd = str(result_dir).replace("\\", "/")
    if "main_experiments" not in rd:
        return method_str
    s = str(method_str or "").strip()
    if s == "none":
        return "none"
    if s == "pos" or s.startswith("p_") or s.startswith("positive_"):
        return "pos"
    if s.startswith("n_") or s.startswith("negative_") or s.startswith("negatives_"):
        return "neg"
    if s.startswith("b_") or s.startswith("both_"):
        return "both"
    return s


def get_args():
    parser = argparse.ArgumentParser(
        description="Centralized OSR: method = none | pos | n_<types> | b_<types> (e.g. n_sh, b_cp_f)."
    )

    parser.add_argument('--init_seed', type=int, default=0, help='Random seed')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Dataset')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--cd_lr', type=float, default=0.01, help='Classifier learning rate')
    parser.add_argument('--epochs_classifier', type=int, default=10, help='Epochs for classifier')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    parser.add_argument('--datadir', type=str, default='./data', help='Data directory (folder in project root)')
    parser.add_argument('--model', type=str, default='SimpleCNN2',
                        help='Model: SimpleCNN, SimpleCNN2, ..., LargeCNN, alex, lenet, vgg16, resnet18')

    # OSR partition and method
    parser.add_argument('--num_known_classes', type=int, default=5,
                        help='Number of known classes (first num_known_classes in 0..K-1). Ignored if --known_classes is set.')
    parser.add_argument('--known_classes', type=str, default=None,
                        help='Class selection: comma-separated list (e.g. "2,3,4,5") OR single integer N for first N classes (e.g. "5" -> [0,1,2,3,4]). Overrides num_known_classes.')
    parser.add_argument('--method', type=str, default='none',
                        help='Method: none | pos | n_<types> | b_<types>. E.g. none, pos, n_sh, n_cp_f, b_sh, b_cp_f.')

    # Negative transformation options (for negative_* methods)
    parser.add_argument('--neg_epsilon', type=float, default=0.5, help='FGSM epsilon')
    parser.add_argument('--neg_alpha', type=float, default=0.002, help='FGSM step size')
    parser.add_argument('--neg_iters', type=int, default=5, help='FGSM iterations (fixed-step FGSM)')
    parser.add_argument('--neg_iters_until_positive', type=int, default=100, help='Max FGSM steps for fgsm_until_positive (stop early when classified as source class)')
    parser.add_argument('--grid_size', type=int, default=4, help='Grid size for shuffle')
    parser.add_argument('--permutation_path', type=str, default='permutations.pt', help='Path for shuffle permutations')
    parser.add_argument('--no_kplus1', action='store_true',
                        help='For negative methods: use k heads and zero-logit loss for negatives (eval via max logit). Default: use k+1 heads and assign negatives to unknown class.')
    parser.add_argument('--neg_loss_lambda', type=float, default=1.0,
                        help='Weight for negative zero-logit loss when using --no_kplus1. Total loss = CE(pos) + lambda * E~(neg). Default: 1.0.')
    parser.add_argument('--neg_integration', type=str, default='kplus1', choices=['kplus1', 'k', 'kk', 'contrastive'],
                        help='Negative integration mode: kplus1 (single unknown head), k (k-head energy), kk (k positive + k negative heads), contrastive (k heads + push positives away from generated negatives).')
    parser.add_argument('--contrastive_lambda', type=float, default=0.2,
                        help='Weight for contrastive repulsion loss when --neg_integration=contrastive.')
    parser.add_argument('--contrastive_margin', type=float, default=0.0,
                        help='Cosine margin for contrastive repulsion; penalize sim > margin.')
    parser.add_argument('--ssl_method', type=str, default='none', choices=['none', 'jigsaw', 'masked_prediction', 'contrastive'],
                        help='Optional SSL pretraining before supervised OSR training.')
    parser.add_argument('--ssl_epochs', type=int, default=10, help='SSL pretraining epochs.')
    parser.add_argument('--ssl_lr', type=float, default=1e-3, help='SSL pretraining learning rate.')
    parser.add_argument('--ssl_weight_decay', type=float, default=1e-5, help='SSL pretraining weight decay.')
    parser.add_argument('--ssl_temperature', type=float, default=0.2, help='Temperature for contrastive SSL.')
    parser.add_argument('--ssl_mask_ratio', type=float, default=0.4, help='Mask ratio for masked prediction SSL.')
    parser.add_argument('--ssl_mask_block_size', type=int, default=4, help='Block size for masked prediction SSL.')
    parser.add_argument('--ssl_freeze_backbone', action='store_true',
                        help='Freeze backbone after SSL pretraining and train only classifier in supervised stage.')

    # Optimization
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--momentum', type=float, default=0.9)

    # Output
    parser.add_argument('--no_save_results', action='store_true',
                        help='Do not save any results to disk (no result_dir, no classifier; for quick testing).')
    parser.add_argument('--save_classifier', action='store_true', help='Save model weights (ignored if --no_save_results)')
    parser.add_argument('--result_dir', type=str, default='results/main_experiments', help='Output directory (used only when saving results)')
    parser.add_argument('--save_sample_images', action='store_true',
                        help='Save positive+negative sample pairs from first epoch first batch to augmentations/sample_images/<method>/<dataset>/')
    parser.add_argument('--no_bls_evt', action='store_true', help='Do not compute BLS/EVT unknown accuracy (skip train_loader in evaluation)')
    parser.add_argument('--progress_file', type=str, default=None,
                        help='If set, write current epoch/total_epochs/loss here for dashboard progress (JSON, overwritten each epoch).')

    return parser.parse_args()


def build_model(args, channels, size, out_dim):
    n_k = 16
    if args.model == 'SimpleCNN':
        return SimpleCNN(in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim)
    if args.model == 'SimpleCNN2':
        return SimpleCNN2(in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim)
    if args.model == 'SimpleCNN3':
        return SimpleCNN3(in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim)
    if args.model == 'SimpleCNN4':
        return SimpleCNN4(in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim)
    if args.model == 'SimpleCNN5':
        return SimpleCNN5(in_channels=channels, input_size=size, n_kernels=n_k, out_dim=out_dim)
    if args.model == 'alex':
        return AlexNetStyleCNN(num_classes=out_dim, in_channels=channels, input_size=size)
    if args.model == 'lenet':
        return LeNet5(in_channels=channels, input_size=size, out_dim=out_dim)
    if args.model in ('largecnn', 'LargeCNN'):
        return LargeCNN(in_channels=channels, input_size=size, out_dim=out_dim)
    if args.model == 'vgg16':
        return VGG16BN(in_channels=channels, input_size=size, out_dim=out_dim)
    if args.model == 'resnet18':
        return ResNet18Custom(in_channels=channels, input_size=size, out_dim=out_dim)
    raise NotImplementedError(f"Model {args.model} not supported.")


def main():
    args = get_args()
    full_method = args.method
    negative_method, positive_aug = parse_method(args.method)
    args.method = negative_method
    # Keep original method name for sample image paths so b_* and n_* are saved in different folders.
    args.method_display = full_method
    # If using shuffle-based negatives (or randaug_neg which uses shuffle), append grid size to the method name for result dirs.
    neg_types = parse_negative_method(negative_method) or []
    if "shuffle" in neg_types or "smoothshuffle" in neg_types or "randaug_neg" in neg_types:
        full_method = f"{full_method}_{args.grid_size}"
        args.method_display = full_method

    np.random.seed(args.init_seed)
    torch.manual_seed(args.init_seed)
    random.seed(args.init_seed)

    # Dataset dimensions
    if args.dataset == 'tiny-imagenet':
        num_classes_total = 200
    elif args.dataset == 'cifar100':
        num_classes_total = 100
    else:
        num_classes_total = 10

    if args.known_classes:
        parts = [c.strip() for c in args.known_classes.split(',') if c.strip()]
        if not parts:
            raise ValueError("--known_classes must be non-empty (e.g. '2,3,4,5' or '5' for first 5 classes)")
        if len(parts) == 1 and parts[0].isdigit():
            n = int(parts[0])
            if n < 1 or n > num_classes_total:
                raise ValueError(f"known_classes scalar must be in [1, {num_classes_total}] for {args.dataset}")
            known_classes = list(range(n))
            k = n
        else:
            known_classes = [int(c) for c in parts]
            for c in known_classes:
                if c < 0 or c >= num_classes_total:
                    raise ValueError(f"Each class in known_classes must be in [0, {num_classes_total - 1}] for {args.dataset}")
            k = len(known_classes)
    else:
        if args.num_known_classes < 1 or args.num_known_classes > num_classes_total:
            raise ValueError(f"num_known_classes must be in [1, {num_classes_total}] for {args.dataset}")
        known_classes = list(range(args.num_known_classes))
        k = args.num_known_classes
    has_negatives = parse_negative_method(args.method) is not None
    if has_negatives:
        integration_mode = getattr(args, "neg_integration", "kplus1")
        if getattr(args, "no_kplus1", False) and integration_mode == "kplus1":
            integration_mode = "k"
    else:
        integration_mode = "none"
    args.neg_integration = integration_mode
    args.kplus1 = (integration_mode == "kplus1")

    if has_negatives and integration_mode == "kplus1":
        out_dim = k + 1
    elif has_negatives and integration_mode == "kk":
        out_dim = 2 * k
    else:
        out_dim = k
    args.num_known_classes = k

    channels, size = (
        (3, 32) if args.dataset in ['svhn', 'cifar10', 'cifar100']
        else (3, 28) if args.dataset in ['mnist', 'fashion-mnist']
        else (3, 32) if args.dataset == 'tiny-imagenet'
        else (3, 224)
    )

    if has_negatives and (
        'shuffle' in (parse_negative_method(args.method) or []) or
        'smoothshuffle' in (parse_negative_method(args.method) or []) or
        'randaug_neg' in (parse_negative_method(args.method) or [])
    ):
        if not Path(args.permutation_path).exists():
            generate_permutations(grid_size=args.grid_size, save_path=args.permutation_path)

    print(f"Centralized OSR: dataset={args.dataset}, method={full_method}, known_classes={known_classes}")
    train_loader, test_loader, _ = get_osr_centralized_loaders(
        args.dataset,
        args.datadir,
        known_classes=known_classes,
        train_bs=args.batch_size,
        test_bs=256,
        drop_last=False,
        positive_aug=positive_aug,
        args=args,
    )

    model = build_model(args, channels, size, out_dim)
    device = torch.device(args.device)
    ssl_history = ssl_pretrain_backbone(model, train_loader, args, device)

    loss_history, loss_neg_history, val_history = train_osr_centralized(
        model, train_loader, args, device,
        test_loader=test_loader,
        known_classes=known_classes,
        method=args.method,
        num_total_classes=num_classes_total,
        eval_every=5,
    )
    eval_train_loader = None if getattr(args, 'no_bls_evt', False) else train_loader
    results = evaluate_centralized_osr(
        model, test_loader, known_classes, has_negatives, device,
        num_total_classes=num_classes_total,
        use_kplus1=args.kplus1,
        integration_mode=integration_mode,
        train_loader=eval_train_loader,
    )

    print('Centralized OSR run complete.')
    print(f"  Known-class accuracy: {results['known_accuracy']:.2f}%")
    print(f"  Unknown-class accuracy (rejection): {results['unknown_accuracy']:.2f}%")
    print(f"  AUROC ({results['score_type']}): {results['auroc']:.4f}")
    print(f"  FPR95 ({results['score_type']}): {results['fpr95']:.4f}")
    print(f"  AUPR-in: {results['aupr_in']:.4f}  AUPR-out: {results['aupr_out']:.4f}")
    print(f"  OSCR ({results['score_type']}): {results['oscr']:.4f}")

    save_results = not getattr(args, 'no_save_results', False)
    if save_results:
        # results / method / dataset / Known_<classes> / model / optimizer / epochs_<N> / result_json | confusion_matrix | model_weights
        # Differentiate integration modes so runs do not overwrite each other.
        mode_suffix = {
            "kplus1": "_kplus1",
            "k": "",
            "kk": "_kk",
            "contrastive": "_contrastive",
        }.get(integration_mode, "")
        method_saved = _method_label_for_saved_results(full_method, args.result_dir)
        path_method = f"{method_saved}{mode_suffix}" if has_negatives else method_saved
        known_path_parts = get_known_path_parts(args.dataset, known_classes)
        hp_token = _hyperparam_path_token(args, has_negatives, integration_mode)
        base_dir = (
            Path(args.result_dir)
            / path_method
            / args.dataset
            / Path(*known_path_parts)
            / args.model
            / args.optimizer
            / f"epochs_{args.epochs_classifier}"
            / "hparams"
            / hp_token
        ).resolve()
        result_json_dir = base_dir / "result_json"
        confusion_matrix_dir = base_dir / "confusion_matrix"
        model_weights_dir = base_dir / "model_weights"
        graphs_dir = base_dir / "graphs"
        for d in (result_json_dir, confusion_matrix_dir, model_weights_dir, graphs_dir):
            d.mkdir(parents=True, exist_ok=True)

        seed = args.init_seed
        results_out = {
            'method': method_saved,
            'augmentations_full': get_augmentations_full(full_method),
            'dataset': args.dataset,
            'model': args.model,
            'num_known_classes': k,
            'known_classes': known_classes,
            'epochs': args.epochs_classifier,
            'batch_size': args.batch_size,
            'cd_lr': args.cd_lr,
            'seed': seed,
            'neg_integration': integration_mode if has_negatives else None,
            'kplus1': args.kplus1 if has_negatives else None,
            'neg_loss_lambda': getattr(args, 'neg_loss_lambda', 1.0) if (has_negatives and integration_mode == 'k') else None,
            'contrastive_lambda': getattr(args, 'contrastive_lambda', 0.2) if (has_negatives and integration_mode == 'contrastive') else None,
            'contrastive_margin': getattr(args, 'contrastive_margin', 0.0) if (has_negatives and integration_mode == 'contrastive') else None,
            'ssl_method': args.ssl_method,
            'ssl_epochs': args.ssl_epochs if args.ssl_method != 'none' else None,
            'ssl_freeze_backbone': bool(args.ssl_freeze_backbone) if args.ssl_method != 'none' else None,
            'ssl_pretrain_final_loss': (ssl_history[-1]['loss'] if ssl_history else None),
            'known_accuracy': results['known_accuracy'],
            'unknown_accuracy': results['unknown_accuracy'],
            'auroc': results['auroc'],
            'fpr95': results['fpr95'],
            'aupr_in': results['aupr_in'],
            'aupr_out': results['aupr_out'],
            'oscr': results['oscr'],
            'score_type': results['score_type'],
        }
        if 'unknown_accuracy_bls' in results:
            results_out['unknown_accuracy_bls'] = results['unknown_accuracy_bls']
        if 'unknown_accuracy_evt' in results:
            results_out['unknown_accuracy_evt'] = results['unknown_accuracy_evt']
        json_path = result_json_dir / f"results_seed_{seed}.json"
        with open(json_path, 'w') as f:
            json.dump(results_out, f, indent=4)

        try:
            cm = np.array(results['confusion_matrix'])
            row_labels = results.get('confusion_matrix_row_labels', [f"row_{i}" for i in range(cm.shape[0])])
            col_labels = results.get('confusion_matrix_col_labels', [f"col_{j}" for j in range(cm.shape[1])])
            cm_json_path = confusion_matrix_dir / f"confusion_matrix_seed_{seed}.json"
            with open(cm_json_path, 'w') as f:
                json.dump({
                    'confusion_matrix': cm.tolist(),
                    'confusion_matrix_row_labels': list(row_labels),
                    'confusion_matrix_col_labels': list(col_labels),
                }, f, indent=2)
            cm_path = confusion_matrix_dir / f"confusion_matrix_seed_{seed}.png"
            n_rows, n_cols = cm.shape
            fig, ax = plt.subplots(figsize=(max(6, n_cols * 0.7), max(5, n_rows * 0.5)))
            im = ax.imshow(cm, cmap='Blues')
            ax.set_xticks(np.arange(n_cols))
            ax.set_yticks(np.arange(n_rows))
            ax.set_xticklabels(col_labels)
            ax.set_yticklabels(row_labels)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
            cm_max = cm.max()
            for i in range(n_rows):
                for j in range(n_cols):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm_max / 2 else "white")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title("Confusion matrix (true = known/unknown_*, pred = known/unknown)")
            fig.tight_layout()
            plt.savefig(cm_path, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Warning: could not save confusion matrix (JSON/PNG): {e}")

        graph_json_path = graphs_dir / f"loss_and_scores_seed_{seed}.json"
        try:
            graph_data = {
                'train_loss': [float(x) for x in loss_history],
                'epoch': list(range(1, len(loss_history) + 1)),
            }
            if loss_neg_history:
                graph_data['train_loss_negative'] = [float(x) for x in loss_neg_history]
            if val_history:
                graph_data['val_epoch'] = [v['epoch'] for v in val_history]
                graph_data['val_known_accuracy'] = [v['known_accuracy'] for v in val_history]
                graph_data['val_unknown_accuracy'] = [v['unknown_accuracy'] for v in val_history]
                graph_data['val_auroc'] = [v['auroc'] for v in val_history]
                graph_data['val_aupr_in'] = [v['aupr_in'] for v in val_history]
                graph_data['val_aupr_out'] = [v['aupr_out'] for v in val_history]
                if val_history and 'unknown_accuracy_bls' in val_history[0]:
                    graph_data['val_unknown_accuracy_bls'] = [v['unknown_accuracy_bls'] for v in val_history]
                if val_history and 'unknown_accuracy_evt' in val_history[0]:
                    graph_data['val_unknown_accuracy_evt'] = [v['unknown_accuracy_evt'] for v in val_history]
            with open(graph_json_path, 'w') as f:
                json.dump(graph_data, f, indent=2)
        except Exception as e:
            print(f"Warning: could not save loss/scores JSON to {graph_json_path}: {e}")

        graph_path = graphs_dir / f"loss_and_scores_seed_{seed}.png"
        try:
            fig, (ax_loss, ax_scores) = plt.subplots(2, 1, figsize=(10, 8), sharex=False)
            epochs_x = list(range(1, len(loss_history) + 1))
            ax_loss.plot(epochs_x, loss_history, 'b-', linewidth=2, label='Train loss (total)')
            if loss_neg_history:
                ax_loss.plot(epochs_x, loss_neg_history, 'r-', linewidth=2, label='Train loss (negative)')
            ax_loss.set_ylabel('Loss')
            ax_loss.set_title('Train loss vs epoch')
            ax_loss.legend(loc='upper right')
            ax_loss.grid(True, alpha=0.3)

            if val_history:
                ep = [v['epoch'] for v in val_history]
                ax_scores.plot(ep, [v['known_accuracy'] for v in val_history], 'g-o', label='Known acc (%)', markersize=6)
                ax_scores.plot(ep, [v['unknown_accuracy'] for v in val_history], 'c-s', label='Unknown acc (0.5)', markersize=6)
                if 'unknown_accuracy_bls' in val_history[0]:
                    ax_scores.plot(ep, [v['unknown_accuracy_bls'] for v in val_history], 'b-^', label='Unknown acc (BLS)', markersize=6)
                if 'unknown_accuracy_evt' in val_history[0]:
                    ax_scores.plot(ep, [v['unknown_accuracy_evt'] for v in val_history], 'r-v', label='Unknown acc (EVT)', markersize=6)
                ax_scores.plot(ep, [v['auroc'] * 100 for v in val_history], 'm-^', label='AUROC (×100)', markersize=6)
                ax_scores.plot(ep, [v['aupr_in'] * 100 for v in val_history], 'y-<', label='AUPR-in (×100)', markersize=6)
                ax_scores.plot(ep, [v['aupr_out'] * 100 for v in val_history], 'k->', label='AUPR-out (×100)', markersize=6)
            ax_scores.set_xlabel('Epoch')
            ax_scores.set_ylabel('Score')
            ax_scores.set_title('Validation: known/unknown accuracy & AUROC')
            ax_scores.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
            ax_scores.grid(True, alpha=0.3)
            fig.tight_layout(rect=[0, 0, 0.82, 1])
            plt.savefig(graph_path, dpi=150, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Warning: could not save loss/scores graph to {graph_path}: {e}")

        if args.save_classifier:
            model_path = model_weights_dir / f"model_seed_{seed}.pt"
            torch.save(model.state_dict(), model_path)
            print(f"Results saved to {base_dir} (JSON, confusion matrix, graphs, model: {model_path})")
        else:
            print(f"Results saved to {base_dir} (JSON, confusion matrix, graphs)")
    else:
        print("Results not saved (--no_save_results).")


if __name__ == '__main__':
    main()
