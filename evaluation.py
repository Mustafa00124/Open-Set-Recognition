"""
OSR evaluation metrics.
- OSR metrics: compute_osr_metrics(scores, labels, preds, known_classes) -> known_accuracy, unknown_accuracy, auroc.
  AUROC uses ROC curve integration (compute_auroc_from_scores); OSCR combines known/unknown (compute_oscr).
- Centralized OSR eval (including confusion matrix and OSCR): evaluate_centralized_osr(...).
- For k-class (non-k+1): BLS and EVT thresholds for unknown accuracy (no arbitrary 0.5).
"""
import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.stats import weibull_min
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _unwrap_logits(out):
    """Handle (logits, aux) or logits."""
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def compute_known_accuracy(labels, preds, known_mask, known_classes, use_kplus1_effective):
    """Known-class accuracy (0-100): % of known samples correctly classified."""
    known_classes_arr = np.array(known_classes)
    total_known = int(known_mask.sum())
    if total_known == 0:
        return 0.0
    if use_kplus1_effective:
        # k+1 model: known classes are 1..k
        known_labels_remapped = np.array(
            [np.where(known_classes_arr == l)[0][0] + 1 for l in labels[known_mask]]
        )
    else:
        # k-class model: known classes are 0..k-1
        known_labels_remapped = np.array(
            [np.where(known_classes_arr == l)[0][0] for l in labels[known_mask]]
        )
    correct_known = (preds[known_mask] == known_labels_remapped).sum()
    return 100.0 * correct_known / total_known


def compute_unknown_accuracy(labels, preds, scores, unknown_mask, use_kplus1_effective,
                             raw_max_logits=None, threshold_max_logit=None):
    """
    Unknown-class accuracy / rejection rate (0-100):
    - If threshold_max_logit and raw_max_logits are provided (BLS/EVT): reject when raw_max_logits < threshold (all types).
    - Else with k+1 (effective): % of unknown samples predicted as class 0 (unknown head).
    - Else with k-class: use scores > 0.5 (fixed threshold).
    """
    total_unknown = int(unknown_mask.sum())
    if total_unknown == 0:
        return 0.0
    if threshold_max_logit is not None and raw_max_logits is not None:
        # BLS/EVT: reject when max logit < threshold (used for all integration types)
        correct_reject = (raw_max_logits[unknown_mask] < threshold_max_logit).sum()
    elif use_kplus1_effective:
        correct_reject = (preds[unknown_mask] == 0).sum()
    else:
        correct_reject = (scores[unknown_mask] > 0.5).sum()
    return 100.0 * correct_reject / total_unknown


def compute_auroc_osr(known_scores, unknown_scores):
    """
    Open-set AUROC in [0, 1]. Expects knownness scores (higher = more known).
    Uses ROC curve integration (compute_auroc_from_scores), scaled to [0, 1].
    """
    if len(unknown_scores) == 0 or len(known_scores) == 0:
        return 0.0
    auroc_100 = compute_auroc_from_scores(
        np.asarray(known_scores), np.asarray(unknown_scores), stype='Bas'
    )
    return auroc_100 / 100.0


def compute_fpr95_osr(known_scores, unknown_scores):
    """
    FPR95: false positive rate when true positive rate is 95%.
    Expects knownness scores (higher = more known). Returns value in [0, 1] (lower is better).
    """
    if len(unknown_scores) == 0 or len(known_scores) == 0:
        return 0.0
    _, _, tnr_at_tpr95 = get_curve_online(
        np.asarray(known_scores), np.asarray(unknown_scores), stypes=['Bas']
    )
    # FPR95 = 1 - TNR at TPR95 (TNR = 1 - FPR)
    return float(1.0 - tnr_at_tpr95['Bas'])


def compute_osr_metrics(scores, labels, preds, known_classes, use_kplus1_effective, knownness_scores=None):
    """
    Compute OSR metrics.
    scores: unknownness (higher = more unknown), used for unknown_accuracy and confusion matrix.
    knownness_scores: optional knownness (higher = more known), used for AUROC. If None, derived from scores as (1 - scores).
    use_kplus1_effective: True if model has k+1 heads and unknown class (pred 0 = unknown).
    Returns: dict with known_accuracy, unknown_accuracy, auroc (scalars).
    """
    known_set = set(int(c) for c in known_classes)
    known_mask = np.array([l in known_set for l in labels])
    unknown_mask = ~known_mask
    if knownness_scores is not None:
        auroc_known = knownness_scores[known_mask].tolist()
        auroc_unknown = knownness_scores[unknown_mask].tolist()
    else:
        auroc_known = (1.0 - scores[known_mask]).tolist()
        auroc_unknown = (1.0 - scores[unknown_mask]).tolist()

    known_accuracy = compute_known_accuracy(labels, preds, known_mask, known_classes, use_kplus1_effective)
    unknown_accuracy = compute_unknown_accuracy(labels, preds, scores, unknown_mask, use_kplus1_effective)
    auroc = compute_auroc_osr(auroc_known, auroc_unknown)
    fpr95 = compute_fpr95_osr(auroc_known, auroc_unknown)
    aupr_in, aupr_out = compute_aupr_osr(auroc_known, auroc_unknown)

    return {
        "known_accuracy": float(known_accuracy),
        "unknown_accuracy": float(unknown_accuracy),
        "auroc": float(auroc),
        "fpr95": float(fpr95),
        "aupr_in": float(aupr_in),
        "aupr_out": float(aupr_out),
    }


def compute_oscr(pred_k, pred_u, labels, use_unknown_logit):
    """
    OSCR combining known/unknown. Uses knownness scores (higher = more known).
    - If use_unknown_logit: knownness = 1 - P(unknown) = 1 - probs[:, 0].
    - Else: knownness = max(prob) over known classes.
    """
    if use_unknown_logit:
        x1 = 1.0 - pred_k[:, 0]
        x2 = 1.0 - pred_u[:, 0]
    else:
        x1 = np.max(pred_k, axis=1)
        x2 = np.max(pred_u, axis=1)
    pred = np.argmax(pred_k, axis=1)
    m_x1 = np.zeros(len(x1))
    m_x1[pred == labels] = 1
    k_target = np.concatenate((m_x1, np.zeros(len(x2))), axis=0)
    u_target = np.concatenate((np.zeros(len(x1)), np.ones(len(x2))), axis=0)
    predict = np.concatenate((x1, x2), axis=0)
    n = len(predict)
    CCR = [0 for x in range(n+2)]
    FPR = [0 for x in range(n+2)]
    idx = predict.argsort()
    s_k_target = k_target[idx]
    s_u_target = u_target[idx]
    for k in range(n-1):
        CC = s_k_target[k+1:].sum()
        FP = s_u_target[k:].sum()
        CCR[k] = float(CC) / float(len(x1))
        FPR[k] = float(FP) / float(len(x2))
    CCR[n], FPR[n] = 0.0, 0.0
    CCR[n+1], FPR[n+1] = 1.0, 1.0
    ROC = sorted(zip(FPR, CCR), reverse=True)
    OSCR = 0
    for j in range(n+1):
        h = ROC[j][0] - ROC[j+1][0]
        w = (ROC[j][1] + ROC[j+1][1]) / 2.0
        OSCR = OSCR + h*w
    return OSCR


def get_curve_online(known, novel, stypes=['Bas']):
    tp, fp = dict(), dict()
    tnr_at_tpr95 = dict()
    for stype in stypes:
        known = np.sort(known)
        novel = np.sort(novel)
        num_k, num_n = known.shape[0], novel.shape[0]
        tp[stype] = -np.ones([num_k+num_n+1], dtype=int)
        fp[stype] = -np.ones([num_k+num_n+1], dtype=int)
        tp[stype][0], fp[stype][0] = num_k, num_n
        k, n = 0, 0
        for l in range(num_k+num_n):
            if k == num_k:
                tp[stype][l+1:] = tp[stype][l]
                fp[stype][l+1:] = np.arange(fp[stype][l]-1, -1, -1)
                break
            elif n == num_n:
                tp[stype][l+1:] = np.arange(tp[stype][l]-1, -1, -1)
                fp[stype][l+1:] = fp[stype][l]
                break
            else:
                if novel[n] < known[k]:
                    n += 1
                    tp[stype][l+1] = tp[stype][l]
                    fp[stype][l+1] = fp[stype][l] - 1
                else:
                    k += 1
                    tp[stype][l+1] = tp[stype][l] - 1
                    fp[stype][l+1] = fp[stype][l]
        tpr95_pos = np.abs(tp[stype] / num_k - .95).argmin()
        tnr_at_tpr95[stype] = 1. - fp[stype][tpr95_pos] / num_n
    return tp, fp, tnr_at_tpr95

def compute_auroc_from_scores(known_scores, unknown_scores, stype='Bas'):
    """AUROC in [0, 100]. Higher score = more 'known-like'."""
    tp, fp, _ = get_curve_online(known_scores, unknown_scores, stypes=[stype])
    tpr = np.concatenate([[1.], tp[stype]/tp[stype][0], [0.]])
    fpr = np.concatenate([[1.], fp[stype]/fp[stype][0], [0.]])
    return 100. * (-np.trapz(1. - fpr, tpr))


def _compute_aupr_from_knownness(known_scores, unknown_scores, positive_class='out'):
    """
    AUPR in [0, 1] from knownness scores (higher = more known).
    positive_class: 'in' = known as positive (in-distribution), 'out' = unknown as positive (out-of-distribution).
    """
    known_scores = np.asarray(known_scores, dtype=np.float64)
    unknown_scores = np.asarray(unknown_scores, dtype=np.float64)
    n_known, n_unknown = len(known_scores), len(unknown_scores)
    if positive_class == 'out':
        if n_unknown == 0:
            return 0.0
        # Score = unknownness (higher = more likely unknown). Positive = unknown.
        scores = np.concatenate([-known_scores, -unknown_scores])
        y_true = np.concatenate([np.zeros(n_known), np.ones(n_unknown)])
        n_pos = n_unknown
    else:
        if n_known == 0:
            return 0.0
        # Score = knownness. Positive = known.
        scores = np.concatenate([known_scores, unknown_scores])
        y_true = np.concatenate([np.ones(n_known), np.zeros(n_unknown)])
        n_pos = n_known
    idx = np.argsort(-scores)
    y_sorted = y_true[idx]
    tp_cum = np.cumsum(y_sorted)
    precisions = tp_cum / (np.arange(1, len(tp_cum) + 1, dtype=np.float64))
    recalls = tp_cum / n_pos
    rec = np.concatenate([[0.0], recalls, [1.0]])
    prec = np.concatenate([[1.0], precisions, [precisions[-1] if len(precisions) else 0.0]])
    return float(np.trapz(prec, rec))


def compute_aupr_osr(known_scores, unknown_scores):
    """
    AUPR-in and AUPR-out in [0, 1]. Expects knownness scores (higher = more known).
    Returns (aupr_in, aupr_out).
    """
    if len(unknown_scores) == 0 and len(known_scores) == 0:
        return 0.0, 0.0
    aupr_in = _compute_aupr_from_knownness(known_scores, unknown_scores, positive_class='in')
    aupr_out = _compute_aupr_from_knownness(known_scores, unknown_scores, positive_class='out')
    return aupr_in, aupr_out

#=============================
# BLS and EVT thresholds for k-class unknown accuracy
#=============================


def _get_train_logits(model, train_loader, device):
    """
    Run model on train_loader (known classes only, labels 0..k-1).
    Returns (labels, preds, raw_max_logits) where raw_max_logits = max(logits, axis=1).
    """
    model.eval()
    labels_list, preds_list, max_logits_list = [], [], []
    with torch.no_grad():
        for X, y in train_loader:
            X = X.to(device)
            out = _unwrap_logits(model(X))
            logits = out.cpu().numpy()
            pred = np.argmax(logits, axis=1)
            max_logits = np.max(logits, axis=1)
            labels_list.append(y.numpy() if hasattr(y, 'numpy') else np.array(y))
            preds_list.append(pred)
            max_logits_list.append(max_logits)
    model.train()
    labels = np.concatenate(labels_list, axis=0)
    preds = np.concatenate(preds_list, axis=0)
    raw_max_logits = np.concatenate(max_logits_list, axis=0)
    return labels, preds, raw_max_logits


def _compute_bls_threshold(model, train_loader, device):
    """
    Boundary Logit Score: per class, minimum max-logit among correctly classified samples;
    global threshold = min over classes. Reject when max(logit) < this threshold.
    Returns float or None if not enough data.
    """
    labels, preds, raw_max_logits = _get_train_logits(model, train_loader, device)
    if len(labels) == 0:
        return None
    k = int(labels.max()) + 1
    per_class_mins = []
    for c in range(k):
        correct = (labels == c) & (preds == c)
        if correct.sum() == 0:
            continue
        per_class_mins.append(np.min(raw_max_logits[correct]))
    if not per_class_mins:
        return None
    return float(np.min(per_class_mins))


def _compute_evt_threshold(model, train_loader, device, tail_percentile=0.01):
    """
    EVT: fit Weibull to max-logits of known training samples; reject samples in the
    top (1 - tail_percentile) extreme region of the lower tail, i.e. threshold = ppf(tail_percentile).
    Reject when max(logit) < this threshold. Requires scipy. Returns float or None.
    """
    if not _HAS_SCIPY:
        return None
    _, _, raw_max_logits = _get_train_logits(model, train_loader, device)
    if len(raw_max_logits) < 2:
        return None
    try:
        params = weibull_min.fit(raw_max_logits, floc=0)
        threshold = float(weibull_min.ppf(tail_percentile, *params))
        return threshold
    except Exception:
        return None


def _min_max_normalize(x):
    """Min-max normalize to [0, 1]. If constant, return 0.5."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    if hi <= lo:
        return np.full_like(x, 0.5)
    return (x - lo) / (hi - lo)


def _get_unknownness_scores(model, test_loader, known_classes, use_kplus1_effective, device, integration_mode="kplus1"):
    """
    Return (scores, labels, preds, probs, knownness).
    - knownness: used for AUROC only (higher = more known).
      - k+1 (effective): knownness = 1 - P(unknown) = 1 - probs[:, 0].
      - kk: knownness = max(pos_logits) - max(neg_logits).
      - k-class or k-heads-with-negatives: knownness = max(logits) (raw).
    - scores: for unknown_accuracy and confusion matrix:
      - k+1 (effective): use preds (class 0); scores min-max from raw unknown logit.
      - kk: raw unknownness = max(neg_logits) - max(pos_logits), then min-max normalized.
      - k-class: raw unknownness = -max(logits), then min-max normalized.
    """
    model.eval()
    logits_list, labels_list, preds_list, probs_list = [], [], [], []
    raw_unknownness_list = []
    raw_max_logits_list = []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            out = _unwrap_logits(model(X))
            logits = out.cpu().numpy()
            raw_max_logits_list.append(np.max(logits, axis=1))
            if integration_mode == "kk":
                k = len(known_classes)
                pos_logits = logits[:, :k]
                neg_logits = logits[:, k:2 * k]
                max_pos = np.max(pos_logits, axis=1)
                max_neg = np.max(neg_logits, axis=1)
                raw_unk = max_neg - max_pos
                knownness_scores = max_pos - max_neg
                pred_known = np.argmax(pos_logits, axis=1)
                pred = np.where(raw_unk > 0.0, 0, pred_known + 1)
                p_unknown = 1.0 / (1.0 + np.exp(-raw_unk))
                p_known = F.softmax(torch.tensor(pos_logits), dim=1).numpy() * (1.0 - p_unknown[:, None])
                probs = np.concatenate([p_unknown[:, None], p_known], axis=1)
            else:
                probs = F.softmax(out, dim=1).cpu().numpy()
                pred = out.argmax(dim=1).cpu().numpy()
                # Knownness for AUROC: k+1 (effective) = 1 - P(unknown); else = max logit over all.
                if use_kplus1_effective:
                    knownness_scores = 1.0 - probs[:, 0]
                    raw_unk = logits[:, 0]  # raw unknown logit (higher = more unknown)
                else:
                    knownness_scores = np.max(logits, axis=1)
                    raw_unk = -np.max(logits, axis=1)  # k-class: higher = more unknown
            logits_list.append(knownness_scores)
            raw_unknownness_list.append(raw_unk)
            labels_list.append(y.numpy() if hasattr(y, 'numpy') else np.array(y))
            preds_list.append(pred)
            probs_list.append(probs)
    model.train()
    knownness = np.concatenate(logits_list, axis=0)
    raw_unknownness = np.concatenate(raw_unknownness_list, axis=0)
    raw_max_logits = np.concatenate(raw_max_logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    preds = np.concatenate(preds_list, axis=0)
    probs = np.concatenate(probs_list, axis=0)
    # Min-max normalize unknownness for threshold 0.5 (used for k-class unknown_accuracy and confusion matrix)
    scores = _min_max_normalize(raw_unknownness)
    return scores, labels, preds, probs, knownness, raw_max_logits


def _build_confusion_matrix_rectangular(labels, preds, scores, known_classes, use_kplus1_effective, num_total_classes=None):
    """
    Rectangular confusion: rows = true (known first, then unknown_*);
    cols = pred (known first, then unknown).
    - With k+1 (effective): model k+1 (pred 0=unknown, 1..k=known).
    - With k-class or k-heads-with-negatives: model k (0..k-1=known); unknown derived from score threshold (>0.5).
    """
    known_classes_arr = np.array(known_classes)
    known_set = set(int(c) for c in known_classes)
    k = len(known_classes)
    unknown_classes = sorted(set(int(l) for l in labels) - known_set)
    if num_total_classes is not None:
        unknown_classes = sorted(set(range(num_total_classes)) - known_set)
    n_true = k + len(unknown_classes)
    n_pred = k + 1
    row_labels = [f"known_{c}" for c in known_classes] + [f"unknown_{c}" for c in unknown_classes]
    col_labels = [f"known_{c}" for c in known_classes] + ["unknown"]

    true_row = np.zeros(len(labels), dtype=np.int64)
    for i in range(len(labels)):
        if labels[i] in known_set:
            true_row[i] = int(np.where(known_classes_arr == labels[i])[0][0])
        else:
            true_row[i] = k + unknown_classes.index(int(labels[i]))

    if use_kplus1_effective:
        # Direct: 0 = unknown, 1..k = known
        pred_col_raw = np.clip(preds.copy(), 0, n_pred - 1)
    else:
        # Derive unknown from score threshold; known preds are shifted to 1..k
        pred_col_raw = np.where(scores > 0.5, 0, preds + 1)
        pred_col_raw = np.clip(pred_col_raw, 0, n_pred - 1)

    # Map model-space (0=unknown, 1..k=known) to matrix columns (known first, then unknown)
    pred_col = np.where(pred_col_raw == 0, k, pred_col_raw - 1)

    confusion = np.zeros((n_true, n_pred), dtype=np.int64)
    for t, p in zip(true_row, pred_col):
        confusion[t, int(p)] += 1
    return confusion, row_labels, col_labels


def evaluate_centralized_osr(model, test_loader, known_classes, has_negatives, device, num_total_classes=None, use_kplus1=True, integration_mode=None, train_loader=None):
    """
    Returns: dict with known_accuracy, unknown_accuracy, auroc, oscr, score_type,
             unknown_accuracy_bls, unknown_accuracy_evt (when train_loader provided),
             confusion_matrix, confusion_matrix_row_labels, confusion_matrix_col_labels.
    - unknown_accuracy: from model head (k+1/kk) or threshold 0.5 (k/contrastive).
    - BLS and EVT: computed for all integration types when train_loader is provided.
    use_kplus1: backward-compat switch used when integration_mode is not provided.
    integration_mode: one of kplus1 | k | kk | contrastive. If None, derived from use_kplus1.
    train_loader: optional; when provided, BLS and EVT unknown accuracies are computed (all types).
    """
    if integration_mode is None:
        integration_mode = "kplus1" if use_kplus1 else "k"
    use_kplus1_effective = has_negatives and (integration_mode in {"kplus1", "kk"})
    scores, labels, preds, probs, knownness, raw_max_logits = _get_unknownness_scores(
        model, test_loader, known_classes, use_kplus1_effective, device, integration_mode=integration_mode
    )
    metrics = compute_osr_metrics(scores, labels, preds, known_classes, use_kplus1_effective, knownness_scores=knownness)

    confusion, row_labels, col_labels = _build_confusion_matrix_rectangular(
        labels, preds, scores, known_classes, use_kplus1_effective, num_total_classes
    )

    known_set = set(int(c) for c in known_classes)
    known_classes_arr = np.array(known_classes)
    known_mask = np.array([l in known_set for l in labels])
    unknown_mask = ~known_mask
    n_known, n_unknown = int(known_mask.sum()), int(unknown_mask.sum())
    if n_known > 0 and n_unknown > 0:
        pred_k = probs[known_mask]
        pred_u = probs[unknown_mask]
        if use_kplus1_effective:
            # k+1 model: labels in OSCR space are 1..k
            labels_oscr = np.array([int(np.where(known_classes_arr == l)[0][0]) for l in labels[known_mask]]) + 1
            oscr = float(compute_oscr(pred_k, pred_u, labels_oscr, use_unknown_logit=True))
            score_type = "kk_margin" if integration_mode == "kk" else "unknown_logit"
        else:
            # k-class model: labels are 0..k-1
            labels_oscr = np.array([int(np.where(known_classes_arr == l)[0][0]) for l in labels[known_mask]])
            oscr = float(compute_oscr(pred_k, pred_u, labels_oscr, use_unknown_logit=False))
            score_type = "contrastive_1_minus_max" if integration_mode == "contrastive" else "1_minus_max"
    else:
        oscr = 0.0
        if use_kplus1_effective:
            score_type = "kk_margin" if integration_mode == "kk" else "unknown_logit"
        else:
            score_type = "contrastive_1_minus_max" if integration_mode == "contrastive" else "1_minus_max"

    # BLS and EVT unknown accuracy (all integration types when train_loader provided)
    unknown_accuracy_bls = None
    unknown_accuracy_evt = None
    if train_loader is not None:
        bls_threshold = _compute_bls_threshold(model, train_loader, device)
        evt_threshold = _compute_evt_threshold(model, train_loader, device)
        if bls_threshold is not None:
            unknown_accuracy_bls = float(compute_unknown_accuracy(
                labels, preds, scores, unknown_mask, use_kplus1_effective,
                raw_max_logits=raw_max_logits, threshold_max_logit=bls_threshold,
            ))
        if evt_threshold is not None:
            unknown_accuracy_evt = float(compute_unknown_accuracy(
                labels, preds, scores, unknown_mask, use_kplus1_effective,
                raw_max_logits=raw_max_logits, threshold_max_logit=evt_threshold,
            ))

    out = {
        "known_accuracy": metrics["known_accuracy"],
        "unknown_accuracy": metrics["unknown_accuracy"],
        "auroc": metrics["auroc"],
        "fpr95": metrics["fpr95"],
        "aupr_in": metrics["aupr_in"],
        "aupr_out": metrics["aupr_out"],
        "oscr": oscr,
        "score_type": score_type,
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_row_labels": row_labels,
        "confusion_matrix_col_labels": col_labels,
    }
    if unknown_accuracy_bls is not None:
        out["unknown_accuracy_bls"] = unknown_accuracy_bls
    if unknown_accuracy_evt is not None:
        out["unknown_accuracy_evt"] = unknown_accuracy_evt
    return out
