"""
OSR evaluation metrics.
- cs_accuracy: closed-set (multiclass) accuracy on true-known test samples.
- os_accuracy: balanced binary accuracy — mean of (known acceptance rate, unknown rejection rate);
  invariant to known vs unknown test counts (same pred rule as before).
- unknown_accuracy: % of true-unknown samples correctly rejected (unknown-only subset).
- BLS/EVT: os_accuracy_* (balanced, same rule) and unknown_accuracy_* (unknown-only) with thresholds on
  max **known** logits (MLS): k+1 uses logits[:, 1:], kk uses positive heads only; k-class uses all logits.
  (Using max over all logits for k+1 was incorrect vs argmax-to-unknown and misaligned BLS per-class masks.)
- AUROC: knownness scores. Centralized eval also saves pairwise_auroc:
  rows = test classes, columns = trained known classes, values = pairwise separability AUROC.
"""
import numpy as np
import torch
import torch.nn.functional as F

from methods.posthoc import (
    fit_mds_stats,
    logit_class_score_matrices,
    logit_knownness_scores,
    mds_class_score_matrix,
    mds_knownness_from_features,
)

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


def compute_known_accuracy(labels, known_class_scores, known_classes, use_kplus1_effective):
    """Known-class accuracy (0-100): % of known samples correctly classified."""
    known_class_scores = np.asarray(known_class_scores, dtype=np.float64)
    known_classes_arr = np.array(known_classes)
    known_mask = np.array([l in set(int(c) for c in known_classes) for l in labels], dtype=bool)
    total_known = int(known_mask.sum())
    if total_known == 0:
        return 0.0
    if known_class_scores.ndim != 2 or known_class_scores.shape[0] != len(labels):
        return 0.0
    known_pred = np.argmax(known_class_scores[known_mask], axis=1)
    if use_kplus1_effective:
        # k+1 model: known classes are 1..k, unknown head (0) is excluded for CSA.
        known_pred = known_pred + 1
        known_labels_remapped = np.array(
            [np.where(known_classes_arr == l)[0][0] + 1 for l in labels[known_mask]]
        )
    else:
        # k-class model: known classes are 0..k-1
        known_labels_remapped = np.array(
            [np.where(known_classes_arr == l)[0][0] for l in labels[known_mask]]
        )
    correct_known = (known_pred == known_labels_remapped).sum()
    return 100.0 * correct_known / total_known


def _pred_unknown_binary(preds, scores, use_kplus1_effective, raw_max_logits=None, threshold_max_logit=None):
    """Predicted label is unknown (True) vs known (False), same rule as binary open-set accuracy."""
    if threshold_max_logit is not None and raw_max_logits is not None:
        return (raw_max_logits < threshold_max_logit).astype(bool)
    if use_kplus1_effective:
        return (preds == 0)
    return (scores > 0.5)


def compute_unknown_sample_accuracy(preds, scores, unknown_mask, use_kplus1_effective,
                                    raw_max_logits=None, threshold_max_logit=None):
    """
    Unknown-only accuracy (0-100): among true-unknown test samples,
    fraction correctly rejected as unknown (k+1/kk: pred 0; k-class: score > 0.5; optional BLS/EVT threshold).
    """
    total_unknown = int(unknown_mask.sum())
    if total_unknown == 0:
        return 0.0
    if threshold_max_logit is not None and raw_max_logits is not None:
        correct_reject = (raw_max_logits[unknown_mask] < threshold_max_logit).sum()
    elif use_kplus1_effective:
        correct_reject = (preds[unknown_mask] == 0).sum()
    else:
        correct_reject = (scores[unknown_mask] > 0.5).sum()
    return 100.0 * correct_reject / total_unknown


def compute_binary_open_accuracy(known_mask, preds, scores, use_kplus1_effective,
                                   raw_max_logits=None, threshold_max_logit=None):
    """
    Balanced binary accuracy (0-100): average of
    (fraction of true-known samples predicted as known, fraction of true-unknown predicted as unknown).
    Same unknown-prediction rule as open-set rejection
    (k+1/kk: argmax class 0; k-class: min-max unknownness score > 0.5; optional BLS/EVT on MLS).
    If only one of known / unknown is present in the set, returns that side's rate only.
    """
    known_mask = np.asarray(known_mask, dtype=bool)
    n = int(len(known_mask))
    if n == 0:
        return 0.0
    pred_unknown = _pred_unknown_binary(
        preds, scores, use_kplus1_effective,
        raw_max_logits=raw_max_logits, threshold_max_logit=threshold_max_logit,
    )
    pred_unknown = np.asarray(pred_unknown, dtype=bool)
    n_k = int(known_mask.sum())
    n_u = int(n - n_k)
    if n_k > 0 and n_u > 0:
        acc_known = float(np.mean(~pred_unknown[known_mask]))
        acc_unknown = float(np.mean(pred_unknown[~known_mask]))
        return 100.0 * 0.5 * (acc_known + acc_unknown)
    if n_k > 0:
        return 100.0 * float(np.mean(~pred_unknown[known_mask]))
    return 100.0 * float(np.mean(pred_unknown[~known_mask]))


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


def compute_osr_metrics(
    scores,
    labels,
    preds,
    known_classes,
    use_kplus1_effective,
    known_class_scores=None,
    knownness_scores=None,
):
    """
    Compute OSR metrics.
    Returns cs_accuracy, os_accuracy (balanced binary), unknown_accuracy (unknown-only), auroc, fpr95, aupr_*.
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

    cs_accuracy = compute_known_accuracy(labels, known_class_scores, known_classes, use_kplus1_effective)
    os_accuracy = compute_binary_open_accuracy(known_mask, preds, scores, use_kplus1_effective)
    unknown_accuracy = compute_unknown_sample_accuracy(
        preds, scores, unknown_mask, use_kplus1_effective,
    )
    auroc = compute_auroc_osr(auroc_known, auroc_unknown)
    fpr95 = compute_fpr95_osr(auroc_known, auroc_unknown)
    aupr_in, aupr_out = compute_aupr_osr(auroc_known, auroc_unknown)

    return {
        "cs_accuracy": float(cs_accuracy),
        "os_accuracy": float(os_accuracy),
        "unknown_accuracy": float(unknown_accuracy),
        "auroc": float(auroc),
        "fpr95": float(fpr95),
        "aupr_in": float(aupr_in),
        "aupr_out": float(aupr_out),
    }


def compute_pairwise_class_auroc(labels, known_classes, known_class_scores, num_total_classes=None):
    """
    Pairwise class separability matrix.
    Columns are trained known classes. Rows are test classes. Cell(row=t, col=k)
    is AUROC between true class k samples and true class t samples using class-k scores.
    Same-class cells are undefined and stored as None.
    """
    labels = np.asarray(labels)
    known_classes = [int(c) for c in known_classes]
    known_class_scores = np.asarray(known_class_scores, dtype=np.float64)
    if known_class_scores.ndim != 2 or known_class_scores.shape[1] != len(known_classes):
        return {"train_classes": known_classes, "test_classes": [], "matrix": []}
    if num_total_classes is not None:
        test_classes = list(range(int(num_total_classes)))
    else:
        test_classes = sorted(set(int(l) for l in labels))

    matrix = []
    for test_cls in test_classes:
        row = []
        test_mask = labels == int(test_cls)
        for col_idx, train_cls in enumerate(known_classes):
            train_mask = labels == int(train_cls)
            if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0 or int(train_cls) == int(test_cls):
                row.append(None)
                continue
            train_scores = known_class_scores[train_mask, col_idx]
            test_scores = known_class_scores[test_mask, col_idx]
            row.append(float(compute_auroc_osr(train_scores, test_scores)))
        matrix.append(row)
    return {
        "train_classes": known_classes,
        "test_classes": [int(c) for c in test_classes],
        "matrix": matrix,
    }


def compute_train_all_vs_test_auroc(labels, known_classes, sample_scores, num_total_classes=None, train_label="all"):
    """
    One-vs-rest AUROC using all known-train samples pooled together versus each test class.

    Returns the same payload shape as pairwise AUROC, but with a single train column labeled
    by `train_label` (default: "all").
    """
    labels = np.asarray(labels)
    known_classes = [int(c) for c in known_classes]
    sample_scores = np.asarray(sample_scores, dtype=np.float64)
    if sample_scores.ndim != 1 or sample_scores.shape[0] != labels.shape[0]:
        return {"train_classes": [train_label], "test_classes": [], "matrix": []}

    known_set = set(known_classes)
    known_mask = np.array([int(l) in known_set for l in labels], dtype=bool)
    if int(known_mask.sum()) == 0:
        return {"train_classes": [train_label], "test_classes": [], "matrix": []}

    if num_total_classes is not None:
        test_classes = list(range(int(num_total_classes)))
    else:
        test_classes = sorted(set(int(l) for l in labels))

    known_scores = sample_scores[known_mask]
    matrix = []
    for test_cls in test_classes:
        test_mask = labels == int(test_cls)
        if int(test_mask.sum()) == 0:
            matrix.append([None])
            continue
        test_scores = sample_scores[test_mask]
        matrix.append([float(compute_auroc_osr(known_scores, test_scores))])
    return {
        "train_classes": [train_label],
        "test_classes": [int(c) for c in test_classes],
        "matrix": matrix,
    }


def compute_binary_open_accuracy_from_pred_unknown(known_mask, pred_unknown):
    """
    Balanced binary OS accuracy (0-100) from a boolean 'predict unknown' vector (same semantics as
    compute_binary_open_accuracy when pred_unknown is derived from preds/scores/thresholds).
    """
    known_mask = np.asarray(known_mask, dtype=bool)
    pred_unknown = np.asarray(pred_unknown, dtype=bool)
    n_k = int(known_mask.sum())
    n_u = int((~known_mask).sum())
    if n_k == 0 and n_u == 0:
        return 0.0
    if n_k > 0 and n_u > 0:
        acc_known = float(np.mean(~pred_unknown[known_mask]))
        acc_unknown = float(np.mean(pred_unknown[~known_mask]))
        return 100.0 * 0.5 * (acc_known + acc_unknown)
    if n_k > 0:
        return 100.0 * float(np.mean(~pred_unknown[known_mask]))
    return 100.0 * float(np.mean(pred_unknown[~known_mask]))


def compute_unknown_sample_accuracy_from_pred_unknown(unknown_mask, pred_unknown):
    """Unknown-only accuracy (0-100): fraction of true-unknown samples where pred_unknown is True."""
    unknown_mask = np.asarray(unknown_mask, dtype=bool)
    pred_unknown = np.asarray(pred_unknown, dtype=bool)
    if int(unknown_mask.sum()) == 0:
        return 0.0
    return 100.0 * float(np.mean(pred_unknown[unknown_mask]))


# Keys optionally added by evaluate_centralized_osr for JSON / downstream consumers.
EVAL_EXTENDED_METRIC_KEYS = (
    "os_accuracy_bls",
    "os_accuracy_evt",
    "unknown_accuracy_bls",
    "unknown_accuracy_evt",
    "os_accuracy_kplus1_head",
    "unknown_accuracy_kplus1_head",
    "pairwise_auroc_train_all",
    "pairwise_auroc_posthoc_train_all",
)


def copy_extended_eval_metrics_to_results_out(results, results_out):
    """Copy optional calibrated / k+1-head fields from evaluate_centralized_osr into a result JSON dict."""
    for k in EVAL_EXTENDED_METRIC_KEYS:
        if k in results:
            results_out[k] = results[k]
    if "posthoc_metrics" in results:
        results_out["posthoc_metrics"] = results["posthoc_metrics"]
    if "pairwise_auroc_posthoc" in results:
        results_out["pairwise_auroc_posthoc"] = results["pairwise_auroc_posthoc"]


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


def _integration_mode_for_bls_evt(integration_mode):
    """Map method names to BLS/EVT branch (k+1 / kk / k-class)."""
    if integration_mode == "kplus1":
        return "kplus1"
    if integration_mode == "kk":
        return "kk"
    return "k"


def _get_train_logits(model, train_loader, device, integration_mode="k", known_k=None):
    """
    Run model on train_loader (known classes only, labels 0..k-1).
    Returns (labels, preds, max_logits_for_threshold) used for BLS/EVT:
      - k+1: max over known logits only (columns 1..k); preds = argmax over full k+1 logits.
      - kk: max over positive heads; preds = argmax over positive logits only.
      - k: max over all logits; preds = argmax over all logits.
    """
    model.eval()
    labels_list, preds_list, max_logits_list = [], [], []
    im = _integration_mode_for_bls_evt(integration_mode)
    with torch.no_grad():
        for batch in train_loader:
            if (
                isinstance(batch, (tuple, list))
                and len(batch) >= 3
                and torch.is_tensor(batch[0])
                and torch.is_tensor(batch[1])
                and batch[0].dim() == batch[1].dim()
                and batch[0].dim() >= 3
            ):
                X, y = batch[0], batch[2]
            else:
                X, y = batch[0], batch[1]
            X = X.to(device)
            out = _unwrap_logits(model(X))
            logits = out.cpu().numpy()
            if im == "kk":
                k = int(known_k) if known_k is not None else logits.shape[1] // 2
                pos = logits[:, :k]
                pred = np.argmax(pos, axis=1)
                max_logits = np.max(pos, axis=1)
            elif im == "kplus1":
                pred = np.argmax(logits, axis=1)
                max_logits = np.max(logits[:, 1:], axis=1)
            else:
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


def _compute_bls_threshold(model, train_loader, device, integration_mode="k", known_k=None):
    """
    Boundary Logit Score: per class, minimum max known-logit among correctly classified samples;
    global threshold = min over classes. Reject when MLS < this threshold.
    For k+1, correct class c uses pred == c+1 (dataset labels remain 0..k-1).
    Returns float or None if not enough data.
    """
    im = _integration_mode_for_bls_evt(integration_mode)
    labels, preds, raw_max_logits = _get_train_logits(model, train_loader, device, im, known_k)
    if len(labels) == 0:
        return None
    k = int(labels.max()) + 1
    per_class_mins = []
    for c in range(k):
        if im == "kplus1":
            correct = (labels == c) & (preds == c + 1)
        else:
            correct = (labels == c) & (preds == c)
        if correct.sum() == 0:
            continue
        per_class_mins.append(np.min(raw_max_logits[correct]))
    if not per_class_mins:
        return None
    return float(np.min(per_class_mins))


def _compute_evt_threshold(model, train_loader, device, tail_percentile=0.01, integration_mode="k", known_k=None):
    """
    EVT: fit Weibull to MLS (same definition as BLS) on training data; threshold = ppf(tail_percentile).
    Reject when MLS < this threshold. Requires scipy. Returns float or None.
    """
    if not _HAS_SCIPY:
        return None
    im = _integration_mode_for_bls_evt(integration_mode)
    _, _, raw_max_logits = _get_train_logits(model, train_loader, device, im, known_k)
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


def _get_unknownness_scores(
    model,
    test_loader,
    known_classes,
    use_kplus1_effective,
    device,
    integration_mode="kplus1",
    kplus1_auroc_eval="mls",
    train_loader=None,
):
    """
    Return (scores, labels, preds, probs, knownness).
    - knownness: used for AUROC only (higher = more known).
      - k+1 (effective):
        - mls: knownness = max known-class logit (logits[:, 1:]).
        - unknown_head: knownness = 1 - P(unknown) = 1 - probs[:, 0].
      - kk: knownness = max(pos_logits) - max(neg_logits).
      - k-class or k-heads-with-negatives: knownness = max(logits) (raw).
    - scores: for binary k-class rejection (scores > 0.5) and confusion matrix:
      - k+1 (effective): use preds (class 0); scores min-max from raw unknown logit.
      - kk: raw unknownness = max(neg_logits) - max(pos_logits), then min-max normalized.
      - k-class: raw unknownness = -max(logits), then min-max normalized.
    """
    model.eval()
    logits_list, labels_list, preds_list, probs_list = [], [], [], []
    known_class_score_list = []
    raw_unknownness_list = []
    raw_max_logits_list = []
    raw_max_known_logits_list = []
    posthoc_logits_list = []
    feature_list = []
    mds_stats = None
    if train_loader is not None:
        mds_stats = fit_mds_stats(
            model,
            train_loader,
            device,
            known_count=len(known_classes),
        )
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            features = None
            if mds_stats is not None and hasattr(model, "produce_feature"):
                features = model.produce_feature(X)
            out = _unwrap_logits(model(X))
            logits = out.cpu().numpy()
            posthoc_logits_list.append(logits)
            if features is not None:
                feature_list.append(features.detach().cpu().numpy())
            raw_max_logits_list.append(np.max(logits, axis=1))
            if integration_mode == "kk":
                k = len(known_classes)
                pos_logits = logits[:, :k]
                known_class_score_list.append(pos_logits)
                raw_max_known_logits_list.append(np.max(pos_logits, axis=1))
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
                # Knownness for AUROC:
                # - k+1 (effective): selected via kplus1_auroc_eval.
                # - else: max logit over all heads.
                if use_kplus1_effective:
                    known_logits = logits[:, 1:1 + len(known_classes)]
                    known_class_score_list.append(known_logits)
                    raw_max_known_logits_list.append(np.max(known_logits, axis=1))
                    if kplus1_auroc_eval == "unknown_head":
                        knownness_scores = 1.0 - probs[:, 0]
                    else:
                        # MLS on known heads only (exclude unknown head at index 0).
                        knownness_scores = np.max(known_logits, axis=1)
                    raw_unk = logits[:, 0]  # raw unknown logit (higher = more unknown)
                else:
                    known_logits = logits[:, :len(known_classes)]
                    known_class_score_list.append(known_logits)
                    raw_max_known_logits_list.append(np.max(known_logits, axis=1))
                    knownness_scores = np.max(known_logits, axis=1)
                    raw_unk = -np.max(known_logits, axis=1)  # k-class: higher = more unknown
            logits_list.append(knownness_scores)
            raw_unknownness_list.append(raw_unk)
            labels_list.append(y.numpy() if hasattr(y, 'numpy') else np.array(y))
            preds_list.append(pred)
            probs_list.append(probs)
    model.train()
    knownness = np.concatenate(logits_list, axis=0)
    posthoc_logits = np.concatenate(posthoc_logits_list, axis=0)
    raw_unknownness = np.concatenate(raw_unknownness_list, axis=0)
    raw_max_logits = np.concatenate(raw_max_logits_list, axis=0)
    raw_max_known_logits = np.concatenate(raw_max_known_logits_list, axis=0)
    known_class_scores = np.concatenate(known_class_score_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    preds = np.concatenate(preds_list, axis=0)
    probs = np.concatenate(probs_list, axis=0)
    posthoc_knownness = logit_knownness_scores(
        posthoc_logits,
        known_count=len(known_classes),
        integration_mode=integration_mode,
        use_kplus1_effective=use_kplus1_effective,
    )
    posthoc_class_scores = logit_class_score_matrices(
        posthoc_logits,
        known_count=len(known_classes),
        integration_mode=integration_mode,
        use_kplus1_effective=use_kplus1_effective,
    )
    if mds_stats is not None and feature_list:
        test_features = np.concatenate(feature_list, axis=0)
        posthoc_knownness["mds"] = mds_knownness_from_features(test_features, mds_stats)
        posthoc_class_scores["mds"] = mds_class_score_matrix(test_features, mds_stats)
    # Min-max normalize unknownness for threshold 0.5 (k-class binary prediction and confusion matrix)
    scores = _min_max_normalize(raw_unknownness)
    return scores, labels, preds, probs, knownness, raw_max_logits, raw_max_known_logits, known_class_scores, posthoc_knownness, posthoc_class_scores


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


def evaluate_centralized_osr(
    model,
    test_loader,
    known_classes,
    has_negatives,
    device,
    num_total_classes=None,
    use_kplus1=True,
    integration_mode=None,
    train_loader=None,
    kplus1_auroc_eval="mls",
    compute_mds=True,
):
    """
    Returns: dict with cs_accuracy, os_accuracy, unknown_accuracy (unknown-only), auroc, oscr, score_type,
             os_accuracy_bls, os_accuracy_evt, unknown_accuracy_bls, unknown_accuracy_evt (when train_loader),
             confusion_matrix, confusion_matrix_row_labels, confusion_matrix_col_labels.
    - os_accuracy: balanced binary OS accuracy (known acceptance ∪ unknown rejection, equal weight).
    - unknown_accuracy: rejection rate on **true-unknown** samples only.
    - os_accuracy_bls / os_accuracy_evt: same balanced rule with BLS/EVT thresholds on MLS (see module docstring).
    - unknown_accuracy_bls / _evt: unknown-only metric with those thresholds.
    - kplus1_auroc_eval: AUROC knownness source for k+1 mode:
      - "mls": max known-class logit (default).
      - "unknown_head": 1 - P(unknown).
    use_kplus1: backward-compat switch used when integration_mode is not provided.
    integration_mode: one of kplus1 | k | kk | none. If None, derived from use_kplus1.
    train_loader: optional; when provided, BLS/EVT and MDS post-hoc statistics are computed.
    compute_mds: set False for frequent validation passes to avoid repeated feature-stat fitting.
    """
    if integration_mode is None:
        integration_mode = "kplus1" if use_kplus1 else "k"
    use_kplus1_effective = has_negatives and (integration_mode in {"kplus1", "kk"})
    scores, labels, preds, probs, knownness, raw_max_logits, raw_max_known_logits, known_class_scores, posthoc_knownness, posthoc_class_scores = _get_unknownness_scores(
        model,
        test_loader,
        known_classes,
        use_kplus1_effective,
        device,
        integration_mode=integration_mode,
        kplus1_auroc_eval=kplus1_auroc_eval,
        train_loader=train_loader if compute_mds else None,
    )
    metrics = compute_osr_metrics(
        scores,
        labels,
        preds,
        known_classes,
        use_kplus1_effective,
        known_class_scores=known_class_scores,
        knownness_scores=knownness,
    )

    confusion, row_labels, col_labels = _build_confusion_matrix_rectangular(
        labels, preds, scores, known_classes, use_kplus1_effective, num_total_classes
    )

    known_set = set(int(c) for c in known_classes)
    known_classes_arr = np.array(known_classes)
    known_mask = np.array([l in known_set for l in labels])
    unknown_mask = ~known_mask
    posthoc_metrics = {}
    pairwise_auroc_posthoc = {}
    pairwise_auroc_posthoc_train_all = {}
    pairwise_auroc_train_all = compute_train_all_vs_test_auroc(
        labels=labels,
        known_classes=known_classes,
        sample_scores=knownness,
        num_total_classes=num_total_classes,
    )
    for score_name in ("mls", "msp", "energy", "mds"):
        score_values = posthoc_knownness.get(score_name)
        if score_values is None:
            continue
        score_values = np.asarray(score_values, dtype=np.float64)
        if score_values.shape[0] != labels.shape[0]:
            continue
        ph_known = score_values[known_mask].tolist()
        ph_unknown = score_values[unknown_mask].tolist()
        posthoc_metrics[score_name] = {
            "auroc": float(compute_auroc_osr(ph_known, ph_unknown)),
            "fpr95": float(compute_fpr95_osr(ph_known, ph_unknown)),
        }
        ph_aupr_in, ph_aupr_out = compute_aupr_osr(ph_known, ph_unknown)
        posthoc_metrics[score_name]["aupr_in"] = float(ph_aupr_in)
        posthoc_metrics[score_name]["aupr_out"] = float(ph_aupr_out)
        class_scores = posthoc_class_scores.get(score_name)
        if class_scores is not None:
            pairwise_auroc_posthoc[score_name] = compute_pairwise_class_auroc(
                labels=labels,
                known_classes=known_classes,
                known_class_scores=class_scores,
                num_total_classes=num_total_classes,
            )
        pairwise_auroc_posthoc_train_all[score_name] = compute_train_all_vs_test_auroc(
            labels=labels,
            known_classes=known_classes,
            sample_scores=score_values,
            num_total_classes=num_total_classes,
        )
    n_known, n_unknown = int(known_mask.sum()), int(unknown_mask.sum())
    if n_known > 0 and n_unknown > 0:
        pred_k = probs[known_mask]
        pred_u = probs[unknown_mask]
        if use_kplus1_effective:
            # k+1 model: labels in OSCR space are 1..k
            labels_oscr = np.array([int(np.where(known_classes_arr == l)[0][0]) for l in labels[known_mask]]) + 1
            oscr = float(compute_oscr(pred_k, pred_u, labels_oscr, use_unknown_logit=True))
            if integration_mode == "kk":
                score_type = "kk_margin"
            else:
                score_type = "kplus1_mls" if kplus1_auroc_eval == "mls" else "unknown_logit"
        else:
            # k-class model: labels are 0..k-1
            labels_oscr = np.array([int(np.where(known_classes_arr == l)[0][0]) for l in labels[known_mask]])
            oscr = float(compute_oscr(pred_k, pred_u, labels_oscr, use_unknown_logit=False))
            score_type = "1_minus_max"
    else:
        oscr = 0.0
        if use_kplus1_effective:
            if integration_mode == "kk":
                score_type = "kk_margin"
            else:
                score_type = "kplus1_mls" if kplus1_auroc_eval == "mls" else "unknown_logit"
        else:
            score_type = "1_minus_max"

    # BLS and EVT: balanced binary OS + unknown-only rejection
    os_accuracy_bls = os_accuracy_evt = None
    unknown_accuracy_bls = unknown_accuracy_evt = None
    if train_loader is not None:
        known_k = len(known_classes)
        bls_threshold = _compute_bls_threshold(
            model, train_loader, device, integration_mode=integration_mode, known_k=known_k,
        )
        evt_threshold = _compute_evt_threshold(
            model, train_loader, device, integration_mode=integration_mode, known_k=known_k,
        )
        if bls_threshold is not None:
            os_accuracy_bls = float(compute_binary_open_accuracy(
                known_mask, preds, scores, use_kplus1_effective,
                raw_max_logits=raw_max_known_logits, threshold_max_logit=bls_threshold,
            ))
            unknown_accuracy_bls = float(compute_unknown_sample_accuracy(
                preds, scores, unknown_mask, use_kplus1_effective,
                raw_max_logits=raw_max_known_logits, threshold_max_logit=bls_threshold,
            ))
        if evt_threshold is not None:
            os_accuracy_evt = float(compute_binary_open_accuracy(
                known_mask, preds, scores, use_kplus1_effective,
                raw_max_logits=raw_max_known_logits, threshold_max_logit=evt_threshold,
            ))
            unknown_accuracy_evt = float(compute_unknown_sample_accuracy(
                preds, scores, unknown_mask, use_kplus1_effective,
                raw_max_logits=raw_max_known_logits, threshold_max_logit=evt_threshold,
            ))

    # k+1 softmax unknown head: P(unknown) > 0.5 (only when output is a single k+1 softmax)
    os_accuracy_kplus1_head = unknown_accuracy_kplus1_head = None
    if (
        has_negatives
        and integration_mode == "kplus1"
        and use_kplus1_effective
        and probs.ndim == 2
        and probs.shape[1] == len(known_classes) + 1
    ):
        pred_unk_kh = probs[:, 0] > 0.5
        os_accuracy_kplus1_head = float(compute_binary_open_accuracy_from_pred_unknown(known_mask, pred_unk_kh))
        unknown_accuracy_kplus1_head = float(compute_unknown_sample_accuracy_from_pred_unknown(
            unknown_mask, pred_unk_kh,
        ))

    out = {
        "cs_accuracy": metrics["cs_accuracy"],
        "os_accuracy": metrics["os_accuracy"],
        "unknown_accuracy": metrics["unknown_accuracy"],
        "auroc": metrics["auroc"],
        "fpr95": metrics["fpr95"],
        "aupr_in": metrics["aupr_in"],
        "aupr_out": metrics["aupr_out"],
        "oscr": oscr,
        "score_type": score_type,
        "posthoc_metrics": posthoc_metrics,
        "pairwise_auroc_posthoc": pairwise_auroc_posthoc,
        "pairwise_auroc_train_all": pairwise_auroc_train_all,
        "pairwise_auroc_posthoc_train_all": pairwise_auroc_posthoc_train_all,
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_row_labels": row_labels,
        "confusion_matrix_col_labels": col_labels,
        "pairwise_auroc": compute_pairwise_class_auroc(
            labels=labels,
            known_classes=known_classes,
            known_class_scores=known_class_scores,
            num_total_classes=num_total_classes,
        ),
    }
    if os_accuracy_bls is not None:
        out["os_accuracy_bls"] = os_accuracy_bls
    if os_accuracy_evt is not None:
        out["os_accuracy_evt"] = os_accuracy_evt
    if unknown_accuracy_bls is not None:
        out["unknown_accuracy_bls"] = unknown_accuracy_bls
    if unknown_accuracy_evt is not None:
        out["unknown_accuracy_evt"] = unknown_accuracy_evt
    if os_accuracy_kplus1_head is not None:
        out["os_accuracy_kplus1_head"] = os_accuracy_kplus1_head
        out["unknown_accuracy_kplus1_head"] = unknown_accuracy_kplus1_head
    return out
