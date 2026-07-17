"""
Post-hoc knownness scores for OSR evaluation.

All score functions return knownness scores where larger means more likely known.
"""
import numpy as np
import torch
import torch.nn.functional as F


POSTHOC_SCORE_NAMES = ("mls", "msp", "energy", "mds")


def known_logits_from_output(logits, known_count, integration_mode="k", use_kplus1_effective=False):
    """Return logits corresponding to known classes only."""
    logits = np.asarray(logits)
    k = int(known_count)
    if integration_mode == "kk":
        return logits[:, :k]
    if use_kplus1_effective:
        return logits[:, 1:1 + k]
    return logits[:, :k]


def logit_knownness_scores(logits, known_count, integration_mode="k", use_kplus1_effective=False, temperature=1.0):
    """
    Compute MLS, MSP, and Energy knownness from model logits.

    - mls: max known-class logit.
    - msp: max softmax probability assigned to a known class.
      For k+1, softmax is over the full output and then known heads are selected.
    - energy: T * logsumexp(known_logits / T), the negative free energy.
    """
    logits = np.asarray(logits, dtype=np.float64)
    k = int(known_count)
    known_logits = known_logits_from_output(
        logits,
        k,
        integration_mode=integration_mode,
        use_kplus1_effective=use_kplus1_effective,
    )
    temp = float(temperature)
    if temp <= 0:
        temp = 1.0

    mls = np.max(known_logits, axis=1)
    energy = temp * _logsumexp(known_logits / temp, axis=1)

    if integration_mode == "kk":
        probs_known = _softmax(known_logits, axis=1)
    elif use_kplus1_effective:
        probs_full = _softmax(logits, axis=1)
        probs_known = probs_full[:, 1:1 + k]
    else:
        probs_known = _softmax(known_logits, axis=1)
    msp = np.max(probs_known, axis=1)

    return {
        "mls": mls.astype(np.float64, copy=False),
        "msp": msp.astype(np.float64, copy=False),
        "energy": energy.astype(np.float64, copy=False),
    }


def logit_class_score_matrices(logits, known_count, integration_mode="k", use_kplus1_effective=False, temperature=1.0):
    """
    Class-column score matrices for pairwise AUROC.

    mls and msp are class-specific. Energy is a global knownness score, repeated
    across class columns so the positive class is still selected by the pairwise
    AUROC routine.
    """
    logits = np.asarray(logits, dtype=np.float64)
    k = int(known_count)
    known_logits = known_logits_from_output(
        logits,
        k,
        integration_mode=integration_mode,
        use_kplus1_effective=use_kplus1_effective,
    )
    temp = float(temperature)
    if temp <= 0:
        temp = 1.0

    if integration_mode == "kk":
        probs_known = _softmax(known_logits, axis=1)
    elif use_kplus1_effective:
        probs_known = _softmax(logits, axis=1)[:, 1:1 + k]
    else:
        probs_known = _softmax(known_logits, axis=1)

    energy = temp * _logsumexp(known_logits / temp, axis=1)
    return {
        "mls": known_logits.astype(np.float64, copy=False),
        "msp": probs_known.astype(np.float64, copy=False),
        "energy": np.repeat(energy[:, None], k, axis=1),
    }


def fit_mds_stats(model, train_loader, device, known_count, eps=1e-5):
    """
    Fit class means and a shared precision matrix from penultimate train features.

    Train features are kept only while this function runs; returned stats are small
    arrays used to score the test set.
    """
    if not hasattr(model, "produce_feature"):
        return None
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for batch in train_loader:
            x, y = _batch_xy(batch)
            x = x.to(device)
            feat = model.produce_feature(x)
            feats.append(feat.detach().cpu().numpy())
            labels.append(y.detach().cpu().numpy() if torch.is_tensor(y) else np.asarray(y))
    if not feats:
        return None
    features = np.concatenate(feats, axis=0).astype(np.float64, copy=False)
    labels = np.concatenate(labels, axis=0).astype(np.int64, copy=False)
    k = int(known_count)
    if features.ndim != 2 or features.shape[0] <= k:
        return None

    means = []
    centered_parts = []
    for c in range(k):
        mask = labels == c
        if not np.any(mask):
            return None
        cls_feat = features[mask]
        mu = np.mean(cls_feat, axis=0)
        means.append(mu)
        centered_parts.append(cls_feat - mu)
    means = np.stack(means, axis=0)
    centered = np.concatenate(centered_parts, axis=0)
    denom = max(1, centered.shape[0] - k)
    cov = (centered.T @ centered) / float(denom)
    cov = cov + (float(eps) * np.eye(cov.shape[0], dtype=np.float64))
    try:
        precision = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        return None
    return {"means": means, "precision": precision}


def mds_knownness_from_features(features, stats):
    """Return negative nearest-class Mahalanobis distance."""
    if not stats:
        return None
    x = np.asarray(features, dtype=np.float64)
    means = np.asarray(stats["means"], dtype=np.float64)
    precision = np.asarray(stats["precision"], dtype=np.float64)
    diffs = x[:, None, :] - means[None, :, :]
    dists = np.einsum("nkd,df,nkf->nk", diffs, precision, diffs, optimize=True)
    return -np.min(dists, axis=1)


def mds_class_score_matrix(features, stats):
    """Return class-specific negative Mahalanobis distances."""
    if not stats:
        return None
    x = np.asarray(features, dtype=np.float64)
    means = np.asarray(stats["means"], dtype=np.float64)
    precision = np.asarray(stats["precision"], dtype=np.float64)
    diffs = x[:, None, :] - means[None, :, :]
    dists = np.einsum("nkd,df,nkf->nk", diffs, precision, diffs, optimize=True)
    return -dists


def _batch_xy(batch):
    """Handle normal batches and paired/openmix-bank batches."""
    if (
        isinstance(batch, (tuple, list))
        and len(batch) >= 3
        and torch.is_tensor(batch[0])
        and torch.is_tensor(batch[1])
        and batch[0].dim() == batch[1].dim()
        and batch[0].dim() >= 3
    ):
        return batch[0], batch[2]
    return batch[0], batch[1]


def _softmax(x, axis=1):
    """Compute a numerically stable NumPy softmax along one axis."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _logsumexp(x, axis=1):
    """Compute a numerically stable NumPy log-sum-exp along one axis."""
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x - m), axis=axis))
