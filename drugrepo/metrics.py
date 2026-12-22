"""Evaluation over every candidate disease, without sampling negatives."""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def fast_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank formula: same value as scikit-learn's, without its per-call overhead."""
    n_pos = labels.sum()
    ranks = rankdata(scores)
    return float((ranks[labels > 0].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(labels) - n_pos)))


def evaluate(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray, k: int = 10) -> dict[str, float]:
    """
    auroc, auprc: over all masked cells together. A random AUPRC equals the base rate.
    drug_auroc: AUROC inside each drug, averaged. Ignores how popular the drug is.
    hit_at_10: share of drugs with at least one true held-out disease in their top 10.
    precision_at_10: share of true held-out diseases among each drug's top 10.
    """
    y, s = labels[mask], scores[mask]
    per_drug, hits, precisions = [], [], []
    for drug in np.flatnonzero((labels * mask).sum(1) > 0):
        cells = mask[drug]
        y_drug, s_drug = labels[drug, cells], scores[drug, cells]
        per_drug.append(fast_auroc(y_drug, s_drug))
        found = y_drug[np.argsort(-s_drug, kind="stable")[:k]].sum()
        hits.append(found > 0)
        precisions.append(found / k)
    return {
        "auroc": roc_auc_score(y, s),
        "auprc": average_precision_score(y, s),
        "base_rate": float(y.mean()),
        "drug_auroc": float(np.mean(per_drug)),
        "hit_at_10": float(np.mean(hits)),
        "precision_at_10": float(np.mean(precisions)),
    }
