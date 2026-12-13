"""Non-deep baselines. Each returns a (drugs, diseases) score matrix."""

import numpy as np
from sklearn.metrics import average_precision_score

from drugrepo.data import Dataset
from drugrepo.splits import Split


def popularity(split: Split) -> np.ndarray:
    """Frequent diseases first, whatever the drug. Uses the drug's own count if it has one."""
    disease_count = split.train_labels.sum(0, keepdims=True)
    drug_count = split.train_labels.sum(1, keepdims=True)
    return np.log1p(disease_count) + np.log1p(drug_count)


def drug_similarity(data: Dataset, views: list[str]) -> np.ndarray:
    """Average over views of Tanimoto similarity (0/1 features) or cosine (text embeddings)."""
    total = np.zeros((len(data.drugs), len(data.drugs)), dtype=np.float32)
    for view in views:
        x = data.drug_views[view]
        dot = x @ x.T
        size = np.diag(dot)
        is_binary = np.isin(x, (0, 1)).all()
        total += dot / np.maximum(size[:, None] + size[None] - dot, 1e-6) if is_binary else dot
    return total / len(views)


def nearest_neighbours(similarity: np.ndarray, data: Dataset, split: Split) -> np.ndarray:
    """Score a disease by how many of the most similar training drugs are linked to it."""
    has_labels = split.train_labels.sum(1) > 0
    sim = np.where(has_labels[None], similarity, -np.inf)
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)
    tie_break = 1e-3 * split.train_labels.mean(0)

    def score(k: int) -> np.ndarray:
        neighbours = order[:, :k]
        weights = np.maximum(np.take_along_axis(similarity, neighbours, axis=1), 0)
        votes = np.einsum("nk,nkd->nd", weights, split.train_labels[neighbours])
        return votes / np.maximum(weights.sum(1, keepdims=True), 1e-6) + tie_break

    return _best_on_validation(score, [5, 10, 20, 40, 80], data, split)


def kernel_ridge(similarity: np.ndarray, data: Dataset, split: Split) -> np.ndarray:
    """Regularised linear model in the space defined by the drug similarity."""
    rows = np.flatnonzero(split.train_mask.any(1))
    mean = split.train_labels[rows].mean(0)
    target = split.train_labels[rows] - mean
    kernel = similarity[np.ix_(rows, rows)].astype(np.float64)

    def score(penalty: float) -> np.ndarray:
        weights = np.linalg.solve(kernel + penalty * np.eye(len(rows)), target)
        return (similarity[:, rows] @ weights + mean).astype(np.float32)

    return _best_on_validation(score, [0.1, 0.3, 1, 3, 10], data, split)


def matrix_factorisation(data: Dataset, split: Split) -> np.ndarray:
    """Truncated SVD of the training matrix. Only meaningful for drugs seen in training."""
    u, s, vt = np.linalg.svd(split.train_labels, full_matrices=False)

    def score(rank: int) -> np.ndarray:
        return (u[:, :rank] * s[:rank]) @ vt[:rank]

    return _best_on_validation(score, [10, 20, 40, 80], data, split)


def _best_on_validation(score, options, data: Dataset, split: Split) -> np.ndarray:
    candidates = [score(option) for option in options]
    labels = data.labels[split.val_mask]
    quality = [average_precision_score(labels, c[split.val_mask]) for c in candidates]
    return candidates[int(np.argmax(quality))]
