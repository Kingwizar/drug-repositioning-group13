"""Checks for what would silently invalidate the results. Runs without the dataset.

Usage: python -m pytest tests
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drugrepo.metrics import fast_auroc  # noqa: E402
from drugrepo.models import Memory, NeighbourAttention  # noqa: E402
from drugrepo.splits import SETTINGS, make_splits  # noqa: E402
from drugrepo.train import average_precision  # noqa: E402


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    labels = (rng.random((120, 40)) < 0.1).astype(np.float32)
    groups = np.repeat(np.arange(60), 2)  # every drug has a variant
    return labels, groups


@pytest.mark.parametrize("setting", SETTINGS)
def test_splits_do_not_leak(toy, setting):
    labels, groups = toy
    known = labels > 0
    times_tested = np.zeros_like(labels)
    for split in make_splits(labels, groups, setting):
        train = split.train_labels > 0
        assert not (train & split.test_mask).any()
        assert not (train & split.val_mask).any()
        assert not (split.test_mask & split.val_mask & known).any()
        times_tested += split.test_mask & known
        if setting == "new_drugs":
            rows = lambda mask: set(groups[mask.any(1)])
            assert not rows(split.test_mask) & (rows(split.train_mask) | rows(split.val_mask))
    assert (times_tested == labels).all()


def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(0)
    scores = rng.random(2000)
    labels = (rng.random(2000) < scores * 0.2).astype(np.float32)
    assert fast_auroc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))
    assert average_precision(torch.tensor(scores), torch.tensor(labels)) == pytest.approx(
        average_precision_score(labels, scores)
    )


def test_a_drug_never_attends_to_itself_or_its_variants(toy):
    labels, groups = map(torch.as_tensor, toy)
    views = {"a": torch.randn(120, 16), "b": torch.randn(120, 8)}
    model = NeighbourAttention({"a": 16, "b": 8}, 5, 120, 40, dim=32).eval()
    index = torch.arange(120)
    encoded = model.encode_views(views)
    weights = model.attention(encoded, index, views, Memory(index, labels, groups))
    same_molecule = groups[:, None] == groups[None]
    assert weights.sum(-1).allclose(torch.ones(120, 2))
    assert (weights * same_molecule[:, None]).sum() == 0
