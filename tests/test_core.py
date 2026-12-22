"""Checks for what would silently invalidate the results. Runs without the dataset.

Usage: python -m pytest tests
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drugrepo.data import multi_hot  # noqa: E402
from drugrepo.leakage import MASK, category_kind, category_split, category_views, disease_lookup  # noqa: E402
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


def test_masking_removes_every_disease_name():
    diseases = pd.DataFrame({"DiseaseName": ["Diabetes Mellitus, Type 2", "Neoplasms", "Pain"]})
    pattern, _ = disease_lookup(diseases)
    masked = pattern.sub(MASK, "Indicated for type 2 diabetes mellitus; eases the pain of advanced neoplasm.")
    assert masked.count(MASK) == 3
    for word in ["diabetes", "neoplasm", "pain"]:
        assert word not in masked.lower()


def test_the_longest_disease_name_wins():
    """Otherwise "Diabetes Mellitus" would mask first and leave "type 2" behind."""
    diseases = pd.DataFrame({"DiseaseName": ["Diabetes Mellitus", "Diabetes Mellitus, Type 2"]})
    pattern, _ = disease_lookup(diseases)
    assert pattern.sub(MASK, "type 2 diabetes mellitus") == MASK


@pytest.mark.parametrize(
    "category,kind",
    [
        ("Antineoplastic Agents", "clinical"),
        ("Hypoglycemic Agents", "clinical"),
        ("QTc Prolonging Agents", "clinical"),  # an adverse effect, but still learnt in patients
        ("Serotonin Uptake Inhibitors", "mechanism"),
        ("Cytochrome P-450 CYP2C9 Inhibitors", "mechanism"),
        ("Benzodiazepines", "chemical"),
        ("Antibodies, Monoclonal", "chemical"),
        ("Carbamates", "chemical"),  # whole words only: not the MATE transporter
    ],
)
def test_categories_are_read_by_kind(category, kind):
    assert category_kind(category) == kind


def test_the_three_category_kinds_partition_the_categories_view():
    """Splitting by kind must neither lose a category nor count one twice."""
    drugs = pd.DataFrame({"DrugCategories": [
        "['Antineoplastic Agents', 'Benzodiazepines', 'Enzyme Inhibitors']",
        "['Antineoplastic Agents', 'Benzodiazepines', 'Enzyme Inhibitors']",
        "['Antineoplastic Agents', 'Carbamates', 'Carbamates']",
    ]})
    views = category_views(drugs, category_split(drugs))
    whole = multi_hot(drugs["DrugCategories"])
    assert sum(v.shape[1] for v in views.values()) == whole.shape[1]
    assert np.array_equal(
        np.sort(np.concatenate(list(views.values()), axis=1), axis=1), np.sort(whole, axis=1)
    )
