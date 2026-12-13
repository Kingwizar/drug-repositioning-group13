"""Cross-validation splits, as boolean (drugs, diseases) masks.

"known_drugs": known pairs are split at random. Every test drug also has some known
    diseases in training. The task is to complete the list of a familiar drug.
"new_drugs": whole drugs are held out. The model has never seen any disease of a test
    drug and must rely on what the drug is. Variants of one molecule stay together.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

SETTINGS = ["known_drugs", "new_drugs"]
N_FOLDS = 5
VALIDATION_SHARE = 0.1


@dataclass
class Split:
    train_labels: np.ndarray  # known pairs the model may learn from
    train_mask: np.ndarray  # cells used in the training loss
    val_mask: np.ndarray  # cells scored for early stopping
    test_mask: np.ndarray  # cells scored for the final metrics


def make_splits(labels: np.ndarray, drug_groups: np.ndarray, setting: str, seed: int = 0) -> Iterator[Split]:
    rng = np.random.default_rng(seed)
    known = labels > 0
    if setting == "known_drugs":
        rows, cols = np.nonzero(known)
        folds = rng.integers(N_FOLDS, size=len(rows))
        for fold in range(N_FOLDS):
            test = folds == fold
            val = ~test & (rng.random(len(rows)) < VALIDATION_SHARE)
            test_pairs, val_pairs = np.zeros_like(known), np.zeros_like(known)
            test_pairs[rows[test], cols[test]] = True
            val_pairs[rows[val], cols[val]] = True
            train_pairs = known & ~test_pairs & ~val_pairs
            yield Split(
                train_labels=train_pairs.astype(np.float32),
                # In practice nobody knows which unlisted pairs are real, so held-out
                # pairs are trained on as "unlisted", exactly like all the others.
                train_mask=np.ones_like(known),
                val_mask=~train_pairs & ~test_pairs,
                test_mask=~train_pairs & ~val_pairs,
            )
    elif setting == "new_drugs":
        n_groups = drug_groups.max() + 1
        folds = (rng.permutation(n_groups) % N_FOLDS)[drug_groups]
        for fold in range(N_FOLDS):
            test = folds == fold
            val = ~test & (rng.random(n_groups) < VALIDATION_SHARE)[drug_groups]
            train = ~test & ~val
            as_mask = lambda selected: np.repeat(selected[:, None], labels.shape[1], axis=1)
            yield Split(
                train_labels=labels * train[:, None],
                train_mask=as_mask(train),
                val_mask=as_mask(val),
                test_mask=as_mask(test),
            )
    else:
        raise ValueError(setting)
