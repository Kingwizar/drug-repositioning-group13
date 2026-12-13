"""Suggest diseases that a drug of the dataset might treat, and explain where it comes from.

Trains the neighbour-attention network on the known treatments of all the *other* drugs
(about 30 seconds on a GPU), then ranks every disease for this one.

Usage: python scripts/predict.py Metformin
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drugrepo.ctd import load_evidence  # noqa: E402
from drugrepo.data import ALL_VIEWS, load_dataset  # noqa: E402
from drugrepo.splits import Split  # noqa: E402
from drugrepo.train import Config, Trainer  # noqa: E402


def main(name: str, top: int = 10) -> None:
    data = load_dataset()
    matches = np.flatnonzero(data.drugs["DrugName"].str.lower() == name.lower())
    if not len(matches):
        close = data.drugs["DrugName"][data.drugs["DrugName"].str.contains(name, case=False, regex=False)]
        raise SystemExit(f"'{name}' is not in the dataset. Close names: {', '.join(close[:10]) or 'none'}")
    drug = matches[0]

    therapeutic, _, _, _ = load_evidence(data.drugs, data.diseases)
    treats = ((data.labels > 0) & therapeutic).astype(np.float32)
    rng = np.random.default_rng(0)
    hidden = data.drug_groups == data.drug_groups[drug]
    val = ~hidden & (rng.random(data.drug_groups.max() + 1) < 0.1)[data.drug_groups]
    train = ~hidden & ~val
    as_mask = lambda rows: np.repeat(rows[:, None], data.labels.shape[1], axis=1)
    split = Split(treats * train[:, None], as_mask(train), as_mask(val), as_mask(hidden))
    trainer = Trainer(data, ALL_VIEWS, use_drug_id=False, config=Config())
    trainer.fit(split, treats)

    score = trainer.predict()[drug]
    neighbours, weights = trainer.neighbours(drug)
    weights = weights.mean(0)  # average over the six views
    names = data.drugs["DrugName"].to_numpy()
    print(f"\n{names[drug]}: diseases it might treat (its own links were hidden from the model)\n")
    for rank, disease in enumerate(np.argsort(-score)[:top], start=1):
        if treats[drug, disease]:
            status = "known treatment"
        elif therapeutic[drug, disease]:
            status = "treatment added to CTD since"
        elif data.labels[drug, disease]:
            status = "listed, but not as a treatment"
        else:
            status = "not listed"
        support = weights * treats[neighbours, disease]
        because = [names[neighbours[i]] for i in np.argsort(-support)[:3] if support[i] > 0]
        print(f"{rank:2}. {data.diseases['DiseaseName'][disease]:42} {status:30} similar to: {', '.join(because)}")
    print("\nResearch output only. This is not medical advice.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(" ".join(sys.argv[1:]))
