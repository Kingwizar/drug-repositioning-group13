"""Run every experiment of the project and write the numbers to results/.

Usage: python scripts/run_experiments.py [benchmark] [ablation] [protocol] [evidence] [new_links] [leakage] [disease_side]
With no argument, everything runs in that order. "benchmark" saves the scores that the
last three read, and "evidence" saves the treatment scores that "new_links" reads.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drugrepo import baselines  # noqa: E402
from drugrepo.ctd import load_evidence  # noqa: E402
from drugrepo.data import (  # noqa: E402
    ALL_VIEWS,
    PRECLINICAL_VIEWS,
    Dataset,
    disease_sources,
    load_dataset,
)
from drugrepo.metrics import evaluate  # noqa: E402
from drugrepo.splits import N_FOLDS, SETTINGS, Split, make_splits  # noqa: E402
from drugrepo.train import Config, Trainer  # noqa: E402

RESULTS = ROOT / "results"
SCORES = ROOT / "data" / "processed"
MAIN_MODEL = "neighbour_attention"
VIEW_SETS = {"preclinical": PRECLINICAL_VIEWS, "all": ALL_VIEWS}


def train_and_score(
    data: Dataset, split: Split, views: list[str], setting: str, model: str, seed: int, labels: np.ndarray | None = None
) -> np.ndarray:
    trainer = Trainer(data, views, use_drug_id=setting == "known_drugs", config=Config(model=model, seed=seed))
    trainer.fit(split, data.labels if labels is None else labels)
    return trainer.predict()


def benchmark(data: Dataset) -> None:
    """Every method, both settings, 5 folds."""
    rows = []
    for setting in SETTINGS:
        saved = {}
        for fold, split in enumerate(make_splits(data.labels, data.drug_groups, setting)):
            scores = {("popularity", "none"): baselines.popularity(split)}
            if setting == "known_drugs":
                scores["svd", "none"] = baselines.matrix_factorisation(data, split)
            for name, views in VIEW_SETS.items():
                similarity = baselines.drug_similarity(data, views)
                scores["knn", name] = baselines.nearest_neighbours(similarity, data, split)
                scores["ridge", name] = baselines.kernel_ridge(similarity, data, split)
                for model in ["two_tower", "neighbour_attention"]:
                    scores[model, name] = train_and_score(data, split, views, setting, model, seed=fold)
            for (method, views), score in scores.items():
                metrics = evaluate(score, data.labels, split.test_mask)
                rows.append({"setting": setting, "method": method, "views": views, "fold": fold, **metrics})
                print(setting, fold, method, views, {k: round(v, 3) for k, v in metrics.items()}, flush=True)
                saved[f"{method}-{views}-{fold}"] = score.astype(np.float32)
            pd.DataFrame(rows).to_csv(RESULTS / "benchmark.csv", index=False)
        np.savez(SCORES / f"scores_{setting}.npz", **saved)


def ablation(data: Dataset) -> None:
    """New drugs, main model: each view alone, then all views but one."""
    subsets = {f"only {v}": [v] for v in ALL_VIEWS}
    subsets |= {f"without {v}": [w for w in ALL_VIEWS if w != v] for v in ALL_VIEWS}
    rows = []
    for fold, split in enumerate(make_splits(data.labels, data.drug_groups, "new_drugs")):
        for name, views in subsets.items():
            score = train_and_score(data, split, views, "new_drugs", MAIN_MODEL, seed=fold)
            rows.append({"views": name, "fold": fold, **evaluate(score, data.labels, split.test_mask)})
            print(fold, name, round(rows[-1]["auprc"], 3), flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "ablation.csv", index=False)


def protocol(data: Dataset) -> None:
    """Same predictions, three ways of choosing the test negatives.

    "easy" keeps only unlisted pairs that another classifier already rejects, in the spirit
    of the filter used in the MiRAGE paper. Here the other classifier is a logistic
    regression on popularity, trained on as many negatives as positives.
    """
    rows = []
    rng = np.random.default_rng(0)
    for setting in SETTINGS:
        saved = np.load(SCORES / f"scores_{setting}.npz")
        for fold, split in enumerate(make_splits(data.labels, data.drug_groups, setting)):
            positive = split.test_mask & (data.labels > 0)
            unlisted = split.test_mask & ~positive
            popularity = saved[f"popularity-none-{fold}"]
            train_positive = popularity[split.train_labels > 0]
            train_negative = rng.choice(popularity[unlisted], len(train_positive), replace=False)
            filter_model = LogisticRegression().fit(
                np.concatenate([train_positive, train_negative])[:, None],
                np.repeat([1, 0], len(train_positive)),
            )
            easy = unlisted & (filter_model.decision_function(popularity.reshape(-1, 1)) < 0).reshape(popularity.shape)
            n = positive.sum()
            negatives = {
                "all unlisted pairs": np.flatnonzero(unlisted),
                "random, 1:1": rng.choice(np.flatnonzero(unlisted), n, replace=False),
                "easy, 1:1": rng.choice(np.flatnonzero(easy), n, replace=False),
            }
            for method in ["popularity-none", f"{MAIN_MODEL}-all"]:
                score = saved[f"{method}-{fold}"]
                for name, cells in negatives.items():
                    s = np.concatenate([score[positive], score.ravel()[cells]])
                    y = np.r_[np.ones(n), np.zeros(len(cells))]
                    rows.append({
                        "setting": setting, "method": method.split("-")[0], "negatives": name, "fold": fold,
                        "auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s),
                    })
    pd.DataFrame(rows).to_csv(RESULTS / "protocol.csv", index=False)


def evidence(data: Dataset) -> None:
    """Does the model find treatments, or just any link?

    Compares the network trained on every link of the dataset with the same network, and
    two baselines, trained only on the links that CTD marks as therapeutic.
    """
    therapeutic, marker, matched, release = load_evidence(data.drugs, data.diseases)
    known = data.labels > 0
    treats = (known & therapeutic).astype(np.float32)
    only_marker = known & marker & ~therapeutic
    on_matched = known & matched[:, None]
    pd.Series({
        "ctd_release": release.removeprefix("Report created: "),
        "drugs_found_in_ctd": int(matched.sum()),
        "known_pairs_of_those_drugs": int(on_matched.sum()),
        "therapeutic_only": int((known & therapeutic & ~marker).sum()),
        "therapeutic_and_marker": int((known & therapeutic & marker).sum()),
        "marker_only": int(only_marker.sum()),
        "not_in_ctd_today": int((on_matched & ~therapeutic & ~marker).sum()),
    }).to_csv(RESULTS / "dataset_composition.csv", header=["value"], index_label="quantity")

    treatment_data = replace(data, labels=treats)
    similarity = baselines.drug_similarity(data, ALL_VIEWS)
    rows = []
    for setting in SETTINGS:
        link_scores = np.load(SCORES / f"scores_{setting}.npz")
        saved = {}
        for fold, split in enumerate(make_splits(data.labels, data.drug_groups, setting)):
            treatment_split = replace(split, train_labels=split.train_labels * treats)
            scores = {
                ("network", "all links"): link_scores[f"{MAIN_MODEL}-all-{fold}"],
                ("network", "treatments only"): train_and_score(
                    data, treatment_split, ALL_VIEWS, setting, MAIN_MODEL, fold, labels=treats
                ),
                ("ridge", "treatments only"): baselines.kernel_ridge(similarity, treatment_data, treatment_split),
                ("popularity", "treatments only"): baselines.popularity(treatment_split),
            }
            for (method, trained_on), score in scores.items():
                if trained_on == "treatments only":
                    saved[f"{method}-{fold}"] = score.astype(np.float32)
                top = np.argsort(-np.where(split.test_mask, score, -np.inf), axis=1)[:, :10]
                top_treats = np.take_along_axis(treats > 0, top, axis=1)
                top_marker = np.take_along_axis(only_marker, top, axis=1)
                tested = (known & split.test_mask).any(1)
                # Among true links of the test set: are treatments ranked above side effects?
                typed = split.test_mask & known & ((treats > 0) | only_marker)
                rows.append({
                    "setting": setting, "method": method, "trained_on": trained_on, "fold": fold,
                    **evaluate(score, treats, split.test_mask),
                    "treatment_vs_marker_auroc": roc_auc_score(treats[typed], score[typed]),
                    "top10_treatment": top_treats[tested].mean(),
                    "top10_marker_only": top_marker[tested].mean(),
                })
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
        np.savez(SCORES / f"treatment_scores_{setting}.npz", **saved)
    pd.DataFrame(rows).to_csv(RESULTS / "evidence.csv", index=False)


def new_links(data: Dataset) -> None:
    """Were the unlisted pairs ranked highest later confirmed?

    The dataset dates from 2024 at the latest. CTD has grown since, so the pairs it lists
    today that the dataset does not are an external test that no model was trained on.
    Scores are averaged over the five "known_drugs" folds.
    """
    therapeutic, _, matched, _ = load_evidence(data.drugs, data.diseases)
    candidates = (data.labels == 0) & matched[:, None]
    confirmed = therapeutic & candidates
    link_scores = np.load(SCORES / "scores_known_drugs.npz")
    treatment_scores = np.load(SCORES / "treatment_scores_known_drugs.npz")
    average = lambda scores, name: np.mean([scores[f"{name}-{fold}"] for fold in range(N_FOLDS)], axis=0)
    methods = {
        ("popularity", "all links"): average(link_scores, "popularity-none"),
        ("svd", "all links"): average(link_scores, "svd-none"),
        ("ridge", "all links"): average(link_scores, "ridge-all"),
        ("network", "all links"): average(link_scores, f"{MAIN_MODEL}-all"),
    } | {(m, "treatments only"): average(treatment_scores, m) for m in ["popularity", "ridge", "network"]}
    rows = []
    for (method, trained_on), score in methods.items():
        y, s = confirmed[candidates], score[candidates]
        ranked = y[np.argsort(-s, kind="stable")]
        rows.append({
            "method": method, "trained_on": trained_on, "auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s),
            "base_rate": y.mean(), **{f"confirmed_in_top_{n}": int(ranked[:n].sum()) for n in [100, 500, 1000, 5000]},
            "candidates": len(y), "confirmed_total": int(y.sum()),
        })
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "new_links.csv", index=False)

    score = np.where(candidates, methods["network", "treatments only"], -np.inf)
    drug, disease = np.unravel_index(np.argsort(-score, axis=None)[:200], score.shape)
    pd.DataFrame({
        "rank": np.arange(1, 201), "drug": data.drugs["DrugName"].to_numpy()[drug],
        "disease": data.diseases["DiseaseName"].to_numpy()[disease],
        "probability": 1 / (1 + np.exp(-score[drug, disease])),
        "therapeutic_in_ctd_today": confirmed[drug, disease],
    }).to_csv(RESULTS / "top_new_treatments.csv", index=False, float_format="%.3f")


def leakage(data: Dataset) -> None:
    """How much of the signal is knowledge recorded after the drug's use was known?

    Two things in the data are written about drugs that already have an approved use: the
    free text, which often names the disease outright, and the curated therapeutic
    categories. Here they are taken away. Disease names are masked out of all three text
    fields, and the category vocabulary is split by what kind of statement each category
    makes. New drugs, the same five folds and seeds as the ablation.
    """
    from drugrepo.leakage import category_split, category_views, masked_text_views, mention_report

    mention_report(data.drugs, data.diseases, data.labels).to_csv(RESULTS / "leakage_mentions.csv", index=False)
    categories = category_split(data.drugs)
    categories.to_csv(RESULTS / "category_split.csv", index=False)
    print("categories by kind:", categories["kind"].value_counts().to_dict(), flush=True)

    extra = masked_text_views(data.drugs, data.diseases) | category_views(data.drugs, categories)
    data = replace(data, drug_views=data.drug_views | extra)
    masked = ["mechanism_masked", "pharmacology_masked", "description_masked"]
    conditions = {
        "all six": ALL_VIEWS,
        "disease names masked": ["structure", "targets", "categories", *masked],
        "only categories": ["categories"],
        "only categories: clinical": ["categories_clinical"],
        "only categories: mechanism": ["categories_mechanism"],
        "only categories: chemical": ["categories_chemical"],
        "only description, masked": ["description_masked"],
        "only mechanism, masked": ["mechanism_masked"],
        "only pharmacology, masked": ["pharmacology_masked"],
        "no clinical knowledge": ["structure", "targets", "categories_mechanism", "categories_chemical", *masked],
        "preclinical only": PRECLINICAL_VIEWS,
    }
    rows = []
    for fold, split in enumerate(make_splits(data.labels, data.drug_groups, "new_drugs")):
        for name, views in conditions.items():
            score = train_and_score(data, split, views, "new_drugs", MAIN_MODEL, seed=fold)
            rows.append({"condition": name, "fold": fold, **evaluate(score, data.labels, split.test_mask)})
            print(fold, name, round(rows[-1]["auprc"], 3), flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "leakage.csv", index=False)


def disease_side(data: Dataset) -> None:
    """What does the disease half of the input contribute?

    The six drug views are ablated one by one, but `disease_features` never is, even
    though it is also two sources concatenated: PubMedBERT over the disease name and
    description, and a multi-hot of its MeSH SlimMapping groups. Dropping both is a fair
    condition rather than a broken one, because the model keeps a free learned embedding
    and a prevalence-initialised bias per disease, so the disease side simply falls back
    on what the training labels alone teach it. Every disease is seen during training in
    the new-drugs setting, so that fallback may be all it ever needed.
    """
    sources = disease_sources()
    both = np.concatenate([sources["text"], sources["group"]], axis=1)
    assert np.array_equal(both, data.disease_features), "disease_sources is out of step with load_dataset"
    conditions = {
        "name and description + group": both,
        "only name and description": sources["text"],
        "only group": sources["group"],
        "learned embedding only": np.zeros((len(data.diseases), 1), dtype=np.float32),
    }
    print({name: features.shape[1] for name, features in conditions.items()}, flush=True)

    rows = []
    for fold, split in enumerate(make_splits(data.labels, data.drug_groups, "new_drugs")):
        for name, features in conditions.items():
            variant = replace(data, disease_features=features)
            score = train_and_score(variant, split, ALL_VIEWS, "new_drugs", MAIN_MODEL, seed=fold)
            rows.append({"disease_features": name, "fold": fold,
                         **evaluate(score, data.labels, split.test_mask)})
            print(fold, name, round(rows[-1]["auprc"], 3), flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "disease_side.csv", index=False)


EXPERIMENTS = {
    "benchmark": benchmark, "ablation": ablation, "protocol": protocol, "evidence": evidence,
    "new_links": new_links, "leakage": leakage, "disease_side": disease_side,
}

if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    dataset = load_dataset()
    for experiment in sys.argv[1:] or EXPERIMENTS:
        print(f"== {experiment}", flush=True)
        EXPERIMENTS[experiment](dataset)
