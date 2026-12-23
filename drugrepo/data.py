"""Load the raw CSV files and turn drugs and diseases into numeric features."""

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "processed" / "features.npz"

TEXT_MODEL = "NeuML/pubmedbert-base-embeddings"
FINGERPRINT_BITS = 2048
MIN_COUNT = 2  # a target or category held by a single drug cannot help generalise

# "structure" and "targets" can be known for a molecule before any clinical use.
# The other views are written about approved drugs and often name what they treat.
PRECLINICAL_VIEWS = ["structure", "targets"]
ALL_VIEWS = ["structure", "targets", "categories", "mechanism", "pharmacology", "description"]


@dataclass
class Dataset:
    drugs: pd.DataFrame
    diseases: pd.DataFrame
    labels: np.ndarray  # (drugs, diseases) matrix, 1 = known association
    drug_groups: np.ndarray  # drugs with the same number are variants of one molecule
    drug_views: dict[str, np.ndarray]
    disease_features: np.ndarray


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    drugs = pd.read_csv(RAW_DIR / "drugsInfo.csv", keep_default_na=False)
    diseases = pd.read_csv(RAW_DIR / "diseasesInfo.csv", keep_default_na=False)
    mapping = pd.read_csv(RAW_DIR / "mapping.csv")
    # Sort so that row order carries no information about the labels.
    drugs = drugs.sort_values("DrugID", ignore_index=True)
    diseases = diseases.sort_values("DiseaseID", ignore_index=True)

    labels = np.zeros((len(drugs), len(diseases)), dtype=np.float32)
    rows = pd.Index(drugs["DrugID"]).get_indexer(mapping["DrugID"])
    cols = pd.Index(diseases["DiseaseID"]).get_indexer(mapping["DiseaseID"])
    labels[rows, cols] = 1
    return drugs, diseases, labels


def fingerprints(smiles: pd.Series) -> np.ndarray:
    """Morgan fingerprints: which chemical substructures each molecule contains."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_BITS)
    out = np.zeros((len(smiles), FINGERPRINT_BITS), dtype=np.float32)
    failed = 0
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            failed += 1
        else:
            out[i] = generator.GetFingerprintAsNumPy(mol)
    print(f"fingerprints: {failed} SMILES could not be parsed (left as zeros)")
    return out


def molecule_groups(smiles: pd.Series) -> np.ndarray:
    """Same number for drugs sharing a skeleton: salts and mirror images of one molecule.

    Omeprazole and esomeprazole, for example. They must not be split between train and test.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    largest, uncharger = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
    keys = []
    for s in smiles:
        mol = uncharger.uncharge(largest.choose(Chem.MolFromSmiles(s)))
        keys.append(Chem.MolToInchiKey(mol)[:14] or s)  # first block = connectivity only
    return pd.factorize(np.array(keys))[0]


def multi_hot(column: pd.Series) -> np.ndarray:
    """One column per list item that appears in at least MIN_COUNT rows."""
    items = column.map(ast.literal_eval)
    counts = items.explode().value_counts()
    vocabulary = {item: i for i, item in enumerate(sorted(counts[counts >= MIN_COUNT].index))}
    out = np.zeros((len(column), len(vocabulary)), dtype=np.float32)
    for row, values in enumerate(items):
        for value in values:
            if value in vocabulary:
                out[row, vocabulary[value]] = 1
    return out


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Sentence embeddings from PubMedBERT (frozen), mean-pooled and unit length."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModel.from_pretrained(TEXT_MODEL).to(device).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True, truncation=True, max_length=512, return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
    return np.concatenate(out)


def build_features(drugs: pd.DataFrame, diseases: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "drug_groups": molecule_groups(drugs["DrugSmile"]),
        "drug_structure": fingerprints(drugs["DrugSmile"]),
        "drug_targets": multi_hot(drugs["DrugTarget"]),
        "drug_categories": multi_hot(drugs["DrugCategories"]),
        "drug_mechanism": embed_texts(drugs["DrugMechanism"].tolist()),
        "drug_pharmacology": embed_texts(drugs["DrugPharmacodynamics"].tolist()),
        "drug_description": embed_texts(drugs["DrugDescription"].tolist()),
        "disease_text": embed_texts((diseases["DiseaseName"] + ". " + diseases["DiseaseDescription"]).tolist()),
        "disease_group": multi_hot(diseases["SlimMapping"]),
    }


def disease_sources() -> dict[str, np.ndarray]:
    """The two halves of `disease_features`, kept apart so they can be ablated.

    `load_dataset` concatenates them; this reads the same cache without doing so.
    """
    features = np.load(CACHE)
    return {"text": features["disease_text"], "group": features["disease_group"]}


def load_dataset() -> Dataset:
    """Load everything. Features are computed once, then read from data/processed/."""
    drugs, diseases, labels = load_tables()
    if not CACHE.is_file():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, **build_features(drugs, diseases))
    features = np.load(CACHE)
    return Dataset(
        drugs=drugs,
        diseases=diseases,
        labels=labels,
        drug_groups=features["drug_groups"],
        drug_views={view: features[f"drug_{view}"] for view in ALL_VIEWS},
        disease_features=np.concatenate([features["disease_text"], features["disease_group"]], axis=1),
    )
