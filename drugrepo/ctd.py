"""Match the dataset to the current CTD release. Used for analysis, never for training.

CTD says what kind of link a curated (chemical, disease) pair is:
"therapeutic" (the drug treats it) or "marker/mechanism" (the drug causes it, or is
otherwise involved). The Kaggle dataset dropped that information.
"""

import gzip

import numpy as np
import pandas as pd

from drugrepo.data import ROOT

CTD_DIR = ROOT / "data" / "ctd"


def read_ctd(name: str) -> tuple[pd.DataFrame, str]:
    """CTD files start with '#' comments; the column names follow '# Fields:'."""
    path = CTD_DIR / name
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = [line.lstrip("# ").rstrip("\n") for line in handle if line.startswith("#")]
    columns = header[header.index("Fields:") + 1].split("\t")
    created = next(line for line in header if line.startswith("Report created"))
    table = pd.read_csv(path, sep="\t", comment="#", names=columns, dtype=str, keep_default_na=False)
    return table, created


def inchikey(smiles: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol) if mol else ""


def match_drugs(drugs: pd.DataFrame, chemicals: pd.DataFrame) -> dict[str, int]:
    """CTD ChemicalID -> row in `drugs`, by exact name, then synonym, then structure."""
    by_name = {name.lower(): i for i, name in enumerate(drugs["DrugName"])}
    by_key = {key: i for i, key in enumerate(drugs["DrugSmile"].map(inchikey)) if key}
    synonyms = chemicals["MESHSynonyms"] + "|" + chemicals["CTDCuratedSynonyms"]
    matches: dict[int, tuple[int, str]] = {}
    for chemical, name, key, others in zip(
        chemicals["ChemicalID"], chemicals["ChemicalName"], chemicals["InChIKey"], synonyms
    ):
        candidates = [(0, by_name.get(name.lower())), (1, by_key.get(key))]
        candidates += [(2, by_name.get(other.lower())) for other in others.split("|") if other]
        for priority, row in candidates:
            if row is not None and (row not in matches or priority < matches[row][0]):
                matches[row] = (priority, chemical.removeprefix("MESH:"))
    return {chemical: row for row, (_, chemical) in matches.items()}


def load_evidence(drugs: pd.DataFrame, diseases: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return (therapeutic, marker, matched) and the CTD release date.

    therapeutic, marker: boolean (drugs, diseases) matrices of curated CTD links.
    matched: boolean vector, True for drugs found in CTD.
    """
    chemicals, _ = read_ctd("CTD_chemicals.tsv.gz")
    links, created = read_ctd("CTD_curated_chemicals_diseases.tsv.gz")
    drug_rows = match_drugs(drugs, chemicals)
    links = links.assign(
        drug=links["ChemicalID"].map(drug_rows),
        disease=links["DiseaseID"].map({d: i for i, d in enumerate(diseases["DiseaseID"])}),
    ).dropna(subset=["drug", "disease"])

    matrices = {}
    for evidence in ["therapeutic", "marker/mechanism"]:
        part = links[links["DirectEvidence"] == evidence]
        matrices[evidence] = np.zeros((len(drugs), len(diseases)), dtype=bool)
        matrices[evidence][part["drug"].astype(int), part["disease"].astype(int)] = True
    matched = np.zeros(len(drugs), dtype=bool)
    matched[list(drug_rows.values())] = True
    return matrices["therapeutic"], matrices["marker/mechanism"], matched, created
