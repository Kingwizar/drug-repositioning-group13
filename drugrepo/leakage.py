"""Does the model predict a drug's uses, or read them off its own description?

The ablation in `scripts/run_experiments.py` shows the text views carry most of the signal
and the two preclinical views almost none. This module asks why. Two things in the data are
written only after a drug's use is known:

- the free text often names the disease outright ("...indicated for the treatment of
  type 2 diabetes mellitus"),
- `DrugCategories` holds curated therapeutic-class labels such as "Antidiabetic Agents",
  which are a summary of what the drug is already used for.

So we mask every disease name out of the text and split the category vocabulary by what
kind of statement each category makes. Nothing here is a model input unless an experiment
asks for it; the masking is applied to the drug text only, never to the labels.
"""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from drugrepo.data import CACHE, embed_texts

MASK = "[DISEASE]"
MASKED_CACHE = CACHE.with_name("features_masked.npz")
MIN_NAME_LENGTH = 4  # "Pain" is a MeSH disease; shorter strings match too much prose

# The three free-text drug columns, by the view name the models use.
TEXT_COLUMNS = {
    "description": "DrugDescription",
    "mechanism": "DrugMechanism",
    "pharmacology": "DrugPharmacodynamics",
}

# A category is read as a statement about what the drug does in people ("clinical"), about
# how it acts on a molecule ("mechanism"), or about what it is made of ("chemical"). Only
# the first kind needs the drug to have been given to patients, which is the thing this
# experiment takes away; it covers adverse effects such as "QTc Prolonging Agents" as well
# as indications. Mechanism is tested first: "Angiotensin-Converting Enzyme Inhibitors"
# describes a mechanism even though the drugs are antihypertensives. Whole words only, so
# "Carbamates" is not read as the MATE transporter.
MECHANISM = re.compile(
    r"\b(?:inhibitors?|agonists?|antagonists?|blockers?|inducers?|substrates?|modulators?"
    r"|activators?|ligands?|receptors?|enzymes?|transporters?|channels?|reuptake|uptake"
    r"|binding|cytochrome|glycoproteins?|bcrp|oatp)\b|\bcyp\d|metaboli|excret|absorb",
    re.IGNORECASE,
)
CLINICAL = re.compile(
    r"\b(?:agents?|therapy|therapeutics?|treatments?|analgesics?|anesthetics?|antipyretics?"
    r"|sedatives?|hypnotics?|laxatives?|diuretics?|contraceptives?|vaccines?|antidotes?"
    r"|tocolytics?|expectorants?|decongestants?|emetics?|diagnostics?|protectants?"
    r"|vasodilators?|vasoconstrictors?|bronchodilators?|anticoagulants?|keratolytics?"
    r"|mydriatics?|uricosurics?|abortifacients?|anorexiants?|cathartics?|stimulants?"
    r"|relaxants?|depressants?|prolonging)\b|immunosuppress|hypoglycemic|hypolipidemic|antihypertensive|toxicity|induced",
    re.IGNORECASE,
)
# "Antibodies, Monoclonal" and "Antigens" start with "anti" but name a kind of molecule.
NOT_CLINICAL_PREFIXES = ("antibod", "antigen", "antimetabolit", "antioxidant")


def name_variants(name: str) -> set[str]:
    """The ways a MeSH disease name is written in prose.

    "Diabetes Mellitus, Type 2" is also written "Type 2 Diabetes Mellitus"; plurals and
    singulars are both common. Returns the forms worth searching for.
    """
    forms = {name}
    if ", " in name:
        head, _, tail = name.partition(", ")
        forms.add(f"{tail} {head}")
    for form in list(forms):
        if form.lower().endswith("s") and len(form) > MIN_NAME_LENGTH + 1:
            forms.add(form[:-1])
    return {f for f in forms if len(f) >= MIN_NAME_LENGTH}


def _trie_pattern(words: list[str]) -> str:
    """A regex matching any of `words`, sharing their common prefixes.

    One flat alternation of 2,652 names makes the engine try every branch at every
    position: a minute of matching for this dataset. Folded into a prefix trie it is under
    a second, and matches exactly the same strings. Greedy alternation inside the trie also
    gives the longest name at a position, so "Diabetes Mellitus, Type 2" wins over
    "Diabetes Mellitus" without having to sort by length.
    """
    root: dict = {}
    for word in words:
        node = root
        for character in word:
            node = node.setdefault(character, {})
        node[""] = {}

    def build(node: dict) -> str | None:
        if len(node) == 1 and "" in node:  # a leaf: nothing more to match
            return None
        branches, singles = [], []
        for character in sorted(k for k in node if k != ""):
            rest = build(node[character])
            (branches if rest else singles).append(re.escape(character) + (rest or ""))
        if singles:
            branches.append(singles[0] if len(singles) == 1 else "[" + "".join(singles) + "]")
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        return f"(?:{body})?" if "" in node else body

    return build(root) or ""


def disease_lookup(diseases: pd.DataFrame) -> tuple[re.Pattern, dict[str, int]]:
    """One regex matching any disease name, and a map from a matched string to its row."""
    to_row: dict[str, int] = {}
    for row, name in enumerate(diseases["DiseaseName"]):
        for form in name_variants(name):
            to_row.setdefault(form.lower(), row)
    pattern = re.compile(r"\b(?:" + _trie_pattern(sorted(to_row)) + r")s?\b", re.IGNORECASE)
    return pattern, to_row


def _row_of(match: str, to_row: dict[str, int]) -> int | None:
    key = match.lower()
    return to_row.get(key, to_row.get(key[:-1]) if key.endswith("s") else None)


def drug_text(drugs: pd.DataFrame) -> pd.Series:
    """The three free-text fields of each drug, joined."""
    return pd.Series([" ".join(parts) for parts in zip(*(drugs[c] for c in TEXT_COLUMNS.values()))])


def mentions(drugs: pd.DataFrame, diseases: pd.DataFrame) -> np.ndarray:
    """Boolean (drugs, diseases): the drug's own text names that disease."""
    pattern, to_row = disease_lookup(diseases)
    found = np.zeros((len(drugs), len(diseases)), dtype=bool)
    for drug, text in enumerate(drug_text(drugs)):
        for match in pattern.findall(text):
            row = _row_of(match, to_row)
            if row is not None:
                found[drug, row] = True
    return found


def mention_report(drugs: pd.DataFrame, diseases: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """How often a known link is simply written in the drug's own text.

    The chance line is what the same mentions would give if the links were unrelated to
    them: each drug keeps its number of mentions and its number of links.
    """
    found = mentions(drugs, diseases)
    known = labels > 0
    per_drug_links = known.sum(1)
    per_drug_mentions = found.sum(1)
    linked = int(per_drug_links.sum())
    expected = float((per_drug_links * per_drug_mentions / len(diseases)).sum())
    return pd.DataFrame([
        {"quantity": "known pairs", "value": linked},
        {"quantity": "known pairs whose disease is named in the drug's text", "value": int((known & found).sum())},
        {"quantity": "share of known pairs named in the text", "value": round((known & found).sum() / linked, 4)},
        {"quantity": "share expected if mentions were unrelated to links", "value": round(expected / linked, 4)},
        {"quantity": "drugs", "value": len(drugs)},
        {"quantity": "drugs naming at least one disease", "value": int((per_drug_mentions > 0).sum())},
        {"quantity": "disease names found per drug (median)", "value": float(np.median(per_drug_mentions))},
    ])


def category_kind(category: str) -> str:
    """Read one DrugBank category as mechanism, indication or chemical class."""
    if MECHANISM.search(category):
        return "mechanism"
    if category.lower().startswith(NOT_CLINICAL_PREFIXES):
        return "chemical"
    if category.lower().startswith("anti") or CLINICAL.search(category):
        return "clinical"
    return "chemical"


def category_split(drugs: pd.DataFrame) -> pd.DataFrame:
    """Every category, how many drugs hold it, and which kind it was read as."""
    items = drugs["DrugCategories"].map(ast.literal_eval)
    counts = items.explode().value_counts()
    return pd.DataFrame({
        "category": counts.index,
        "drugs": counts.to_numpy(),
        "kind": [category_kind(c) for c in counts.index],
    })


def category_views(drugs: pd.DataFrame, kinds: pd.DataFrame) -> dict[str, np.ndarray]:
    """One multi-hot matrix per kind of category, over the same vocabulary as data.py.

    `kinds` is the table from category_split. The three matrices partition that vocabulary,
    so together they hold exactly what the "categories" view holds.
    """
    from drugrepo.data import MIN_COUNT

    items = drugs["DrugCategories"].map(ast.literal_eval)
    kept = kinds[kinds["drugs"] >= MIN_COUNT]
    out = {}
    for kind in ["clinical", "mechanism", "chemical"]:
        vocabulary = {c: i for i, c in enumerate(sorted(kept.loc[kept["kind"] == kind, "category"]))}
        matrix = np.zeros((len(drugs), len(vocabulary)), dtype=np.float32)
        for row, values in enumerate(items):
            for value in values:
                if value in vocabulary:
                    matrix[row, vocabulary[value]] = 1
        out[f"categories_{kind}"] = matrix
    return out


def masked_text_views(drugs: pd.DataFrame, diseases: pd.DataFrame) -> dict[str, np.ndarray]:
    """Re-embed the three text fields with every disease name replaced by [DISEASE].

    Every disease name is masked, not only the ones linked to the drug: the model must not
    see any disease named in prose, whichever drug it belongs to. Cached like data.py.
    """
    if not MASKED_CACHE.is_file():
        pattern, _ = disease_lookup(diseases)
        MASKED_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(MASKED_CACHE, **{
            f"drug_{view}_masked": embed_texts([pattern.sub(MASK, t) for t in drugs[column]])
            for view, column in TEXT_COLUMNS.items()
        })
    cached = np.load(MASKED_CACHE)
    return {f"{view}_masked": cached[f"drug_{view}_masked"] for view in TEXT_COLUMNS}
