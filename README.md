# Drug Repositioning with Deep Learning

Final project for **CE6146 Introduction to Deep Learning** (National Central University) by **Group 13**.
Presentation: 24 December 2026.

Drug repositioning means finding new therapeutic uses for existing drugs.

## Project question

> **Draft, to be confirmed by the group.** Given a drug and a disease, can a deep learning
> model predict whether they are associated, using the drug's structure and text descriptions
> and the disease's description?

This is a binary classification task on (drug, disease) pairs.

## Getting started

```bash
git clone https://github.com/Kingwizar/drug-repositioning-group13.git
cd drug-repositioning-group13
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
```

The script downloads the dataset into `data/raw/` and verifies its checksums. No Kaggle account is
needed. The data is not stored in this repository.

## Dataset

[Drug Repositioning](https://www.kaggle.com/datasets/ariasha/drug-repositioning) on Kaggle, listed there
under Apache 2.0. Its authors built it from DrugBank and the Comparative Toxicogenomics Database (CTD).

| File | Rows | Content |
|---|---|---|
| `drugsInfo.csv` | 1,410 drugs | `DrugID` (DrugBank), name, description, protein targets, pharmacodynamics, SMILES, mechanism, conditions, categories |
| `diseasesInfo.csv` | 1,573 diseases | `DiseaseID` (MeSH), name, description, disease group (`SlimMapping`), pathway |
| `mapping.csv` | 42,200 pairs | Known associations: `DrugID`, `DiseaseID` |

Every ID in `mapping.csv` exists in the other two files, and there are no duplicate pairs.

### Points to watch

- **Only positive pairs are given.** The 42,200 known pairs are 1.9% of all possible pairs. Negatives have to
  be sampled, and an unlisted pair means "unknown", not "no association".
- **Some diseases and drugs dominate.** Drugs have from 1 to 353 known diseases (median 13). A model can score
  well just by learning which drugs and diseases are popular, so compare against that baseline.
- **The split matters.** A random split over pairs puts the same drugs in train and test. Holding out whole
  drugs is the harder and more realistic test.
- **Text can leak the answer.** Drug descriptions and `DrugConditions` sometimes name the disease being treated.
- **Missing values are hidden.** `DrugConditions` is an empty list (`[]`) for 1,201 of 1,410 drugs, and some
  text fields contain `Not Available`.

## Reference

The dataset was introduced in
[MiRAGE: Mining Relationships for Advanced Generative Evaluation in Drug Repositioning](https://academic.oup.com/bib/article/25/4/bbae337/7717951),
*Briefings in Bioinformatics* 25(4), bbae337.

test
