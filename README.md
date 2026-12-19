# Drug Repositioning with Deep Learning

Final project for **CE6146 Introduction to Deep Learning** (National Central University), **Group 13**.
Presentation: 24 December 2026.

Drug repositioning means finding new therapeutic uses for existing drugs. We predict, for a
(drug, disease) pair, whether the drug is associated with the disease.

The slides for the talk, and the script that goes with them, are in
[`presentation/`](presentation/) — open `presentation/index.html` in a browser.

## What we found

**1. The dataset is mostly side effects, not treatments.** Its 42,200 "associations" come from CTD,
which labels each link as *therapeutic* or *marker/mechanism*. The Kaggle files dropped that label.
When we put it back, **62% of the links are side effects or disease markers, not treatments**. The
most frequent "association" in the whole dataset is drug-induced liver injury. A model trained on
this data as-is learns to predict harm as readily as benefit.

**2. Evaluation protocol matters more than the model.** Our model scores **AUPRC 0.21** when ranked
against every unlisted pair, and **0.98** on the same predictions when the test negatives are
sampled 1:1 and filtered to easy ones. Nothing about the model changed. A popularity baseline that
ignores the drug entirely reaches 0.97 the same way. Near-perfect numbers in this field are largely
an artefact of how negatives are chosen.

**3. Training on treatments only fixes what the model learns.** Trained on all links, the network
cannot tell a treatment from a side effect (AUROC 0.54, a coin flip). Trained on CTD's therapeutic
links only, it reaches 0.77 on drugs it has never seen, and the share of side effects in its top 10
drops from 18% to 6%.

**4. It finds real treatments the dataset is missing.** CTD has grown since the dataset was built.
Of 1,036 therapeutic links added later, the model ranks **28 in its top 1,000** out of 2.2 million
candidate pairs — 59× better than chance. The best baseline finds 20, so the margin over simply
ranking diseases by how often they are treated is real but modest.

## Results

Five-fold cross-validation. AUPRC, because the positives are 0.2–2% of the pairs; AUROC is close
to 1 for everything and hides the differences. Every unlisted pair in the test fold is scored: no
negative sampling. Mean ± SD over folds.

### Main benchmark

| Method | Known drugs | New drugs |
|---|---|---|
| **Neighbour attention** (ours) | **0.211 ± 0.003** | **0.321 ± 0.024** |
| Two-tower network (ours) | 0.205 ± 0.002 | 0.312 ± 0.030 |
| Kernel ridge | 0.101 ± 0.003 | 0.301 ± 0.018 |
| Matrix factorisation | 0.162 ± 0.004 | n/a |
| Nearest neighbours | 0.071 ± 0.002 | 0.237 ± 0.013 |
| Popularity | 0.093 ± 0.001 | 0.117 ± 0.006 |
| Random | 0.004 | 0.019 |

*Known drugs*: pairs are split at random, so a test drug has other diseases in training.
*New drugs*: whole drugs are held out, variants of one molecule kept together. Matrix factorisation
needs a drug's own training links, so it cannot run there.

Neighbour attention wins every fold against every baseline in both settings, but the margin over
kernel ridge on new drugs (+0.020) is small next to the fold-to-fold spread (± 0.024). The honest
reading: on new drugs a well-tuned similarity baseline is close, and the network's advantage is
clearer on known drugs, where it leads kernel ridge by +0.110 and matrix factorisation, the best
baseline there, by +0.049.

![Benchmark](figures/benchmark.png)

### The negative sampling problem

Same model, same predictions, three ways of choosing the test negatives:

| Test negatives | Our model | Popularity |
|---|---|---|
| All unlisted pairs (what we report) | 0.21 | 0.09 |
| Random, 1:1 | 0.95 | 0.91 |
| Easy, 1:1 (filtered by another classifier) | 0.98 | 0.97 |

With 1:1 easy negatives a model that never looks at the drug scores 0.97. This is how a method can
report near-perfect AUPRC while being of little practical use: in reality a candidate disease
competes against 1,500 others, not against one easy negative.

![Protocol](figures/protocol.png)

### Where the signal comes from

Each source alone, new drugs:

| Source | AUPRC | Known before clinical use? |
|---|---|---|
| Drug categories | 0.289 | no |
| Description text | 0.261 | no |
| Mechanism text | 0.255 | no |
| Pharmacology text | 0.248 | no |
| Protein targets | 0.165 | yes |
| Chemical structure | 0.137 | yes |
| All six | 0.321 | — |

Structure and targets are the only two a chemist has for a molecule that was never approved. On
those alone the network reaches 0.164 — half of the full 0.321. The rest comes from text written
*about drugs that already have an approved use*, which inflates what the benchmark suggests about
genuinely new molecules.

Removing one source at a time, paired on the same five folds:

| Source removed | Change in AUPRC |
|---|---|
| Drug categories | −0.040 |
| Description text | −0.019 |
| Pharmacology text | −0.008 |
| Mechanism text | −0.006 |
| Protein targets | ±0.000 |
| **Chemical structure** | **+0.010** |

Dropping the chemical structure *improves* the model, on five folds out of five, and dropping the
protein targets changes nothing at all. So the two preclinical sources are not merely the weakest:
once the text is present they contribute nothing, and the fingerprints are noise the network has to
work around. Everything the benchmark rewards is written about drugs that are already approved.

![Ablation](figures/ablation.png)

### Treatments versus side effects

| Model | Trained on | Treatment vs side effect (AUROC) | Top 10: treatments | Top 10: side effects |
|---|---|---|---|---|
| Network | All links | 0.54 | 20% | 18% |
| Network | Treatments only | 0.77 | 27% | 6% |
| Kernel ridge | Treatments only | 0.76 | 26% | 6% |

New drugs; CTD's own labels are the ground truth, and are never used as model input. The kernel
ridge trained the same way lands within 0.01 of the network: what fixes the behaviour is the choice
of training labels, not the architecture — the same lesson as the protocol above.

![Evidence](figures/evidence.png)

### External test: links added to CTD after the dataset was built

2,168,219 candidate pairs the dataset does not list; 1,036 of them are therapeutic links in CTD
today (0.05%). No model saw any of them.

| Method | AUROC | Confirmed in top 1,000 |
|---|---|---|
| **Network, trained on treatments** | **0.905** | **28** |
| Popularity, trained on treatments | 0.872 | 20 |
| Network, trained on all links | 0.869 | 16 |
| Matrix factorisation | 0.823 | 13 |
| Kernel ridge, trained on treatments | 0.808 | 6 |
| By chance | 0.500 | 0.5 |

The lead is not uniform across the ranking: among the top 500, popularity confirms 11 against the
network's 10. These are single counts over one averaged ranking, with no fold-to-fold spread to
average, so 28 against 20 is a tendency rather than a precise factor.

![New links](figures/new_links.png)

What the top-ranked pairs actually are: `results/top_new_treatments.csv`. They are overwhelmingly
**well-established uses that this 2024 snapshot simply omits** — paclitaxel for pancreatic cancer,
ibuprofen for rheumatoid arthritis, prednisone for autoimmune disease. That is the right sanity
check to pass, and it is not a discovery. **This project makes no claim about any new therapy, and
nothing here is medical advice.**

## The models

Both score one drug against all 1,573 diseases at once, and are trained on every cell with binary
cross-entropy — no negative sampling anywhere in training either.

**Two-tower.** One encoder per source (six for the drug, one for the disease), concatenated into a
single drug vector; the score is a dot product with the disease vector. Diseases also get a learned
embedding, drugs get one only when test drugs appear in training.

**Neighbour attention.** The two-tower score plus a term that looks up the training drugs: the drug
attends over them, one head per source, and reads which diseases its neighbours treat. The score
adds how much more frequent a disease is among the neighbours than overall. A drug never attends to
itself or to a variant of itself — otherwise it could read its own answers during training, which
is impossible for a genuinely new drug. The attention weights say which known drugs a prediction
came from, which is what `scripts/predict.py` prints.

## Try it

```bash
python scripts/predict.py Metformin
```

```
Metformin: diseases it might treat (its own links were hidden from the model)

 1. Diabetes Mellitus, Type 2      known treatment   similar to: Glipizide, Gliclazide, Vildagliptin
 2. Diabetes Mellitus              known treatment   similar to: Phenformin, Glipizide, Nateglinide
 3. Insulin Resistance             known treatment   similar to: Gliclazide, Vildagliptin, Tesaglitazar
 ...
```

It retrains from scratch with that drug's whole molecule group held out (~30 s on a GPU), so the
output is never a lookup of what the model memorised.

## Getting started

```bash
git clone https://github.com/Kingwizar/drug-repositioning-group13.git
cd drug-repositioning-group13
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py      # Kaggle dataset + current CTD release, no account needed
python scripts/run_experiments.py    # about 90 min on an RTX 3070; writes results/
python scripts/make_figures.py       # writes figures/
python -m pytest tests               # splits do not leak, metrics match scikit-learn
```

Feature building (fingerprints and PubMedBERT embeddings) runs once on first use and is cached in
`data/processed/`. Data is not stored in this repository.

## Layout

| Path | What it is |
|---|---|
| `drugrepo/data.py` | Loading, chemical fingerprints, text embeddings, molecule grouping |
| `drugrepo/splits.py` | The two cross-validation settings |
| `drugrepo/models.py` | Two-tower and neighbour attention |
| `drugrepo/train.py` | Training loop, early stopping on validation AUPRC |
| `drugrepo/baselines.py` | Popularity, nearest neighbours, kernel ridge, matrix factorisation |
| `drugrepo/metrics.py` | AUROC, AUPRC, per-drug AUROC, hit@10, precision@10 |
| `drugrepo/ctd.py` | Matching the dataset to CTD (analysis only, never a model input) |
| `scripts/` | Download, run experiments, draw figures, predict, build the slides |
| `results/`, `figures/` | Every number and figure in this README |
| `presentation/` | The eighteen slides we present, and the speaker script |

## Data

[Drug Repositioning](https://www.kaggle.com/datasets/ariasha/drug-repositioning) on Kaggle (Apache 2.0):
1,410 drugs (DrugBank), 1,573 diseases (MeSH), 42,200 pairs. Introduced in
[MiRAGE](https://academic.oup.com/bib/article/25/4/bbae337/7717951), *Briefings in Bioinformatics*
25(4), bbae337, where it is called DDCD.

[CTD](https://ctdbase.org/) (release of 24 November 2026), used only to recover the therapeutic /
marker label and to build the external test. Citing CTD is a condition of its licence:
Davis AP, Wiegers TC, Johnson RJ, Sciaky D, Wiegers J, Mattingly CJ.
*Comparative Toxicogenomics Database (CTD): update 2023.* Nucleic Acids Research 2023;51(D1):D1257–D1262.
[doi:10.1093/nar/gkac833](https://doi.org/10.1093/nar/gkac833)

Known limitations: unlisted pairs mean "unknown", never "no association", so our AUPRC is a lower
bound; 1,201 of 1,410 drugs have an empty `DrugConditions` field; five drugs could not be matched
to CTD and are excluded from the CTD-based analyses only.
