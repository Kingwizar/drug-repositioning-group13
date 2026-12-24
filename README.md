# Drug Repositioning with Deep Learning

Final project for **CE6146 Introduction to Deep Learning** (National Central University), **Group 13**.
Presentation: 24 December 2026.

Drug repositioning means finding new therapeutic uses for existing drugs. We predict, for a
(drug, disease) pair, whether the drug is associated with the disease.

The slides for the talk, and the script that goes with them, are in
[`presentation/`](presentation/) — open `presentation/index.html` in a browser, or read the PDF
export [`presentation/Group13_DrugRepositioning_slides.pdf`](presentation/Group13_DrugRepositioning_slides.pdf).

The 12-minute PowerPoint we present is [`presentation/Group13_DrugRepositioning.pptx`](presentation/Group13_DrugRepositioning.pptx),
with its spoken text in [`presentation/oral-12min.md`](presentation/oral-12min.md).

To check every number below in a few seconds, without the dataset or a GPU, run
[`notebooks/reproduce_results.ipynb`](notebooks/reproduce_results.ipynb): it rebuilds each table from
the files in `results/`.

## Team

Group 13, CE6146 Introduction to Deep Learning, National Central University.

| Member | Contribution |
|---|---|
| [@Kingwizar](https://github.com/Kingwizar) | Data pipeline and features, the two networks, the baselines, the benchmark, protocol, ablation, evidence and external-test experiments, the figures, the slides |
| [@Veritexxx](https://github.com/Veritexxx) | The leakage audit (masking disease names, sorting the categories) and the disease-side ablation |
| [@Oxnight](https://github.com/Oxnight) | The reproduction notebook, the PDF export of the deck, slide-overflow and macOS download fixes |
| [@MrArnaudMichel](https://github.com/MrArnaudMichel) | Review of the documentation and the test notes |

## What we found

**1. The dataset is mostly side effects, not treatments.** Its 42,200 "associations" come from CTD,
which labels each link as *therapeutic* or *marker/mechanism*. The Kaggle files dropped that label.
When we put it back, **62% of the links are side effects or disease markers, not treatments**. The
most frequent "association" in the whole dataset is drug-induced liver injury. A model trained on
this data as-is learns to predict harm as readily as benefit.

**2. Evaluation protocol matters more than the model.** Our model scores **AUPRC 0.21** when ranked
against every unlisted pair, and **0.98** on the same predictions when the test negatives are
sampled 1:1 and filtered to easy ones. Nothing about the model changed. A popularity baseline that
ranks diseases by how often they are listed, with no chemistry and no text, reaches 0.97 the same way
(known drugs; on new drugs the drop is smaller, 0.93 for the network and 0.85 for popularity). Near-perfect numbers in this field are largely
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

With 1:1 easy negatives a baseline that looks at neither the chemistry nor the text of the drug scores 0.97 (known-drugs setting; on new drugs it scores 0.85 and the network 0.93). This is how a method can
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

### Is the answer written in the text?

The section above says the score is carried by sources written about drugs that already have an
approved use. The uncomfortable reading is that this is circular: a drug's description often names
the disease it treats, and a category such as "Antidiabetic Agents" is a label for the indication.
So we took both away and measured what changed.

The worry is well founded as far as it goes. The disease of a known pair appears verbatim in that
drug's own text for **1,498 of the 42,200 links (3.5%)**, eighteen times what the same mentions
would produce if they had nothing to do with the links, and 1,182 of the 1,410 drugs name at least
one disease somewhere in their text.

It is not, however, where the score comes from. Masking all 1,573 disease names out of all three
text fields and re-embedding costs nothing: the model is slightly *better* without them, on five
folds out of five.

| New drugs, five folds | AUPRC | Against all six |
|---|---|---|
| All six sources | 0.320 ± 0.028 | — |
| Disease names masked out of the text | 0.323 ± 0.027 | **+0.003**, better on 5 folds of 5 |
| ...and the clinical categories dropped as well | 0.312 ± 0.023 | **−0.008**, worse on 5 folds of 5 |
| Chemical structure and protein targets only | 0.163 ± 0.010 | −0.157 |

Naming a disease and labelling an indication together account for **5% of the 0.157 margin** the
four written sources hold over the two a new molecule would have. The margin is real; circularity
is not what creates it. What survives the masking is the ordinary pharmacological vocabulary of the
prose — "a biguanide antihyperglycemic used for glycemic control in [DISEASE]" still says a great
deal once the name is gone. So this sharpens the section above rather than overturning it: the
benchmark rewards descriptions of approved drugs, but not by quoting the answer back.

Reading the categories the same way, all 2,342 of them are sorted by what kind of statement they
make. The rule is a keyword heuristic in `drugrepo/leakage.py` and the full assignment is written to
`results/category_split.csv`, so it can be checked by hand; the three subsets partition exactly the
vocabulary the `categories` view already used.

| Categories given to the network, alone | AUPRC |
|---|---|
| Every category | 0.289 |
| Clinical — what it does in patients, "Antidiabetic Agents" (426 categories) | 0.269 |
| Mechanism — how it acts, "CYP2C9 Inhibitors" (662) | 0.213 |
| Chemical class — what it is, "Benzodiazepines" (1,254) | 0.188 |

The clinical third is the strongest, as expected. The surprise is the last row: a bag of
chemical-class words reaches 0.188, above the 0.163 that Morgan fingerprints and protein targets
reach together. Even for structure, the curated word beats the computed descriptor.

Per text field, masked against unmasked and paired on the same folds: description 0.272 against
0.261, mechanism 0.261 against 0.255, pharmacology 0.246 against 0.248. This run also reproduces
two rows of the main benchmark independently — 0.320 against the 0.321 recorded there for all six
sources, and 0.163 against 0.164 for structure and targets.

![Leakage](figures/leakage.png)

### What about the disease side?

The six drug views are ablated one by one above, but `disease_features` never is, even though it is
also two sources concatenated: PubMedBERT over the disease name and description (768 dimensions),
and a multi-hot of its MeSH `SlimMapping` groups (35). Dropping both is a fair condition rather than
a broken one, because the model keeps a free learned embedding and a prevalence-initialised bias per
disease, so the disease side falls back on what the training labels alone teach it.

New drugs, all six drug views, the same five folds:

| Disease input | AUPRC | Paired change |
|---|---|---|
| Name and description + MeSH group (803 dims) | 0.320 | — |
| Only MeSH group (35 dims) | 0.320 | +0.000 |
| Only name and description (768 dims) | 0.318 | −0.001 |
| **Nothing — learned embedding only** | **0.310** | **−0.010** |

Deleting the entire disease-side input costs 0.010 AUPRC, about a third of one fold's standard
deviation of 0.028. Thirty-five binary MeSH flags match 768 dimensions of PubMedBERT exactly. For
comparison, taking away the drug text costs 0.157.

So the benchmark is almost entirely one-sided: what can be measured here lives on the drug side, and
the disease side is nearly free. The reason is the protocol, not the biology — in the new-drugs
setting every disease appears in training, so the model learns what each disease needs from the
label matrix and the text tells it little more. That also marks the limit of this result: for a
genuinely new disease, with no training links at all, the features would be all there is. The
dataset has no such split, and we did not add one, so this says nothing about that case.

Numbers: `results/disease_side.csv`. Reproduce with `python scripts/run_experiments.py disease_side`.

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
pip install torch --index-url https://download.pytorch.org/whl/cu126   # see note below
pip install -r requirements.txt
python scripts/download_data.py      # Kaggle dataset + current CTD release, no account needed
python scripts/run_experiments.py    # all seven, about 2 h on a laptop RTX 4060; writes results/
python scripts/run_experiments.py ablation disease_side   # or name the ones you want
python scripts/make_figures.py       # writes figures/
python -m pytest tests               # 15 checks: splits do not leak, metrics match scikit-learn, ...
jupyter notebook notebooks/reproduce_results.ipynb   # rebuilds the tables from results/, no GPU
```

Feature building (fingerprints and PubMedBERT embeddings) runs once on first use and is cached in
`data/processed/`. Data is not stored in this repository.

Notes for reproducing:

- Developed with Python 3.12. The experiments use a GPU when there is one and fall back to the CPU,
  where they are much slower; `scripts/predict.py` and the tests are fine on a laptop.
- Install `torch` from the CUDA index *before* `requirements.txt`. The bare `torch` pin there
  resolves to the CPU-only wheel on Windows, which runs the experiments but turns two hours into
  a night. Check with `python -c "import torch; print(torch.cuda.is_available())"`.
- Every split and every model is seeded (the fold number), so a rerun on the same data gives the same
  folds. GPU kernels are not bit-for-bit deterministic, so expect differences in the third decimal.
- CTD is updated monthly and `download_data.py` fetches the current release. Tables built from CTD
  (treatments versus side effects, the external test) were computed on the 24 November 2026 release
  and can move slightly on a newer one. The Kaggle files are checked against a fixed SHA-256.
- On macOS with the python.org build of Python, an `SSL: CERTIFICATE_VERIFY_FAILED` error at download
  time means the system has no root certificates. `certifi` is in `requirements.txt`, and the script
  uses it when present.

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
| `drugrepo/leakage.py` | Masking disease names out of the drug text; sorting categories by what they state |
| `scripts/` | Download, run experiments, draw figures, predict, build the slides |
| `notebooks/reproduce_results.ipynb` | Rebuilds every table of this README from `results/`, with no data and no GPU |
| `tests/` | 15 checks for what would silently invalidate the results (leaking splits, metrics, self-attention, text masking) |
| `results/`, `figures/` | Every number and figure in this README |
| `presentation/` | The twenty slides we present, and the speaker script |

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
