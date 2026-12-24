# Presentation

The slides we give in class on 24 December 2026, and the script that goes with them. Twenty
slides, about twenty-two minutes.

Open **`index.html`** in any browser. Arrow keys, page keys or the space bar step through the deck;
scrolling works too. The slides are 1920 × 1080 and scale to the window.

**`speaker-notes.md`** holds the words for each slide, in order, plus the running order and the
section each slide belongs to. The last entry also carries six questions we expect and the answers
we would give.

## What is in each slide

| # | Slide | What it shows |
|---|---|---|
| 1–5 | Cover, roadmap, the task, the six feature views, what the labels mean | 62% of the links in the dataset are side effects, not treatments |
| 6–7 | The two cross-validation settings, the negative-sampling experiment | The same model scores 0.21 or 0.98 depending only on how negatives are chosen |
| 8–9 | The two networks, the benchmark against four baselines | Both networks beat every baseline in both settings |
| 10–11 | The ablation, both halves | The signal is in prose written about already-approved drugs |
| 12 | Masking the disease names out of that prose | The prose is not naming the answer: masking it costs nothing |
| 13 | Ablating the disease side of the input | Deleting it entirely costs 0.010 AUPRC, against 0.157 for the drug text |
| 14–15 | Treatments versus side effects; the external test | |
| 16–20 | A worked prediction, how the work is checked, the limits, what we take away | |

Slides 12 and 13 are optional: delete `"leakage"` or `"diseaseside"` from `order` in `src/deck.json`
and rebuild to drop either. Nothing else depends on them, except the two mentions of slide thirteen
in the notes of slides 19 and 20.

Every figure in `assets/` is produced by `scripts/make_figures.py`, except
`ablation_single_source.png`, which is the left panel of `figures/ablation.png` as it stood when the
deck was built. The slides built in the editor refer to their figures by a deck content id, which
`scripts/build_presentation.py` maps to `assets/` through `IMAGES`; `diseaseside.html` was written by
hand and points at `assets/` directly.

## PowerPoint version, 12 minutes

`Group13_DrugRepositioning.pptx` is the deck we present: 14 slides for twelve minutes, then 5 backup
slides for questions (the six views of a drug, a worked example, the limits, all results,
reproducibility). The spoken text is in **`oral-12min.md`**, slide by slide with the speaker for each,
and it is also in the speaker notes of the .pptx. About 1,600 words, which is roughly twelve minutes.

The HTML deck below is the longer version (20 slides, about twenty minutes) with its own script in
`speaker-notes.md`. The two are written independently: if a number changes, change it in both.

## Making a PDF, or taking it into Canva

`Group13_DrugRepositioning_slides.pdf` is a ready-made export of the twenty slides, one per page at
1920 × 1080, for presenting without a browser or without internet (the HTML loads two web fonts).
Regenerate it after any change to the slides.

Open `index.html`, print it (`Ctrl`/`Cmd` + `P`), choose *Save as PDF*, set margins to none and
switch background graphics on. The print stylesheet puts one slide on each page at full size.

Canva imports that PDF directly (*Create a design* → *Import file*), which is how to add transitions
or animations on top of these layouts. Each slide is built from separate blocks — heading, figure,
text column, cards — so they stay independent elements after the import.

## Editing

`src/` holds the deck sources: `deck.json` is the running order, `deck.css` the shared styling, and
`src/slides/<id>.html` one file per slide. Each slide file ends with an `<aside>` holding that
slide's speaker note. `index.html` is generated from those files, with the notes stripped and the
image paths pointed at `assets/`, so edit `src/` and rebuild rather than editing `index.html`.
