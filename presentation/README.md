# Presentation

The slides we give in class on 24 December 2026, and the script that goes with them. Nineteen
slides, about twenty minutes.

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
| 13–14 | Treatments versus side effects; the external test | |
| 15–19 | A worked prediction, how the work is checked, the limits, what we take away | |

Slide 12 is optional: delete `"leakage"` from `order` in `src/deck.json` and rebuild to drop it.
Nothing else depends on it.

Every figure in `assets/` is produced by `scripts/make_figures.py`, except
`ablation_single_source.png`, which is the left panel of `figures/ablation.png` as it stood when the
deck was built.

## PowerPoint version

`Group13_DrugRepositioning.pptx` is a separate, shorter deck (16 slides plus 3 backup, about twenty
minutes) for presenting from PowerPoint, with speaker notes on every slide. It is written
independently of the HTML deck: if a number changes, change it in both.

## Making a PDF, or taking it into Canva

`Group13_DrugRepositioning_slides.pdf` is a ready-made export of the nineteen slides, one per page at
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
