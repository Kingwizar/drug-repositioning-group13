# Drug repositioning, group 13 — speaker notes

One entry per slide, in order. The slides carry the evidence; these are the words that go
with them, written to be spoken rather than read off the screen. The whole script runs about
twenty minutes at an unhurried pace.

Generated from `presentation/src/slides/` by `scripts/build_presentation.py`: each note is
the `<aside>` at the end of its slide file. Edit the slide, not this file.

## Running order

| # | Slide | Section starts here |
|---|---|---|
| 1 | Drug repositioning | The task, how we encode a drug, and what the dataset actually contains. |
| 2 | What we will cover |  |
| 3 | Given a drug and a disease, are they associated? |  |
| 4 | Six views of a drug, one vector per disease |  |
| 5 | 62% of the links are side effects, not treatments |  |
| 6 | Two settings, and no sampled negatives | How we evaluate, and why the protocol decides the score. |
| 7 | The protocol decides the score, not the model |  |
| 8 | Two networks, both scoring one drug against all 1,573 diseases | The two models and how they compare with the baselines. |
| 9 | Both networks beat every baseline |  |
| 10 | Half of it is text written about approved drugs | Where the signal comes from, and whether it finds real treatments. |
| 11 | Remove the structure and the model improves |  |
| 12 | But the text is not naming the answer |  |
| 13 | Delete the disease input entirely and almost nothing happens |  |
| 14 | Train on treatments only, and it stops predicting harm |  |
| 15 | It ranks treatments the dataset never listed |  |
| 16 | Every prediction names the drugs it came from | A worked example, how the work is checked, the limits, and what we take away. |
| 17 | Every number in this talk is one command away |  |
| 18 | What these numbers cannot tell you |  |
| 19 | Four things we would tell the next group |  |
| 20 | Thank you |  |

## 1. Drug repositioning

*CE6146 INTRODUCTION TO DEEP LEARNING · GROUP 13*

Our dataset is the Kaggle Drug Repositioning set: 1,410 drugs, 1,573 diseases, 42,200 known links. The short version of our talk: we built the models, but the two things worth your attention are what the labels actually mean and how negatives are chosen at test time.

## 2. What we will cover

*ROADMAP*

Quick map of the next twenty minutes. The honest summary is that we set out to beat a benchmark and spent most of the project discovering that the benchmark does not measure what we assumed. So sections one, two and four each contain a result that changed how we read the rest. If you only remember one slide, it is the one on evaluation protocol.

## 3. Given a drug and a disease, are they associated?

*THE TASK*

2,217,930 possible pairs, 42,200 listed. The positives are 1.9 percent of the matrix. Because there are no labelled negatives, whoever evaluates a model has to invent them, and that turns out to be the most consequential decision in the whole pipeline.

## 4. Six views of a drug, one vector per disease

*METHOD · FROM RECORDS TO VECTORS*

This is the engineering half of the project. Each source becomes its own vector and keeps its own encoder, which is what later lets us switch sources off one at a time. The text encoder is PubMedBERT, frozen — we embed once, cache to disk, and never fine-tune it, because with 1,410 drugs there is nothing like enough signal to train a language model. Note the last column now, because it comes back twice: only the first two rows are things a chemist could measure for a molecule that has never been through a trial. Everything else is prose written about a drug that is already approved. The InChIKey grouping is a small detail with a large effect: without it esomeprazole sits in training while omeprazole is being tested, and the new-drug numbers are inflated.

## 5. 62% of the links are side effects, not treatments

*FINDING 1 · WHAT THE LABELS MEAN*

This is the first thing we checked and it reframed the project. CTD distinguishes a drug that treats a disease from a drug that causes it, and the Kaggle version keeps only the fact that a link exists. So a model trained on this data as published learns to predict harm just as readily as benefit. We use the CTD labels only for analysis and for the experiment on slide fourteen; they are never a model input.

## 6. Two settings, and no sampled negatives

*METHOD · HOW WE EVALUATE*

Two settings because they answer different questions. Omeprazole and esomeprazole are the same molecule, so we group variants by their InChIKey skeleton and keep a group whole inside one fold — otherwise the new-drug setting leaks. Five folds, and we report mean and standard deviation. The no-sampling rule is what makes our numbers look modest compared with published ones, which is exactly the point of the next slide.

## 7. The protocol decides the score, not the model

*FINDING 2 · THE HEADLINE*

This is the slide we care most about. Easy negatives means unlisted pairs that a separate classifier already rejects, in the spirit of the hard-negative-mining filter used by the paper that published this dataset. Pick negatives that way, balance them one to one, and almost any model looks near-perfect — including one that has no chemistry and no text and simply ranks diseases by how common they are. On new drugs the effect is smaller but still there: 0.93 for the network, 0.85 for popularity. So when a paper reports AUPRC above 0.99 on drug-disease prediction, the protocol deserves as much scrutiny as the architecture. We report the 0.21 number everywhere else in this talk.

## 8. Two networks, both scoring one drug against all 1,573 diseases

*THE MODELS*

The attention term is the part we designed. Six heads, one per source, so similar is learned separately for chemical structure and for text. The self-exclusion mask matters: without it a drug reads its own labels during training and the new-drug setting collapses. What the heads give us in practice is explanation — predict dot py prints the three known drugs that drove each suggestion.

## 9. Both networks beat every baseline

*RESULTS · FIVE-FOLD CROSS-VALIDATION*

Read the scale against the random line: 0.004 on known drugs, 0.019 on new drugs, so 0.211 and 0.321 are roughly fifty and seventeen times chance. The honest caveat is on the right-hand panel. Where the network clearly earns its place is the known-drug setting: 0.211 against 0.162 for matrix factorisation, the best baseline there, and against 0.101 for kernel ridge. That and the external test later are where we would stake the claim.

## 10. Half of it is text written about approved drugs

*FINDING 3 · WHERE THE SIGNAL COMES FROM*

This is the limit of what the benchmark can tell us. Drug categories is the strongest single source at 0.289, and a category list like antimanic agents is close to a diagnosis. The leakage is not a bug in our pipeline, it is in the nature of the features, and it means a score measured here will overstate what the same model would do on a genuinely novel compound. That is why we split the ablation into what is known before clinical use and what is not. The next slide reads the same experiment from the other side, and the answer there is sharper than this one.

## 11. Remove the structure and the model improves

*FINDING 3 · CONTINUED*

We nearly did not run this half of the ablation, and it is the result we would defend hardest. Single-source bars tell you what a source contains; leave-one-out tells you what it adds to the others, and those are different questions. Here the answer is blunt. Chemical structure on its own reaches 0.137, well above chance, so it does contain information — but every bit of it is already implied by the text, and the extra two thousand sparse dimensions cost more than they return. The honest reading of our whole benchmark follows from this slide: the score is carried by prose that describes what the drug is already used for. Any number measured this way overstates what the same model would do on a compound nobody has written about yet.

## 12. But the text is not naming the answer

*FINDING 3 · PUT TO THE TEST*

The last two slides argued that the benchmark is carried by text written about drugs that are already approved, so the fair question is whether the model is just reading the answer off the label. And the suspicion starts well: the disease of a known pair is spelled out in that drug's own description three and a half percent of the time, eighteen times what chance would give. So we masked every one of the fifteen hundred and seventy-three disease names out of all three text fields, re-embedded them, and ran the five folds again. Nothing happened. The model is very slightly better without the names, on five folds out of five. Take the clinical categories away too and it still scores 0.312 against 0.320. So the margin over structure and targets is real and it is not circular: what the network reads is ordinary pharmacological vocabulary, biguanide and antihyperglycemic, not the diagnosis. The right-hand panel is the one we did not expect. A bag of chemical class words beats Morgan fingerprints and protein targets put together, which says the weakness of the structure view is the descriptor, not the chemistry.

## 13. Delete the disease input entirely and almost nothing happens

*FINDING 3 · THE OTHER SIDE*

We ablate the drug six ways, so the obvious question is what happens on the other side, and the answer is almost nothing. Thirty-five binary MeSH flags match seven hundred and sixty-eight dimensions of PubMedBERT exactly, and deleting the disease input altogether costs a hundredth of a point. The reason is the protocol rather than the biology: in the new-drug setting every disease is in training, so the model learns what each disease needs from the label matrix and from its free embedding, and the features add little. That also marks the limit of the result. For a genuinely new disease, with no training links at all, those features would be all there is, and this dataset has no split that tests it, so we say nothing about that case.

## 14. Train on treatments only, and it stops predicting harm

*FINDING 4 · FIXING WHAT IT LEARNS*

Changing the supervision helped far more than anything we did to the architecture. The right-hand panel is the practical version of the same point: in the top ten suggestions for an unseen drug, side effects drop from eighteen percent to six. Note this needed no new features and no new model — only labels that mean what we actually want to predict. The CTD evidence labels are the target here, never an input.

## 15. It ranks treatments the dataset never listed

*FINDING 5 · AN EXTERNAL TEST*

This is the closest thing we have to a prospective test: the labels were added to CTD after the dataset was frozen, so no amount of tuning on our side could have reached them. Two warnings about how to read it. First, the margin. Twenty-eight against twenty is a 1.4 times lead over a baseline that knows nothing about the drug's chemistry or text, these are single counts with no fold spread to average, and at the top five hundred the baseline is ahead, eleven to ten. We report it as a tendency, not a factor. Second, the content of the list. We looked the leading predictions up, and they are overwhelmingly textbook uses the snapshot is missing rather than anything new. That is the right result for a sanity check, and we make no therapeutic claim from it.

## 16. Every prediction names the drugs it came from

*A WORKED EXAMPLE*

Thirty seconds on a GPU. Metformin is the obvious demo because it is the repositioning poster child, and the model recovers its diabetes indications from structure and text alone, having never seen a single metformin label. Try riluzole for a more interesting case: it ranks epilepsy and status epilepticus, which are not in the dataset, from its similarity to levetiracetam and felbamate.

## 17. Every number in this talk is one command away

*HOW WE KEPT OURSELVES HONEST*

A short slide, but it is the reason we trust the rest. The leak test is the important one: it runs both split settings on a toy matrix where every drug has a variant, and asserts that no training pair appears in test, that molecule groups never straddle a fold, and that every known pair is tested exactly once across the five folds. The self-attention test matters just as much — without the mask a drug reads its own labels through the attention term and the new-drug setting quietly collapses into the known-drug one. Hyperparameters were fixed once and never touched again, so nothing in the comparison is tuned per method. The full run is about two hours on a laptop RTX 4060, features cached after the first pass.

## 18. What these numbers cannot tell you

*LIMITS*

We would rather say these ourselves than be asked. The first one bounds everything: with no labelled negatives, a model that correctly predicts an unrecorded treatment is punished for it, so 0.21 is a floor and the true value is unknowable from this data alone. The third is the one people miss — when we say twenty-eight confirmed out of a thousand, the other nine hundred and seventy-two are not wrong, they are unverified, and we saw established therapies among them. The fourth is the honest gap in our main claim: we show the protocol decides the score on this benchmark, and we believe it generalises, but believing is not showing.

## 19. Four things we would tell the next group

*WHAT WE TAKE AWAY*

If we had another two weeks we would build the disease side as a graph rather than as features — slide thirteen shows the features themselves are nearly free here — and we would test on one of the smaller public benchmarks to see whether the protocol effect holds there too. Thank you — happy to take questions.

## 20. Thank you

*GROUP 13 · CE6146*

Answers we have ready. Why is your AUPRC so much lower than published papers? Because we score every unlisted pair instead of sampling negatives. Slide seven shows the same predictions reaching 0.98 under the usual protocol. The model is not worse; the ruler is different. Is attention really doing anything? On known drugs, yes — 0.211 against 0.162 for the best baseline. On new drugs the margin over kernel ridge is 0.020 against a fold spread of 0.024, so we do not claim it there. Its clearest value is the external test and the fact that it names the neighbours behind each prediction. Why not fine-tune PubMedBERT? 1,410 drugs. There is no realistic way to fine-tune a language model on that without memorising it; frozen embeddings plus a small encoder is the honest choice at this scale. Why not a graph neural network? It is the obvious next step and we say so. We used the disease side only as features, never as a graph, and slide thirteen shows those features are nearly free here, so a bipartite GNN that actually propagates over the links is the first thing we would add. How do you know the new-drug split does not leak? The molecule grouping by InChIKey skeleton, plus a test that asserts no group straddles a fold and no drug attends to its own variants. Did you check whether the disease features matter? Yes, and they barely do: deleting them entirely costs 0.010 AUPRC, about a third of one fold's spread, because every disease appears in training and the model keeps a learned embedding for each. For the drug side, taking away the four written sources costs 0.157. That says nothing about a genuinely new disease, which this dataset has no split for. What would you do with another two weeks? Build the disease graph, and repeat the protocol experiment on a second benchmark to show the effect is not specific to this dataset.
