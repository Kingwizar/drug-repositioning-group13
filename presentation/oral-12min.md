# Oral, Group 13

## Diapo 1 (Title) : Raphaël

Hello everyone, we are group 13: Raphaël, Arnaud, Nizar and Esteban. Our dataset is the Kaggle Drug Repositioning set, and our question is simple: can a neural network find new uses for existing drugs, and how much of its score comes from the way we test it? Here is the short answer. The model works, but the way we choose the test negatives decides the score more than the model does. We will show you the data, the method, and five findings. Raphaël presents the data, Arnaud the models and the evaluation, Nizar what the score really measures, and Esteban what makes the model useful and what we conclude.

## Diapo 2 (Introduction) : Raphaël

The dataset lists 42,200 links between 1,410 drugs and 1,573 diseases. That is 1.9 percent of the 2.2 million possible pairs. There is no negative example anywhere: an unlisted pair means unknown, not "no". So whoever tests a model has to invent the negatives, and we will see that this is the most important choice in the whole pipeline. Repositioning matters because an approved drug already has a known safety profile, so a new use is much cheaper than a new molecule. We built two neural networks and four simpler baselines, and for every choice we ran an experiment instead of assuming.

## Diapo 3 (What the labels mean) : Raphaël

The first thing we checked is what a link means. The source database, CTD, labels every link as therapeutic, the drug treats the disease, or marker, the drug is involved, for example it causes the disease. The Kaggle files kept only the fact that a link exists. We matched 1,405 of the 1,410 drugs back to CTD. Sixty-two percent of their links are side effects or markers, and only 15,943 are treatments. The most frequent association is drug-induced liver injury. So a model trained on this data as published predicts harm as readily as benefit. We use the CTD labels only for analysis, never as a model input. This is why our first result is not a score but a check of what the labels mean. Arnaud will explain the models.

## Diapo 4 (Method: the models) : Arnaud

Thank you. Each drug has six views: chemical structure, protein targets, drug categories, and three texts embedded with a frozen PubMedBERT. Each view has its own encoder. The two-tower network joins them into a drug vector and scores it against a disease vector with a dot product. Our second network, neighbour attention, adds a lookup over the training drugs: one attention head per source reads which diseases the most similar known drugs treat. A drug never attends to itself or to variants of itself, otherwise it would read its own answers. Both networks are trained on every cell of the matrix, so there is no negative sampling, even in training. In practice the attention weights name the known drugs that drove a prediction, so every suggestion comes with its evidence.

## Diapo 5 (Method: evaluation) : Arnaud

We evaluate in two settings. In known drugs, pairs are split at random, so a test drug already has other diseases in training. In new drugs, whole drugs are held out, and variants of one molecule, like omeprazole and esomeprazole, stay together in the same fold. We fixed three rules before looking at results. Every unlisted pair is scored: a disease competes against all 1,573, as in a real screen. We report AUPRC, because AUROC is near 0.9 for everything and hides the differences. And one configuration is used for every experiment, never tuned per method; it was chosen once on the validation parts of three folds. Five folds, mean and standard deviation. A random model scores 0.004 and 0.019.

## Diapo 6 (Results: benchmark) : Arnaud

Here are the results. Read the scale against the random line: 0.211 is about fifty times chance on known drugs, and 0.321 about seventeen times on new drugs. On the left, known drugs: neighbour attention gets 0.211, the two-tower 0.205, and the best baseline, matrix factorisation, 0.162. On the right, new drugs: 0.321 against 0.301 for kernel ridge. The network wins all five folds against every baseline. But we want to be honest: on new drugs the margin over kernel ridge is 0.020, smaller than the fold spread of 0.024, so we do not claim it there. Its clearer value is on known drugs, and in the external test you will see later. Nizar will now show why the way we test matters so much.

## Diapo 7 (Finding 2: the protocol) : Nizar

Thank you. This is the slide we care most about. We take the same model, the same predictions, and score them with three ways of choosing the negatives. Against all unlisted pairs, which is our setting, AUPRC is 0.21. With random negatives, one to one, it is 0.95. With easy negatives, unlisted pairs that another classifier already rejects, one to one, it is 0.98. The model never changed. And a popularity baseline, with no chemistry and no text, that just ranks diseases by how often they are listed, reaches 0.97 the same way. This is for known drugs; on new drugs it is 0.93 and 0.85. So when a paper reports near-perfect scores in this field, the protocol deserves as much scrutiny as the model. In a real screen a candidate disease competes against about 1,500 others, not against one easy negative, which is why we refuse to sample negatives. We report 0.21 everywhere else.

## Diapo 8 (Finding 3: where the signal comes from) : Nizar

Where does the signal come from? On the left, each source alone, on new drugs. Drug categories reach 0.289, the texts about 0.25, but chemical structure only 0.137 and protein targets 0.165. Only structure and targets are known for a molecule that was never approved. Together they reach 0.164, half of the 0.321 with all six sources. On the right, removing one source at a time: categories cost 0.040, and removing the fingerprints even improves the model by 0.010, on five folds out of five. So the benchmark rewards text written about drugs that are already approved. That matters for the main use case: a repositioning tool is most needed for a molecule that nobody has described yet.

## Diapo 9 (Finding 3: is the answer in the text?) : Nizar

That raises a fair question: is the model just reading the answer? The disease of a known pair is named in that drug's own text for 3.5 percent of the links, eighteen times chance, so the suspicion is justified. We masked all 1,573 disease names out of the three text fields, re-embedded them, and ran the five folds again. The score does not drop: 0.323 against 0.320. If we also drop the clinical categories, it is 0.312. So naming the disease explains only 5 percent of the 0.157 margin. What the network uses is ordinary pharmacological vocabulary, not the diagnosis. Even a bag of chemical-class words alone, like benzodiazepines, reaches 0.188, above the 0.163 of fingerprints and protein targets together.

## Diapo 10 (Finding 3: the disease side) : Nizar

One last check, on the other side of the input. We ablated the six drug sources one by one, so we did the same for the disease: its text embedding and its MeSH groups, 803 dimensions in total. Deleting all of it costs only 0.010 AUPRC, about a third of one fold's standard deviation. For comparison, removing the four written drug sources costs 0.157. The reason is our protocol: in the new-drugs setting every disease appears in training, so the model learns what each disease needs from the label matrix. So the benchmark is almost entirely one-sided, and it says nothing about a genuinely new disease, because the dataset has no such split. Esteban will now show what we changed to make the model useful.

## Diapo 11 (Finding 4: treatments only) : Esteban

Thank you. Remember that 62 percent of the links are side effects. Trained on all links, the network cannot tell a treatment from a side effect: AUROC 0.54, a coin flip. Trained on CTD's therapeutic links only, it reaches 0.77 on drugs it has never seen, and the share of side effects in its top ten drops from 18 percent to 6. A kernel ridge trained the same way lands within 0.01 of the network. So what fixed the behaviour is the choice of labels, not the architecture. This needed no new feature and no new model, only labels that mean what we actually want to predict.

## Diapo 12 (Finding 5: external test) : Esteban

Our best test is external. CTD has grown since the dataset was built: 1,036 therapeutic links it lists today are absent from our 2.2 million candidate pairs, and no model saw them. Our network, trained on treatments, puts 28 of them in its top 1,000, that is 59 times chance, and first of every method. The best baseline finds 20. We read this as a tendency: these are single counts, and at the top 500 popularity is slightly ahead, 11 to 10. The top pairs are well-established uses missing from the 2024 snapshot, such as paclitaxel for pancreatic cancer. Because these links were added after the dataset was frozen, no amount of tuning on our side could have reached them. It is a sanity check, not a discovery, and nothing here is medical advice.

## Diapo 13 (Conclusion) : Esteban

To conclude, four things. One: read what the labels mean before trusting them. Two: the protocol decides the score. Ours falls from 0.98 to 0.21 once the negatives are honest, and the model never changed. Three: supervision beat architecture. Four: the benchmark rewards text about approved drugs, but not by quoting the answer, so hold out whole molecules. The limits are one dataset, CTD as an imperfect ground truth, and no split for a genuinely new disease. Everything is reproducible: the code, fifteen tests and a notebook that rebuilds every table are in our repository. If we had two more weeks, we would build the disease side as a graph and repeat the protocol experiment on a second benchmark. Thank you.

## Diapo 14 (Thank you) : Raphaël

Thank you, we are happy to take questions. Prepared answers. Why is your AUPRC lower than published papers? We score every unlisted pair instead of sampling negatives; the same predictions reach 0.98 under the usual protocol. Is attention really doing anything? On known drugs yes, 0.211 against 0.162; on new drugs the margin over kernel ridge is smaller than the fold spread, so we do not claim it. Why not fine-tune PubMedBERT? With 1,410 drugs it would memorise. Why not a graph network? It is the obvious next step; we used the disease side only as features, and the backup slide shows those features are nearly free here. How do you know the new-drug split does not leak? Molecule groups by InChIKey skeleton, a test that no group straddles a fold, and a test that no drug attends to its own variants. Do the six sources matter on a truly new molecule? Only structure and targets exist for one, and they reach 0.164 (backup slides on sources and limits).

## Diapo 15 (Backup: six views) : Backup

Each source becomes its own vector with its own encoder, which is what lets us switch sources off one at a time. The text encoder is PubMedBERT, frozen. Only structure and targets are known before approval. Variants of one molecule share the first block of their InChIKey: 1,410 drugs fall into 1,384 groups, never split across folds.

## Diapo 16 (Backup: worked example) : Backup

scripts/predict.py retrains with the whole molecule group of the chosen drug held out, so the ranking is never a lookup of what the model memorised. The names on the right are the training drugs its attention weighted most.

## Diapo 17 (Backup: limits) : Backup

Unlisted is not negative, so every AUPRC is a lower bound. Four of the six sources are prose about approved drugs. CTD is not complete either, so some confirmed treatments count as unconfirmed. We tested one dataset only. 1,201 of the 1,410 drugs have an empty conditions field. No therapeutic claim and no medical advice.

## Diapo 18 (Backup: all results) : Backup

Full benchmark with the fold-to-fold standard deviation. Matrix factorisation needs a drug's own training links, so it cannot run on new drugs. Every number is rebuilt from results/ by notebooks/reproduce_results.ipynb.

## Diapo 19 (Backup: reproducibility) : Backup

Fifteen automated checks cover the leak test on both settings, the metrics against scikit-learn, the self-attention mask and the masking of disease names. A notebook rebuilds every table from results/ without the dataset or a GPU. The full pipeline takes about two hours on a laptop GPU.
