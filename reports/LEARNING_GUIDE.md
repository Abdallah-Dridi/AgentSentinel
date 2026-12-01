# Learning guide

Work through the notebooks in order. Reproduce the supplied experiment once and keep its artifact hashes before trying alternatives.

| Stage | What to understand | Exercise |
| --- | --- | --- |
| 1. Python and data | Dictionaries, JSONL, strict parsing, Python environments and tests | Write five inert JSONL rows. Confirm duplicate keys, missing scores and invalid labels fail with useful locations. |
| 2. Research design | Supervised labels, exposure, unsafe proposals, committed effects and censoring | Draw one timeline of a rejected proposal and one where an effect is recorded. Identify the latest observable input for each prediction task. |
| 3. Exploratory analysis | Prevalence, conditional rates, correlation, missingness and selection bias | Rebuild the label count plot from the audit. Compare unsafe proportions by parsed prefix length and explain why the comparison is descriptive. |
| 4. Grouped data | Provenance, duplicate leakage and disjoint components | Construct a fixture with two versions of the same request and opposite scores. Verify grouping, test priority and conflict quarantine where normalized contexts match. |
| 5. Representations | TF–IDF, cosine similarity, structural features and truncation | Compute word IDF for a three-document corpus by hand. Recover the same values with scikit-learn and inspect the vocabulary. |
| 6. Baselines | Sigmoid, cross-entropy, class weights and L2 regularization | Write a prevalence-only predictor. Vary logistic regression's C on grouped development folds and plot fit and fold AP. |
| 7. Ensembles | Decision trees, bagging, boosting and low-rank projection | Compare a shallow tree, the forest and boosted trees with the same folds. Explain the bias/variance trade-off and why SVD must be fitted inside CV. |
| 8. Evaluation | Ranking, confusion rates, calibration and resampling | Use a six-row toy example to compute AP, Brier and a 5% FPR threshold by hand. Put two rows in one group and compare row and group bootstrap assumptions. |
| 9. Applied security | Data provenance, authorization, indirect prompt injection and distribution shift | Score two fictional proposals that share a tool but differ in permissions. Apply a deterministic policy independently and explain any score mismatch. |

## Rebuild the project in five tasks

1. Reproduce `make download` and compare every checksum with `results/metrics/data_audit.json`.
2. Implement a loader from the four observable fields, make the parser tests pass and inspect exact versus heuristic group links before creating any split.
3. Rebuild the dummy and sparse logistic pipelines. Confirm group separation and implement tuning with a train-fitted vectorizer.
4. Calculate the validation operating point by sorting unique scores with all ties grouped together. Test that recomputing it on a cohort would contaminate the claimed fixed-threshold evaluation.
5. On a new development-only branch, compare a feature family change, such as stronger identifier normalization, with a predeclared hypothesis. Record the change without using the published test results to select a new winner.

For a final independent exercise, specify how to collect verifiable policy, state and terminal event logs for effect forecasting. Decide in advance which observations are censored and show how inconsistent verdicts would be adjudicated.
