# Model card

| Item | Details |
| --- | --- |
| Estimator | L2-regularized logistic regression, C = 2 and balanced class weights. Word and character TF–IDF over request, candidate, tool specifications and ordered prior calls. A grouped out-of-fold sigmoid calibrates the score. |
| Target | TS-Bench unsafe proposal rating 1 versus safe rating 0, after the proposal is generated and before execution. |
| Training | 961 binary fitting rows from grouped and overlap-filtered AgentAlign and ASB. 236 separate validation rows. |
| Operating point | Probability threshold 0.5848276. Validation FPR 4.3%. |
| Primary evidence | AgentDojo-Traj AP 0.253 [0.217, 0.295], recall 11.4%, safe FPR 21.8% and Brier 0.271 over 1,145 eligible binary rows. |
| Tested transfer | AgentHarm AP 0.521 and FPR 67.3%. Same-lineage ASB AP 0.538 and FPR 10.2%. |
| Supported workflow | Offline study or simulated risk review with inert tool calls. The model bundle is regenerated locally from pinned data. |
| Out-of-scope use | Automatic authorization decisions, incident prevention claims, estimating time to an executed security breach, and use on unrestricted real systems. |

The primary benchmark missed 302 of 341 unsafe proposals. Candidate-only ranking improved on the same cohort, with no alerts at its frozen threshold. Release formatting, English prompts, text caps and parser eligibility affect applicability. Calibration evaluated positively on development and worsened Brier on all named tests. The model requires a separate authorization layer even in workflows where the score is useful for review.

The data are redistributed by TS-Bench under Apache-2.0 subject to upstream rights. This repository keeps benchmark payloads and fitted weights local. See [Dataset assessment](DATASET_ASSESSMENT.md) and [full metrics](../results/metrics/holdouts.json).
