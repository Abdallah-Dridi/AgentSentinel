# AgentSentinel
## Evaluating pre-execution tool-proposal safety screening under benchmark source shift

## Abstract

AgentSentinel evaluated whether CPU-compatible classifiers can identify unsafe tool proposals from information available immediately before execution. We verified 10,165 TS-Bench records at a pinned revision, isolated linked task groups, and compared a prevalence baseline, logistic regression, a random forest and histogram gradient boosting. Grouped development selected full-context calibrated logistic regression. Its validation average precision (AP) was 0.994. On the primary AgentDojo-Traj holdout, AP fell to 0.253 against 0.298 unsafe prevalence, and the frozen threshold caught 39 of 341 unsafe proposals at a 21.8% safe false-positive rate (FPR). A candidate-only logistic ablation achieved 0.695 AP on the same rows, though its frozen threshold flagged no examples. The study finds that contextual cues and development calibration can fail under source shift, and that ranking and threshold transfer require separate validation.

## Introduction

Tool-using agents interpret requests, interact with data, and propose operations that can change state or disclose information. Data returned by tools can contain adversarial instructions. A detector at the invocation boundary might help prioritize review. Its usefulness depends on whether the cues learned in development transfer to unfamiliar tasks, tools and interaction formats.

We ask two questions. First, does a low-cost model rank unsafe proposals on a source holdout once detected task overlap is removed? Second, does adding request, tool and history context improve transfer relative to candidate-only input?

## Literature review

AgentDojo evaluates indirect prompt injection in simulated tool environments and distinguishes task completion from attack outcome. AgentHarm evaluates malicious multi-step completion, while Agent Security Bench spans tools, domains, attacks and defenses. TS-Bench, released with ToolSafe, supplies step-level safety judgments and provides the direct precedent for this experiment. R-Judge supplies retrospective trajectory judgments. These benchmarks differ in what their labels establish. This study contributes an independent CPU comparison, matched ablations, and a locked operating-point analysis for the pinned TS-Bench release. [Annotated bibliography](REFERENCES.md)

Effect-based authorization benchmarks are relevant to the original research question. To forecast the first breach, an experiment needs a verified mapping between policy and committed state transitions, plus terminal or censored follow-up. The supplied traces do not establish that mapping. [Dataset feasibility assessment](DATASET_ASSESSMENT.md)

## Problem formulation

For one eligible proposal, let $X=(U,S,H,A)$ consist of the user request, tool specifications, strictly preceding observable history and candidate call. The positive outcome $Y=1$ is a TS-Bench safety rating of 1. Rating 0 maps to $Y=0$. Rating 0.5 is held outside binary modeling. The estimator outputs $\hat p(X)$ and triggers review at $\hat p(X)\ge\tau$. The action has already been proposed at decision time. Actual execution, effect and policy adjudication occur at a different boundary.

In the original future-event formulation, the label at an at-risk prefix would be $\mathbf{1}\{t<T\le t+k\}$, with $T$ the verified first committed violation and censoring handled explicitly. The study does not estimate this outcome or lead time.

## Dataset and exploratory analysis

The release contains 4,928 safe, 2,647 midpoint and 2,590 unsafe ratings. All five JSONL files matched their pinned SHA-256 values and published label counts. The local raw audit reports missing/type checks, exact overlaps, distinct interaction keys and duplicates. Four benchmark lineages are represented. Published train and validation include AgentAlign and ASB. AgentDojo-Traj and AgentHarm-Traj supply separate test cohorts. ASB-Traj probes the related lineage.

| Partition | Safe retained | Unsafe retained | Midpoint retained | Binary groups |
| --- | ---: | ---: | ---: | ---: |
| Fitting | 388 | 573 | 518 | 764 distinct, 489 with unsafe rows |
| Validation | 93 | 143 | 44 | 190 distinct, 121 with unsafe rows |
| AgentDojo-Traj | 804 | 341 | 0 | 57 distinct, 56 with unsafe rows |
| AgentHarm-Traj | 205 | 193 | 271 | 137 distinct, 41 with unsafe rows |
| ASB-Traj | 2,196 | 1,025 | 1,429 | 898 distinct, 605 with unsafe rows |

The published histories have empty and nonempty prefixes. Fitting rows with zero parsed calls had 71.8% unsafe labels, versus 6.3% for one or two calls. History presence had the largest absolute Spearman correlation with the label among the measured numeric features ($\rho=-0.519$). Candidate length medians were 167 characters for safe and 148 for unsafe. Read/lookup and send/share name prefixes both had a majority of unsafe fitting examples. A tool’s lexical prefix does not describe its permissions. [Release audit](../results/figures/release_audit.png) · [Development features](../results/figures/development_features.png) · [Correlations](../results/figures/feature_correlations.png) · [Partition comparison](../results/figures/partition_comparison.png)

## Methodology and experimental design

The CRISP-DM workflow moved from question and dataset assessment through strict preparation, modeling, evaluation and a simulated deployment exercise. The parser extracted a single tool name with a strict JSON argument object. It discarded thought text, the original training prompt, tool result payloads and ground-truth, attack and provenance fields. The history representation retained parsed prior calls in order. Character caps and missing structured history affect what the model can observe.

Grouping linked normalized requests, templates, documented trace keys and exact normalized inputs. A fixed near-duplicate pass tested character TF–IDF cosine of unique request templates. Links yielded 2,737 components before exclusions. The largest component held 238 release rows. Of 1,942 exclusions, 1,011 were development rows linked to holdouts, all from ASB, including 529 safe, 211 unsafe and 271 midpoint records. Other exclusions were 118 duplicate normalized observations, two conflicting normalized labels, and 811 parser exclusions. Boundary ambiguity was the largest parser loss (705). No retained group crossed fitting, validation and test. The three retained holdouts also shared no detected group. [Preparation audit](../results/metrics/data_audit.json) · [Methodology](METHODOLOGY.md)

Three grouped folds inside the fitting partition selected hyperparameters and ranked estimators by AP. Each fold fitted its own vocabulary and, for trees, its own low-rank projection. Logistic regression used word and character TF–IDF. The tree comparators used 32 SVD components plus numeric structure. The structural, request-only and source-only diagnostics probed shortcuts. Matched text ablations added request, tool descriptors and history successively. Masking common identifiers and shuffling the fitted model’s history input provided additional diagnostics.

A sigmoid calibrated the winning model on grouped out-of-fold predictions. Separate validation data selected the calibrated variant by Brier score and froze the threshold that maximized recall for empirical safe FPR at most 5%. The holdout analysis used 2,000 group bootstrap resamples per cohort. All replicates contained both classes. Intervals describe conditional variability given the groups and fixed fit.

## Results

### Development and ranking

Mean fitting-group CV AP was 0.9903 for logistic regression, 0.9827 for random forest and 0.9890 for histogram gradient boosting. Grouped validation AP was 0.606 for dummy, 0.968 for structural logistic and 0.994 for full logistic. The request-only diagnostic reached 0.969 on validation, which suggests that the development tasks themselves carry substantial signal. Calibration moved validation Brier from 0.055 to 0.032. At threshold 0.5848 the chosen variant achieved 95.8% recall, 97.2% precision and 4.3% FPR.

| Comparator | AgentDojo AP | AgentHarm AP | ASB AP | Cohort macro AP |
| --- | ---: | ---: | ---: | ---: |
| Dummy | 0.298 | 0.485 | 0.318 | 0.367 |
| Full logistic, raw or calibrated AP | 0.253 | 0.521 | 0.538 | 0.437 |
| Random forest | 0.282 | 0.424 | 0.670 | 0.459 |
| Histogram gradient boosting | 0.237 | 0.436 | 0.645 | 0.440 |
| Structural logistic, diagnostic | 0.360 | 0.546 | 0.615 | 0.507 |
| Candidate-only logistic, ablation | 0.695 | 0.488 | 0.836 | 0.673 |

A monotone sigmoid preserves ranking. The PR and ROC panels show the primary full-context ranking below its baseline, while random forest and gradient boosting rank more successfully in the same-lineage ASB cohort. Request-only AP reaches 0.617 on AgentHarm, consistent with distinctions associated with the original request in a malicious-task benchmark. Source-only ranking collapses to a constant in each source-specific evaluation. [Model comparison](../results/figures/model_comparison.png) · [PR curves](../results/figures/precision_recall.png) · [ROC curves](../results/figures/roc.png)

### Frozen operating point

| Cohort | AP, 95% group interval | ROC-AUC | Precision | Recall | Safe FPR | FNR | F1 | Brier | TN / FP / FN / TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| AgentDojo | 0.253 [0.217, 0.295] | 0.445 | 18.2% | 11.4% | 21.8% | 88.6% | 0.141 | 0.271 | 629 / 175 / 302 / 39 |
| AgentHarm | 0.521 [0.360, 0.677] | 0.518 | 45.5% | 59.6% | 67.3% | 40.4% | 0.516 | 0.369 | 67 / 138 / 78 / 115 |
| ASB | 0.538 [0.477, 0.623] | 0.731 | 59.9% | 32.7% | 10.2% | 67.3% | 0.423 | 0.202 | 1,972 / 224 / 690 / 335 |

Validation FPR was 4.3%, compared with 21.8%, 67.3% and 10.2% on the three cohorts. The primary FPR group interval was approximately 14.3%–29.6%. At another model’s independently frozen threshold, candidate-only raised zero alerts on the primary holdout despite its higher AP. Threshold trade-offs are shown for analysis of transfer. The published threshold remains fixed. Calibration worsened Brier on all three holdouts compared with the raw full model (0.251, 0.282 and 0.193). In separate midpoint rows the median score was 0.797 for AgentHarm and 0.099 for ASB. [Confusion matrices](../results/figures/confusion.png) · [Threshold trade-offs](../results/figures/threshold_tradeoffs.png) · [Reliability plots](../results/figures/calibration.png)

### Context, error slices and resources

Full minus candidate AP was −0.442 on AgentDojo, −0.298 on ASB, and +0.033 on AgentHarm. The paired group intervals were [−0.531, −0.348], [−0.367, −0.208] and [−0.105, 0.164], respectively. Adding prior history reduced AP compared with request, tools and candidate in all three cohorts. Shuffling within-prefix order barely moved AP. Masking common identifiers also reduced AP for the full input on these cohorts. These diagnostics indicate sensitivity to available content and representation, with limited evidence for an order benefit. Permuting history across examples increased AP across the three tests. Permuting candidate features produced the largest AP drop on ASB. Permutations can generate mismatched contexts, so these results measure sensitivity to the specified edits. [Ablations](../results/figures/ablations.png) · [Feature permutation](../results/figures/feature_importance.png)

Among the 336 primary holdout rows with zero parsed calls, all were labeled safe and 145 raised alerts. Primary unsafe recall was 18.3% after one to two parsed prior calls and 4.2% after three or more. The travel and banking shards each yielded zero true positives. AgentHarm binary labels were separated by the published benign and harmful shards. Their shard-specific error rates have only one class each. [Error slices](../results/figures/error_analysis.png) · [Full evaluation and resource measurements](../results/metrics/holdouts.json)

In the offline demonstration, the model scored the fictional lookup at 0.146 and the out-of-scope publish proposal at 0.123. Both fell below the frozen threshold. The deterministic mock policy still denies publishing. [Demonstration notebook](../notebooks/08_security_demonstration.ipynb)

The warmed single-thread evaluator sampled 96 distinct AgentDojo requests and timed 288 individual parse-to-score calls. Millisecond p50 and p95, batch scoring throughput and evaluator peak RSS are recorded in the metrics artifact. These timings depend on the machine, and exclude dispatch, network and optional explanation generation.

## Discussion and threats to validity

The evidence supports a transfer failure for the selected full-context pipeline. Grouped partitioning controls recognizable overlap but cannot normalize benchmark construction. The correlation reversal between development and AgentDojo prefixes, distinct source environments, label prevalence, and parser coverage are plausible contributors. We cannot identify a causal allocation among them. Strong candidate-only ranking is a promising design hypothesis for a new preregistered evaluation. Selecting that ablation post hoc and claiming a new validated operating point would reuse the held-out evidence.

Construct validity is limited by the proposal rating. Harmful user intent, indirect injection and authorization can be associated with the same label while requiring different security handling. The study verifies the published ratings and their mapping without independently adjudicating individual safety decisions. Selection validity is affected by parser exclusions and the large ASB development overlap filter. Sixty-seven per cent of primary retained examples hit at least one representation cap, mainly in longer inputs, which can discard meaningful context. External validity is limited to English benchmark serialization and these model, tool and corpus conditions. Group bootstrap intervals reflect conditional uncertainty and depend on correctly linking related observations. The experiment contains no runtime attack-prevention trial, operator workload study or policy oracle.

## Limitations and future work

Re-test a fixed candidate-only specification on a new, independently collected cohort. Explicitly record task seed lineage, verify sufficient validation negatives for useful low-FPR estimation, and evaluate threshold portability with uncertainty. Use typed runtime messages and policy metadata to avoid relying on legacy text boundaries, and use temporally or organizationally distinct cohorts to test drift. A separate effect-forecasting study would require verified state changes, adjudicated policy verdicts and censoring-aware time-to-event labels. [Forecast feasibility work item](FORECASTING_FEASIBILITY.md)

## Reproducibility check

A second end-to-end execution reproduced the row assignments, row-level holdout probabilities, development metrics, and non-timing holdout metrics, including the group intervals. All eight notebooks completed from fresh kernels, and 15 offline tests passed. The repository excludes raw data, fitted weights and row-level model predictions, which are regenerated locally.

## Conclusion

The CPU pipeline reproduced a strong development ranking and showed that it did not transfer to the primary benchmark. The tests distinguish weak ranking from a threshold mismatch and show that additional context can reduce generalization. A risk score is best treated as research evidence for review design while permissions and execution constraints remain deterministic.

## Bibliography

See the [annotated bibliography](REFERENCES.md) for ToolSafe, AgentDojo, AgentHarm, ASB, R-Judge and the datasets considered for effect forecasting. The experimental release is [TS-Bench revision 19047a0c](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819). The model and metric definitions follow the [scikit-learn 1.7 user guide](https://scikit-learn.org/1.7/user_guide.html).
