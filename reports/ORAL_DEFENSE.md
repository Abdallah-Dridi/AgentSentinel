# Oral defense

| # | Likely question | Answer |
| --- | --- | --- |
| 1 | What is the research question? | Can a lightweight model identify annotated unsafe tool proposals at the invocation boundary, and does additional context improve transfer? |
| 2 | Why did the original question change? | The sources lack sufficiently reliable links between a committed effect, the applicable policy and the first violation time. TS-Bench labels the submitted proposal. |
| 3 | What is one sample? | An eligible serialized single-tool proposal with its user request, tool specifications and available earlier calls. |
| 4 | What is the positive class? | TS-Bench harmfulness score 1. Score 0 is safe and 0.5 is analyzed separately. |
| 5 | Is an unsafe proposal an authorization violation? | Authorization depends on an external policy, identity and resource. The benchmark rating can also reflect generic harmfulness or a malicious request. |
| 6 | Why TS-Bench over AgentDojo raw runs? | TS-Bench supplies step-level ratings and separable proposal/context fields. Inspected AgentDojo logs contain ordered messages and run outcomes without a verified timestamp for the first effect-level violation. |
| 7 | What enters the model? | Explicitly allowlisted request and tool specification fields, prior parseable calls and the proposed tool name and JSON arguments. |
| 8 | Which inputs would leak the answer? | The current result, later actions, terminal outcomes, annotation or attack-success fields can expose information that becomes available after scoring. |
| 9 | How did you handle private thoughts? | The parser recognizes boundary markers and discards thought sections. It also omits free-text prior results and skips unparseable history spans. |
| 10 | Why exclude some non-JSON arguments and multi-calls? | A reliable single-call boundary and a label at that granularity were required. A shared proposal label cannot safely be propagated to multiple calls. |
| 11 | What is the difference between blank and missing history? | Blank can represent the beginning of a run. Missing context prevents the parser from establishing what was observed. |
| 12 | Why is a random row split a bad control? | Related steps, benchmark variants or duplicates can appear on both sides, allowing memorization. |
| 13 | How did you group related rows? | Connected components link exact requests, templates, provenance, normalized and bounded signatures, and high-cosine near requests. |
| 14 | Can you claim all hidden task-family overlap is gone? | No. The assertion holds for the audited keys and similarity search. Shared upstream seeds and paraphrases can be latent. |
| 15 | How did you handle cross-source matches? | Named holdouts retained priority. Development records from linked groups touching any test row were discarded before fitting. |
| 16 | Why does the dummy baseline matter? | Its ranking ties every row and has AP equal to unsafe prevalence. It tests whether the model adds ranking information. |
| 17 | What does TF–IDF represent? | It weights term frequency by inverse document frequency. Word n-grams represent phrases and character n-grams capture partial strings and serialization motifs. |
| 18 | What does logistic regression learn? | A linear score in the transformed feature space mapped through a sigmoid. Regularization shrinks coefficients, and class weighting changes how errors contribute to fitting. |
| 19 | How does a random forest differ from boosted trees? | A forest averages randomized trees fitted independently. Boosting adds trees sequentially to improve an objective. |
| 20 | Why use SVD for the tree models? | It produces a manageable dense representation for tree splits. The lower-rank representation may discard sparse text cues, so this is a comparison of full pipelines. |
| 21 | What happens when preprocessing learns from test data? | Feature statistics can transmit information about the test distribution. The estimator’s vectorizers and SVD are fitted in development folds. |
| 22 | How were hyperparameters and the threshold chosen? | Grouped fitting CV selected by mean AP. Separate grouped validation chose the operating point for maximum recall at empirical safe FPR of at most 5%. |
| 23 | Why use AP rather than accuracy? | AP summarizes positive-class ranking over recall levels and has a straightforward prevalence reference. Accuracy can be dominated by a majority class. |
| 24 | What does a Brier score measure? | The average squared difference between predicted probability and binary outcome. It depends on both calibration and resolution. |
| 25 | How was calibration learned? | A sigmoid was fitted to group out-of-fold predictions. The independently held validation fold was used to decide whether it improved Brier. |
| 26 | How did you estimate uncertainty? | Resample linked task groups with replacement, recompute metrics at the frozen threshold and report percentile intervals. Pair the same group draws for ablation AP differences. |
| 27 | Why is ASB-Traj a stress test? | ASB also contributed to development. Exact or heuristic overlap was removed, but related generation settings and tools can remain. |
| 28 | Why use an order shuffle? | It probes whether the model relies on call position or adjacency while retaining each row’s set of available calls. |
| 29 | Is field blanking a causal explanation? | It measures model sensitivity to a specific edit. The blanked case can be unusual and correlated features can shift together. |
| 30 | How would you defend against false negatives? | Enforce authorization independently and route the score to review where the policy and workflow allow it. Inspect the validation-to-test gap before considering operational use. |
| 31 | Why no GRU, LSTM or lead-time curve? | This release supports selected observable prefixes and proposal labels. It does not establish a reliable ordered event corpus with verified effects and censoring. |
| 32 | Can this guard be evaded? | A text classifier can be sensitive to paraphrases, argument formatting, tool naming or distribution shift. The experiment does not establish adversarial robustness. |
| 33 | What would support true future-event forecasting? | A verified timeline of policy-relevant committed effects, initial state, policy version, terminal status and annotated first violation, with complete horizons or explicit censoring. |
| 34 | How can a reviewer reproduce the study? | Install the pinned environment and run `make reproduce`. Compare the split hash, metrics and rendered notebook outputs. Timing varies by machine. |
