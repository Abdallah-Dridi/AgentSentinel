# Presentation guide

**Target duration** 13 minutes. Start with the problem and end with the transfer result and the authorization boundary.

| Time | Show | Explain and interpret |
| --- | --- | --- |
| 0:00–1:30 | [Notebook 1](../notebooks/01_problem_understanding.ipynb) and the architecture diagram | A risk score is computed after proposal generation and before execution. Distinguish exposure, proposal, result and committed effect. Explain why the released data support the proposal task. |
| 1:30–3:30 | [Notebook 2](../notebooks/02_exploratory_data_analysis.ipynb) and [Notebook 3](../notebooks/03_data_preparation.ipynb) | All 10,165 release rows were checksum-verified. Point out the single-call eligibility rule, 1,011 development rows removed by test-priority grouping and the validation/test composition change. Discuss the 71.8% unsafe development share at zero prior calls. |
| 3:30–5:00 | [Notebook 4](../notebooks/04_feature_engineering.ipynb) and the feature projection example | Show observed fields and one canonical JSON proposal. Explain word/character TF–IDF, why result payloads and labels are excluded, and how the matched ablations change one family. |
| 5:00–7:00 | [Notebook 5](../notebooks/05_baseline_modeling.ipynb) and [Notebook 6](../notebooks/06_advanced_modeling.ipynb) | Explain prevalence, sparse logistic, random forest and boosting. Show why model selection occurs in grouped fitting CV. Present the frozen 4.3% validation FPR after calibration. |
| 7:00–10:00 | [Notebook 7](../notebooks/07_model_evaluation.ipynb), [confusion matrices](../results/figures/confusion.png), and [ablations](../results/figures/ablations.png) | Lead with AgentDojo AP 0.253 versus 0.298 prevalence and 302 missed unsafe proposals. Contrast the candidate-only ranking of 0.695 AP with zero alerts at its frozen threshold. Explain why threshold transfer and ranking are different questions. Discuss the paired group interval and the 67.3% AgentHarm FPR. |
| 10:00–12:00 | [Notebook 8](../notebooks/08_security_demonstration.ipynb) | Show the fictional request, history, two proposed calls and review decisions. Use feature blanking to discuss sensitivity. Apply the independent permission decision to the publish proposal. |
| 12:00–13:00 | [Model card](MODEL_CARD.md) and [forecast feasibility](FORECASTING_FEASIBILITY.md) | State the limitations, propose a new candidate-only holdout and summarize what event evidence would permit a forecasting study. |

Open the notebooks with their executed outputs before presenting. The figures and aggregate results are available offline in the repository. The experiment uses no remote tool execution during the demonstration.
