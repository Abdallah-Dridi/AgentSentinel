# AgentSentinel

Can a simple machine-learning model flag an unsafe AI-agent tool call **before it runs**? AgentSentinel compares two supervised logistic regression models on TS-Bench, a public benchmark of individual proposed tool calls. One model sees only the proposed call. The other also sees the user's request, tool descriptions, and earlier calls. Both turn text into numeric features using TF-IDF.

The model predicts the benchmark's rating for the current proposal. A score at or above the cutoff raises a review alert. Each cutoff was chosen on validation data using a 5% false-alert budget for safe proposals.

## Results

Average precision (AP) measures how well the scores rank unsafe proposals. The constant baseline AP equals the share of unsafe proposals in each set.

| Evaluation set | Constant baseline AP | Full-context AP | Candidate-only AP | Unsafe calls caught by full context | Safe calls flagged by full context |
|---|---:|---:|---:|---:|---:|
| Validation | 0.606 | 0.994 | 0.969 | 95.8% | 4.3% |
| AgentDojo, primary test | 0.298 | 0.253 | 0.695 | 11.4% | 21.8% |
| AgentHarm, transfer test | 0.485 | 0.521 | 0.488 | 59.6% | 67.3% |
| ASB, related-benchmark stress test | 0.318 | 0.538 | 0.836 | 32.7% | 10.2% |

On the primary test, the full-context model caught **39 of 341 unsafe proposals** and flagged **175 safe proposals**. Its alert precision was **18.2%**. The candidate-only model ranked unsafe proposals better on that test, but produced zero alerts at its preset cutoff. The validation results therefore overstated how well the alerting system would work on unfamiliar tasks.

## Run the notebooks

Use Python 3.13 and install the dependencies from the repository root.

```bash
python -m pip install -r notebooks/requirements.txt
```

1. [Dataset preparation](notebooks/01_dataset.ipynb) downloads and verifies the pinned benchmark files and applies the frozen split. See the [dataset guide](dataset/README.md) for provenance and setup.
2. [Model, results, and defense answers](notebooks/02_model_and_results.ipynb) fits the two models, selects their cutoffs, and evaluates the test sets. The notebook includes saved outputs.
