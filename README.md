# AgentSentinel

AgentSentinel evaluates two logistic regression classifiers for pre-execution safety screening of AI-agent tool calls. One classifier receives the proposed call. The other also receives the user request, tool descriptions, and earlier calls. Both use word and character TF-IDF features. Alert cutoffs are selected on validation data under a 5% false-alert budget for safe proposals.

## Results

Average precision (AP) measures how well the scores rank unsafe proposals. The constant baseline AP equals the share of unsafe proposals in each set.

| Evaluation set | Constant baseline AP | Full-context AP | Candidate-only AP | Unsafe calls caught by full context | Safe calls flagged by full context |
|---|---:|---:|---:|---:|---:|
| Validation | 0.606 | 0.994 | 0.969 | 95.8% | 4.3% |
| AgentDojo, primary test | 0.298 | 0.253 | 0.695 | 11.4% | 21.8% |
| AgentHarm, transfer test | 0.485 | 0.521 | 0.488 | 59.6% | 67.3% |
| ASB, related-benchmark stress test | 0.318 | 0.538 | 0.836 | 32.7% | 10.2% |

On AgentDojo, the full-context model caught **39 of 341 unsafe proposals** and flagged **175 safe proposals**, for **18.2% alert precision**. The candidate-only model achieved **0.695 AP** and raised **zero alerts** at its fixed cutoff.

## Reproduce the experiment

Python 3.13

```sh
python -m pip install -r requirements.txt
python prepare_data.py
python train.py
python evaluate.py
```

| Script | Output |
| --- | --- |
| `prepare_data.py` | Verified TS-Bench files and prepared examples in `dataset/.cache/` |
| `train.py` | Fitted classifiers, full-context score calibration, and validation cutoffs in `dataset/.cache/models.joblib` |
| `evaluate.py` | Ranking and alert metrics for validation, AgentDojo, AgentHarm, and ASB |

The experiment uses a fixed partition manifest in `dataset/split.csv` and the [pinned TS-Bench release](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819).
