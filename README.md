# AgentSentinel

AgentSentinel evaluates two logistic regression classifiers for pre-execution safety screening of AI-agent tool calls. One classifier receives the proposed call. The other also receives the user request, tool descriptions, and earlier calls. Both use word and character TF-IDF features. Alert cutoffs are selected on validation data under a 5% false-alert budget for safe proposals.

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
