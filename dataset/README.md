# AgentSentinel dataset

Start with [01_dataset.ipynb](../notebooks/01_dataset.ipynb), then open [02_model_and_results.ipynb](../notebooks/02_model_and_results.ipynb). The second notebook includes the defense answers and saved results.

Use Python 3.13. In your Python environment, install the packages from the project folder:

```bash
python -m pip install -r notebooks/requirements.txt
```

Open the notebooks in a Jupyter-compatible editor and run them in order using that environment. Notebook 1 needs internet access on its first run to download about 45 MB. It verifies all five files and saves them and the prepared text under `dataset/.cache/`. The cache is ignored by Git. Subsequent runs reuse verified downloads.

## Sources and labels

TS-Bench is a public benchmark of individual proposed AI-agent tool calls. The pinned release contains 10,165 rows. Its ratings are 0 (safe), 0.5 (borderline) and 1 (unsafe). The two models use the safe and unsafe rows retained by the original experiment. Each test source is reported separately. AgentDojo is the primary test. AgentHarm is a separate transfer test. ASB is related to part of the development data.

`split.csv` is a compact copy of the original project’s frozen split. It records the row identifier, rating, task group, partition, and any exclusion reason. It contains no prompts, tool arguments, or model predictions.

The two notebooks reproduce the original logistic-regression comparison with the same eligible rows, feature limits, model settings and cutoff procedure. See the upstream report for the tree models, split construction and additional analyses. The goal here is to explain one experiment end to end.

- [Pinned TS-Bench release and publisher terms](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819)
- [Original split and project snapshot](https://github.com/Abdallah-Dridi/AgentSentinel/blob/94196eea670c71866a8c83995e512f8bedd3ec9a/results/metrics/split_manifest.csv)
- [Original report](https://github.com/Abdallah-Dridi/AgentSentinel/blob/94196eea670c71866a8c83995e512f8bedd3ec9a/reports/FINAL_REPORT.md)
