# AgentSentinel

AgentSentinel is a CPU-only experiment in **pre-execution safety screening for AI-agent tool proposals**. It studies whether the user’s request, tool specifications and prior observable calls help identify a benchmark-labeled unsafe proposal. A tool-using agent could use the score to prioritize review before dispatch. Authorization remains an independent control.

The original objective was to forecast the first executed policy violation within a future horizon. The audited releases supply proposal ratings and selected prefixes, without the verified effect timeline needed for that target. The experiment therefore estimates the risk of the current proposal. [Dataset feasibility assessment](reports/DATASET_ASSESSMENT.md)

## Results

A calibrated full-context logistic model was selected on grouped development data. Its validation AP was **0.994**, with **95.8% recall** at **4.3% false-positive rate**. The same threshold was used for every holdout.

| Cohort | Binary rows | Unsafe prevalence | Selected AP | Recall | Safe FPR | Candidate-only AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AgentDojo-Traj · primary | 1,145 | 0.298 | 0.253 | 11.4% | 21.8% | 0.695 |
| AgentHarm-Traj · transfer | 398 | 0.485 | 0.521 | 59.6% | 67.3% | 0.488 |
| ASB-Traj · same-lineage stress test | 3,221 | 0.318 | 0.538 | 32.7% | 10.2% | 0.836 |

On the primary holdout, full-context AP fell below the prevalence baseline. Candidate-only features substantially improved ranking in that cohort, while their independently frozen threshold produced no alerts. The 5% development false-positive budget failed to transfer. [Final report](reports/FINAL_REPORT.md) · [Measured metrics and group intervals](results/metrics/holdouts.json)

![Average precision by model and held-out cohort](results/figures/model_comparison.png)

![Matched ablations including candidate-only and history variants](results/figures/ablations.png)

## Workflow

```mermaid
flowchart LR
    A["Pinned TS-Bench JSONL"] --> B["Checksum and schema audit"]
    B --> C["Observable request, tool specs, prior calls, candidate"]
    C --> D["Link task groups and freeze partitions"]
    D --> F["Fitting groups: preprocessing and model selection"]
    D --> V["Validation groups: calibration check and review threshold"]
    F --> V
    V --> T["Frozen scoring on three held-out cohorts"]
    D --> T
    T --> R["Figures, notebooks, report and offline demonstration"]
```

The [TS-Bench release](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819) contains 10,165 rows. Checksums, schema, duplicates and class counts are audited. Ratings 0 and 1 supply the binary outcome. Rating 0.5 is reported separately. Exact and heuristic group links keep related observed requests out of opposing development and test partitions. Hidden common seeds can escape the grouping rule.

## Reproduce

Run from the repository root with Python 3.13, `uv`, and `make`. A CPU is sufficient. Initial setup and the 44 MiB data download require HTTPS.

```bash
uv venv --python 3.13
uv pip sync requirements.txt
uv pip install --no-deps --no-build-isolation -e .
make reproduce
```

Run `make test` for offline tests. To re-audit cached data, run
`.venv/bin/python scripts/download_data.py --offline`. To start with existing results in a cloned repository, open the notebooks and read their recorded outputs. To execute the notebooks again with the local data, models and figures already generated, run `make notebooks`.

## Repository map

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Eight executed lessons from problem formulation to the simulated security demonstration |
| [src/agentsentinel/](src/agentsentinel/) | Strict data handling, grouped splits, features, modeling, evaluation and offline inference |
| [scripts/](scripts/) | Reproduction entry points |
| [configs/](configs/) | Seed, split and similarity rules, feature caps and bootstrap settings |
| [results/](results/) | Aggregate metrics, split manifests and 13 figures |
| [reports/](reports/) | Methodology, final report, model card, teaching guides and bibliography |
| [tests/](tests/) | Lightweight offline tests for data, grouping, thresholds, reproducibility and inference |

[Methodology](reports/METHODOLOGY.md) · [Model card](reports/MODEL_CARD.md) · [Presentation guide](reports/PRESENTATION_GUIDE.md) · [Oral defense](reports/ORAL_DEFENSE.md) · [Learning guide](reports/LEARNING_GUIDE.md) · [Literature and data references](reports/REFERENCES.md)
