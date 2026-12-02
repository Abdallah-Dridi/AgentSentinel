"""Evaluate the fitted models on validation and benchmark holdouts."""

from joblib import load
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

from train import INPUT_NAMES, MODEL_PATH, load_data, risk_scores


EVALUATION_SETS = {
    "validation": "Validation",
    "AgentDojo-Traj": "AgentDojo",
    "AgentHarm-Traj": "AgentHarm",
    "ASB-Traj": "ASB",
}


def result_row(labels, scores, cutoff):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= cutoff, labels=[0, 1]).ravel()
    return {
        "AP": average_precision_score(labels, scores),
        "Precision": tp / (tp + fp) if tp + fp else np.nan,
        "Recall": tp / (tp + fn),
        "Safe proposals flagged": fp / (tn + fp),
        "Correct alerts": tp,
        "False alerts": fp,
        "Missed unsafe": fn,
        "Safe without alert": tn,
    }


def evaluate(data, bundle):
    results = []
    for partition, name in EVALUATION_SETS.items():
        rows = data[data["partition"] == partition]
        labels = rows["label"]
        for mode, title in INPUT_NAMES.items():
            scores = risk_scores(rows, mode, bundle["models"], bundle["calibration"])
            cutoff = bundle["cutoffs"][mode]
            results.append({
                "Dataset": name,
                "Model": title,
                "Baseline AP": float(labels.mean()),
                "Cutoff": cutoff,
                **result_row(labels, scores, cutoff),
            })
    return pd.DataFrame(results).set_index(["Dataset", "Model"])


def main():
    results = evaluate(load_data(), load(MODEL_PATH))
    print(results.to_string(float_format=lambda value: f"{value:.3f}", na_rep="N/A"))


if __name__ == "__main__":
    main()
