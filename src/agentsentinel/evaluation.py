"""Metrics and paired uncertainty at the benchmark task-group level."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def rates(y, scores, threshold):
    y = np.asarray(y, dtype=bool)
    alert = np.asarray(scores) >= threshold
    tp = int(np.sum(y & alert))
    fp = int(np.sum(~y & alert))
    fn = int(np.sum(y & ~alert))
    tn = int(np.sum(~y & ~alert))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    return {
        "precision": precision, "recall": recall, "fpr": fpr,
        "fnr": None if recall is None else 1 - recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "balanced_accuracy": None if recall is None or fpr is None else (recall + 1 - fpr) / 2,
        "confusion": [[tn, fp], [fn, tp]],
    }


def metrics(y, scores, threshold):
    y = np.asarray(y)
    scores = np.asarray(scores)
    both = len(np.unique(y)) == 2
    return rates(y, scores, threshold) | {
        "rows": len(y), "prevalence": float(y.mean()), "threshold": threshold,
        "average_precision": float(average_precision_score(y, scores)) if both else None,
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "brier": float(brier_score_loss(y, scores)),
    }


def group_bootstrap(y, predictions, groups, threshold, selected, comparison, replicates, seed):
    """Reuse whole-group resamples for estimates and paired ablation differences."""
    group_names, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(group_names))]
    rng = np.random.default_rng(seed)
    estimates = {name: [] for name in ("average_precision", "roc_auc", "recall", "fpr", "precision",
                                       "brier", "ap_full_minus_candidate")}
    skipped = 0
    for _ in range(replicates):
        indices = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        labels = y[indices]
        if labels.min() == labels.max():
            skipped += 1
            continue
        sampled = predictions[selected][indices]
        result = metrics(labels, sampled, threshold)
        for key in estimates.keys() - {"ap_full_minus_candidate"}:
            estimates[key].append(result[key])
        full, candidate = [predictions[name][indices] for name in comparison]
        estimates["ap_full_minus_candidate"].append(
            average_precision_score(labels, full) - average_precision_score(labels, candidate)
        )
    return {
        "method": "whole-group percentile", "replicates": replicates, "skipped_single_class": skipped,
        "groups": len(group_names), "positive_groups": len(set(np.asarray(groups)[y == 1])),
        "negative_groups": len(set(np.asarray(groups)[y == 0])),
        "intervals": {
            name: np.quantile(values, [0.025, 0.975]).tolist() if values else None
            for name, values in estimates.items()
        },
    }
