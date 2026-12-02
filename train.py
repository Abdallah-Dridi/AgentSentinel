"""Fit both classifiers and select their alert cutoffs on validation data."""

from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from prepare_data import CACHE, PREPARED_PATH


MODEL_PATH = CACHE / "models.joblib"
INPUT_NAMES = {"full_context": "Full context", "candidate_only": "Candidate only"}
SEED = 42
CV_FOLDS = 3
SAFE_ALERT_BUDGET = 0.05


def load_data():
    data = pd.read_json(PREPARED_PATH, lines=True)
    if not data["label"].isin([0, 1]).all():
        raise ValueError("Prepared data contains non-binary labels.")
    if not data.groupby("group")["partition"].nunique().eq(1).all():
        raise ValueError("A task group crosses partitions.")
    return data


def build_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=14000)),
    ])
    classifier = LogisticRegression(
        C=2.0, class_weight="balanced", solver="liblinear", max_iter=1500, random_state=SEED
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def log_odds(scores):
    probabilities = np.clip(np.asarray(scores), 1e-6, 1 - 1e-6)
    return (np.log(probabilities) - np.log1p(-probabilities)).reshape(-1, 1)


def fit_models(training):
    labels = training["label"].to_numpy()
    full_text = training["full_context"].tolist()
    groups = training["group"].tolist()
    folds = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    cv = list(folds.split(full_text, labels, groups))

    full_model = build_model()
    candidate_model = build_model()
    with threadpool_limits(limits=1):
        out_of_fold = cross_val_predict(full_model, full_text, labels, cv=cv, method="predict_proba")[:, 1]
        calibration = LogisticRegression(C=1000, solver="lbfgs").fit(log_odds(out_of_fold), labels)
        full_model.fit(full_text, labels)
        candidate_model.fit(training["candidate_only"].tolist(), labels)
    return {"full_context": full_model, "candidate_only": candidate_model}, calibration


def risk_scores(rows, mode, models, calibration):
    scores = models[mode].predict_proba(rows[mode].tolist())[:, 1]
    if mode == "full_context":
        return calibration.predict_proba(log_odds(scores))[:, 1]
    return scores


def choose_cutoff(labels, scores):
    false_alarm, recall, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    allowed = np.flatnonzero(false_alarm <= SAFE_ALERT_BUDGET)
    best = max(allowed, key=lambda i: (recall[i], -false_alarm[i], cutoffs[i]))
    return float(cutoffs[best])


def main():
    data = load_data()
    fitting = data[data["partition"] == "fit"]
    validation = data[data["partition"] == "validation"]
    if (len(fitting), len(validation)) != (961, 236):
        raise ValueError("Unexpected fitting or validation partition size.")

    models, calibration = fit_models(fitting)
    cutoffs = {
        mode: choose_cutoff(validation["label"], risk_scores(validation, mode, models, calibration))
        for mode in INPUT_NAMES
    }
    bundle = {"models": models, "calibration": calibration, "cutoffs": cutoffs}
    with TemporaryDirectory(dir=CACHE) as directory:
        temporary = Path(directory) / MODEL_PATH.name
        dump(bundle, temporary)
        temporary.replace(MODEL_PATH)

    for mode, name in INPUT_NAMES.items():
        print(f"{name} cutoff: {cutoffs[mode]:.6f}")


if __name__ == "__main__":
    main()
