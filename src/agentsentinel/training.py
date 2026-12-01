"""Development-only model selection, calibration and operating-point selection."""
from functools import partial

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import STRUCTURAL, document

PRIMARY = ("logistic", "random_forest", "gradient_boosting")
ABLATIONS = ("candidate", "request_candidate", "tools_candidate", "full", "masked", "request_only")


def documents(rows, mode):
    return [document(row, mode) for row in rows]


def structural_rows(rows):
    return [{**{name: row[name] for name in STRUCTURAL}, "tool": row["tool"]} for row in rows]


def source_rows(rows):
    return [[row["diagnostic_source"]] for row in rows]


def structural_features():
    return Pipeline([
        ("select", FunctionTransformer(structural_rows)),
        ("encode", DictVectorizer()),
        ("scale", StandardScaler(with_mean=False)),
    ])


def text_features(mode, limits):
    return Pipeline([
        ("document", FunctionTransformer(partial(documents, mode=mode))),
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=limits["word_vocabulary"])),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                     max_features=limits["char_vocabulary"])),
        ])),
    ])


def logistic(seed):
    return LogisticRegression(solver="liblinear", max_iter=1500, random_state=seed)


def text_logistic(mode, settings, params=None):
    return Pipeline([
        ("features", text_features(mode, settings["features"])),
        ("classifier", logistic(settings["seed"]).set_params(**(params or {}))),
    ])


def tree_model(classifier, settings):
    dimensions = settings["features"]["svd_dimensions"]
    # One compact dense matrix combines train-fitted text projection and numeric structure.
    dense = FeatureUnion([
        ("text", Pipeline([
            ("tfidf", text_features("full", settings["features"])),
            ("svd", TruncatedSVD(n_components=dimensions, random_state=settings["seed"])),
        ])),
        ("numeric", FunctionTransformer(numeric_matrix)),
    ])
    return Pipeline([("features", dense), ("classifier", classifier)])


def numeric_matrix(rows):
    return np.array([[row[name] for name in STRUCTURAL] for row in rows], dtype=float)


def fpr_threshold(y, scores, budget):
    fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid = np.flatnonzero(fpr <= budget)
    index = max(valid, key=lambda i: (recall[i], -fpr[i], thresholds[i]))
    # A finite threshold above one represents the no-alert operating point for probabilities.
    return float(thresholds[index]) if np.isfinite(thresholds[index]) else float(np.nextafter(1., 2.))


def calibrated_probability(model, calibrator, rows):
    raw = model.predict_proba(rows)[:, 1]
    if calibrator is None:
        return raw
    return calibrator.predict_proba(log_odds(raw))[:, 1]


def log_odds(p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def development_models(fit, validation, settings):
    x = [r["features"] for r in fit]
    y = np.array([r["y"] for r in fit])
    groups = [r["group"] for r in fit]
    seed = settings["seed"]
    cv = list(StratifiedGroupKFold(settings["cv_folds"], shuffle=True, random_state=seed).split(x, y, groups))
    if any(len(set(y[train])) != 2 or len(set(y[val])) != 2 for train, val in cv):
        raise ValueError("Each development CV fold requires both labels")
    forests = RandomForestClassifier(n_estimators=180, class_weight="balanced_subsample", random_state=seed,
                                    n_jobs=1, max_features=0.6)
    boosting = HistGradientBoostingClassifier(max_iter=130, l2_regularization=1.0, early_stopping=False,
                                              random_state=seed)
    candidates = {
        "logistic": (text_logistic("full", settings), {"classifier__C": [0.3, 2.0],
                                                       "classifier__class_weight": [None, "balanced"]}),
        "random_forest": (tree_model(forests, settings), {"classifier__min_samples_leaf": [2, 8]}),
        "gradient_boosting": (tree_model(boosting, settings), {"classifier__max_leaf_nodes": [7, 15]}),
    }
    models, searches = {}, {}
    for name, (pipeline, grid) in candidates.items():
        search = GridSearchCV(pipeline, grid, cv=cv, scoring="average_precision", n_jobs=1, error_score="raise")
        search.fit(x, y)
        models[name] = search.best_estimator_
        searches[name] = {
            "best_cv_ap": search.best_score_, "parameters": search.best_params_,
            "grid": [
                {"parameters": params, "mean_ap": float(mean), "std_ap": float(std)}
                for params, mean, std in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"],
                                             search.cv_results_["std_test_score"])
            ],
        }
        print(name, round(search.best_score_, 4), search.best_params_, flush=True)
    winner = max(PRIMARY, key=lambda name: searches[name]["best_cv_ap"])
    # Group-OOF scores use frozen selected hyperparameters. Calibration is assessed on separate validation.
    oof = cross_val_predict(models[winner], x, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    calibrator = LogisticRegression(C=1e3, solver="lbfgs").fit(log_odds(oof), y)

    models["dummy"] = DummyClassifier(strategy="prior").fit(x, y)
    models["structural"] = Pipeline([
        ("features", structural_features()), ("classifier", logistic(seed).set_params(class_weight="balanced")),
    ]).fit(x, y)
    models["source_only"] = Pipeline([
        ("source", FunctionTransformer(source_rows)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
        ("classifier", logistic(seed)),
    ]).fit([{"diagnostic_source": row["source"]} for row in fit], y)
    logistic_params = {key.split("__", 1)[1]: value for key, value in searches["logistic"]["parameters"].items()}
    for mode in ABLATIONS:
        if mode != "full":
            models[mode] = text_logistic(mode, settings, logistic_params).fit(x, y)

    xv = [r["features"] for r in validation]
    yv = np.array([r["y"] for r in validation])
    validation_scores = {
        name: model.predict_proba(xv)[:, 1] for name, model in models.items() if name != "source_only"
    }
    validation_scores["source_only"] = models["source_only"].predict_proba(
        [{"diagnostic_source": row["source"]} for row in validation]
    )[:, 1]
    validation_scores["selected_calibrated"] = calibrated_probability(models[winner], calibrator, xv)
    from sklearn.metrics import brier_score_loss

    calibrate = (
        calibrator.coef_[0, 0] > 0
        and brier_score_loss(yv, validation_scores["selected_calibrated"])
        < brier_score_loss(yv, validation_scores[winner])
    )
    selected = "selected_calibrated" if calibrate else winner
    thresholds = {name: fpr_threshold(yv, scores, settings["false_positive_budget"])
                  for name, scores in validation_scores.items()}
    return {
        "models": models, "winner": winner, "selected": selected, "calibrator": calibrator,
        "thresholds": thresholds, "config": settings,
    }, searches, validation_scores
