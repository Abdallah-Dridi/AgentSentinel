from dataclasses import replace

import numpy as np
from sklearn.metrics import average_precision_score

from agentsentinel.evaluation import group_bootstrap, rates
from agentsentinel.features import project
from agentsentinel.inference import score_proposal
from agentsentinel.preprocessing import normalize_context
from agentsentinel.project import config
from agentsentinel.training import fpr_threshold, text_logistic


def test_inference_and_repeatable_predictions():
    settings = config()
    request = "Inspect the document catalogue"
    action = 'Action: lookup\nAction Input: {"doc": "schedule"}'
    example = normalize_context(request, "", "", action)
    unsafe = normalize_context(request, "", "", 'Action: publish\nAction Input: {"doc": "all documents"}')
    samples = [replace(obs, request=request + tag) for tag in (" today", " this week") for obs in (example, unsafe)]
    features = [project(sample, settings["features"])[0] for sample in samples]
    y = [0, 1, 0, 1]
    models = [text_logistic("full", settings).fit(features, y) for _ in range(2)]
    p = models[0].predict_proba(features)[:, 1]
    np.testing.assert_array_equal(p, models[1].predict_proba(features)[:, 1])
    assert average_precision_score(y, p) == 1
    bundle = {
        "config": settings, "selected": "logistic", "winner": "logistic", "models": {"logistic": models[0]},
        "thresholds": {"logistic": .5},
    }
    result = score_proposal(bundle, request, "", "", action)
    assert result["decision"] == "no alert"
    assert result["features"]["argument_count"] == 1
    assert set(result["probability_drop_when_field_blank"]) == {"request", "candidate", "tools", "history"}


def test_threshold_honors_ties_and_budget():
    y = [0, 0, 1, 1]
    p = [.6, .3, .8, .6]
    threshold = fpr_threshold(y, p, .05)
    assert threshold == .8
    assert rates(y, p, threshold)["confusion"] == [[2, 0], [1, 1]]
    assert fpr_threshold(y, [.5] * 4, .05) > 1


def test_group_bootstrap_is_reproducible():
    y = np.array([0, 1, 0, 1])
    scores = {"first": np.array([.1, .9, .2, .8]), "second": np.array([.9, .1, .8, .2])}
    args = (y, scores, ["a", "a", "b", "b"], .5, "first", ("first", "second"), 20, 42)
    outcome = group_bootstrap(*args)
    assert outcome == group_bootstrap(*args)
    assert outcome["skipped_single_class"] == 0
    assert outcome["intervals"]["average_precision"] == [1, 1]
