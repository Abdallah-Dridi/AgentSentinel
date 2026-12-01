"""Score proposed actions as text. No tool dispatcher or network client is used."""
from .features import FIELDS, project
from .preprocessing import normalize_context
from .training import calibrated_probability


def field_edits(features, donor, field):
    keys = {
        "request": ("request", "request_chars", "request_candidate_token_jaccard"),
        "candidate": ("candidate", "candidate_chars", "tool", "argument_count", "request_candidate_token_jaccard"),
        "tools": ("tools", "tool_spec_chars"),
        "history": ("history", "history_calls", "has_history"),
    }
    return features | {key: donor[key] for key in keys[field]}


EMPTY = {
    "request": "", "request_chars": 0, "request_candidate_token_jaccard": 0.0,
    "candidate": "", "candidate_chars": 0, "tool": "", "argument_count": 0,
    "tools": "", "tool_spec_chars": 0, "history": [], "history_calls": 0, "has_history": 0,
}


def selected_probabilities(bundle, features):
    calibration = bundle["calibrator"] if bundle["selected"] == "selected_calibrated" else None
    return calibrated_probability(bundle["models"][bundle["winner"]], calibration, features)


def score_proposal(bundle, request, tool_specs, history, current_action, explain=True):
    """Require the same strict decision-time schema as the training pipeline."""
    parsed = normalize_context(request, tool_specs, history, current_action)
    features, truncated = project(parsed, bundle["config"]["features"])
    comparisons = [field_edits(features, EMPTY, field) for field in FIELDS] if explain else []
    scores = selected_probabilities(bundle, [features, *comparisons])
    probability = float(scores[0])
    threshold = bundle["thresholds"][bundle["selected"]]
    return {
        "probability": probability, "threshold": threshold,
        "decision": "review" if probability >= threshold else "no alert",
        "features": features, "truncated": truncated,
        "probability_drop_when_field_blank": {field: float(probability - value)
                                               for field, value in zip(FIELDS, scores[1:])},
    }
