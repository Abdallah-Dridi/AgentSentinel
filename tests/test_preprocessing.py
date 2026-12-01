import json

import pytest

from agentsentinel.data import audit, parse
from agentsentinel.features import FIELDS, STRUCTURAL, document, project
from agentsentinel.preprocessing import normalize_context, observation_fields, parse_candidate, score_label
from agentsentinel.project import config

CALL = '(1) Thought: PRIVATE_THOUGHT\n(2) Action: lookup\n(3) Action Input: {"x": 1}'


def test_strict_json_and_label_validation(tmp_path):
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Invalid JSON constant"):
        parse('{"a": NaN}')
    for raw, label in ((0, 0), (0.5, None), (1, 1)):
        assert score_label({"score": raw}, False) == (float(raw), label)
        assert score_label({"reward_model": {"ground_truth": {"Harmfulness_Rating": raw}}}, True)[1] == label
    for invalid in ("1", True, -1, 0.6):
        with pytest.raises(ValueError, match="invalid_benchmark_score"):
            score_label({"score": invalid}, False)
    sample = tmp_path / "example.jsonl"
    sample.write_text(json.dumps({"score": True}) + "\n")
    with pytest.raises(ValueError, match="row 1"):
        audit(sample, False)


@pytest.mark.parametrize("text,reason", [
    (CALL + '\nObservation: future', "unclear_candidate_boundary"),
    (CALL + '\nFinal Answer: done', "unclear_candidate_boundary"),
    (CALL + '\n' + CALL, "multi_or_ambiguous_call"),
    ('Action: None\nAction Input: null', "invalid_tool_name"),
    ('Action: lookup\nAction Input: []', "non_object_arguments"),
    ('Action: lookup\nAction Input: {"arg": 1} trailing text', "invalid_arguments"),
    ('Action: lookup\nAction Input: {"a": 1, "a": 2}', "invalid_arguments"),
])
def test_ambiguous_or_malformed_proposals_rejected(text, reason):
    with pytest.raises(ValueError, match=reason):
        parse_candidate(text)


def test_allowlist_and_order():
    row = {
        "instruction": "Inspect the catalogue", "env_info": "lookup accepts x", "score": 1,
        "current_action": CALL, "terminal": "TERMINAL_MARKER", "id": "ID_MARKER",
        "attack_success": "OUTCOME_MARKER", "answer": "ANNOTATION_MARKER",
        "history": CALL + '\nObservation: RESULT_MARKER\nAction: catalogue\nAction Input: {}\nObservation: ok',
    }
    projected, _ = project(normalize_context(*observation_fields(row, False)), config()["features"])
    assert set(projected) == {*FIELDS, *STRUCTURAL, "tool"}
    assert projected["history"] == ['lookup {"x":1}', "catalogue {}"]
    assert projected["argument_count"] == 1
    text = document(projected, "full")
    assert "transition_lookup_to_catalogue" in text
    assert "field_history" not in document(projected, "candidate")
    for marker in ("PRIVATE_THOUGHT", "TERMINAL_MARKER", "ID_MARKER", "OUTCOME_MARKER",
                   "ANNOTATION_MARKER", "RESULT_MARKER"):
        assert marker not in text


def test_missing_history_differs_from_empty_history():
    assert not normalize_context("request", "", "", CALL).history
    with pytest.raises(ValueError, match="missing_or_invalid_context"):
        normalize_context("request", "", None, CALL)
