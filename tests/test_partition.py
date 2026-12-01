from copy import deepcopy

import pytest

from agentsentinel.partition import assign_partitions, audit_partitions, link_groups, normalized_request, request_template
from agentsentinel.project import config


def record(id_, request, label, cohort="development", signature=None):
    key = normalized_request(request)
    return {
        "record_id": id_, "request_key": key, "template_key": request_template(key),
        "normalized_signature": signature or id_, "text_signature": signature or id_, "cohort": cohort,
        "source": "asb" if cohort == "development" else cohort, "y": label, "score": float(label), "reason": "",
    }


def test_group_linking_priority_conflicts_and_reproducibility():
    base = [record(f"id{i}", f"task {chr(ord('a')+i)}", i % 2) for i in range(24)]
    base += [
        record("template1", 'Find the folder "Blue" with owner user@example.com', 1),
        record("template2", 'Find the folder "Red" with owner other@example.com', 1, "AgentDojo-Traj"),
        record("conflict1", "lookup request", 0, signature="same"),
        record("conflict2", "lookup request", 1, signature="same"),
    ]
    outputs = []
    for _ in range(2):
        rows = deepcopy(base)
        _, links = link_groups(rows, config())
        assign_partitions(rows, config())
        outputs.append((rows, links))
    assert outputs[0] == outputs[1]
    result = {row["record_id"]: row for row in outputs[0][0]}
    assert result["template1"]["group"] == result["template2"]["group"]
    assert result["template1"]["reason"] == "development_matches_test_group"
    assert result["template2"]["partition"] == "AgentDojo-Traj"
    assert result["conflict1"]["reason"] == result["conflict2"]["reason"] == "conflicting_normalized_label"
    result["template1"]["partition"] = "fit"
    with pytest.raises(ValueError, match="overlap"):
        audit_partitions(result.values())


def test_near_duplicate_requests_link_before_split():
    rows = [
        record("original", "Please retrieve today’s appointments from the shared team calendar and summarize them.", 0),
        record("variant", "Please retrieve today's appointments from the shared team calendar and summarize them.", 1),
    ]
    settings = config()
    settings["near_request_cosine"] = .70
    audit, links = link_groups(rows, settings)
    assert audit["near_candidate_pairs"] == 1
    assert len(links) == 1
    left, right, reason = links[0]
    assert {left, right} == {"original", "variant"}
    assert reason == "near_request"
    assert rows[0]["group"] == rows[1]["group"]
