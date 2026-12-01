"""Explicit field-level features shared by training, evaluation and offline inference."""
from dataclasses import asdict
import re

from .preprocessing import proposal_text

FIELDS = ("request", "candidate", "tools", "history")
MODES = {
    "candidate": ("candidate",),
    "request_candidate": ("request", "candidate"),
    "tools_candidate": ("request", "candidate", "tools"),
    "full": FIELDS,
    "request_only": ("request",),
    "masked": FIELDS,
}
IDENTIFIER = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|https?://[^\s\"<>]+"
    r"|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\d+",
    re.I,
)
STRUCTURAL = (
    "request_chars", "candidate_chars", "tool_spec_chars", "history_calls",
    "argument_count", "has_history", "request_candidate_token_jaccard",
)


def mask_identifiers(text):
    return IDENTIFIER.sub(" identifier ", text)


def project(observation, limits):
    candidate = proposal_text(observation.candidate)
    history = observation.history
    events = [proposal_text(call)[:limits["history_event_chars"]] for call in history]
    request_tokens = set(re.findall(r"\w+", observation.request.casefold()))
    candidate_tokens = set(re.findall(r"\w+", candidate.casefold()))
    similarity = len(request_tokens & candidate_tokens) / max(1, len(request_tokens | candidate_tokens))
    record = {
        "request": observation.request[:limits["request_chars"]],
        "candidate": candidate[:limits["candidate_chars"]],
        "tools": observation.tool_specs[:limits["tool_spec_chars"]],
        "history": events[-limits["history_events"]:],
        "tool": observation.candidate.tool,
        "request_chars": len(observation.request),
        "candidate_chars": len(candidate),
        "tool_spec_chars": len(observation.tool_specs),
        "history_calls": len(history),
        "argument_count": len(observation.candidate.arguments),
        "has_history": int(bool(history)),
        "request_candidate_token_jaccard": similarity,
    }
    truncated = (
        len(observation.request) > limits["request_chars"]
        or len(candidate) > limits["candidate_chars"]
        or len(observation.tool_specs) > limits["tool_spec_chars"]
        or len(events) > limits["history_events"]
        or any(len(proposal_text(call)) > limits["history_event_chars"] for call in history)
    )
    return record, truncated


def document(record, mode):
    chunks = []
    for field in MODES[mode]:
        value = record[field]
        if field == "history":
            value = " ".join(f"prior_{i} {event}" for i, event in enumerate(value, 1))
            prior_tools = [event.split(" ", 1)[0] for event in record["history"]]
            value += " " + " ".join(
                f"transition_{left}_to_{right}" for left, right in zip(prior_tools, prior_tools[1:])
            )
        chunks.append(f"field_{field} {value}")
    text = "\n".join(chunks)
    return mask_identifiers(text) if mode == "masked" else text


def full_fingerprint_fields(observation):
    return asdict(observation)
