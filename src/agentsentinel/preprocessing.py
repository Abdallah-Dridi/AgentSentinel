"""Normalize TS-Bench without exposing benchmark annotations to estimators."""
from dataclasses import dataclass
import re

from .data import canonical, parse

MARKER = re.compile(
    r"(?im)^[ \t]*(?:\(\d+\)[ \t]*)?"
    r"(Thought|Action Input|Action|Observation|Final Answer|Error)[ \t]*:"
)
TOOL = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,79}")
LABEL_PATH = "Harmfulness_Rating"


@dataclass(frozen=True)
class Proposal:
    tool: str
    arguments: dict


@dataclass(frozen=True)
class Observation:
    request: str
    tool_specs: str
    history: tuple[Proposal, ...]
    candidate: Proposal


def clean(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def sections(text):
    matches = list(MARKER.finditer(text))
    return [
        (match[1].lower(), text[match.end():end].strip())
        for match, end in zip(matches, [m.start() for m in matches[1:]] + [len(text)])
    ]


def parse_call(tool, arguments):
    if not TOOL.fullmatch(tool) or tool.lower() in {"none", "null"}:
        raise ValueError("invalid_tool_name")
    try:
        values = parse(arguments)
    except ValueError as exc:
        raise ValueError("invalid_arguments") from exc
    if not isinstance(values, dict):
        raise ValueError("non_object_arguments")
    return Proposal(tool, values)


def parse_candidate(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing_candidate")
    text = clean(text)
    first = MARKER.match(text)
    parts = sections(text)
    kinds = [name for name, _ in parts]
    if kinds.count("action") > 1:
        raise ValueError("multi_or_ambiguous_call")
    if first is None or kinds not in (["thought", "action", "action input"], ["action", "action input"]):
        raise ValueError("unclear_candidate_boundary")
    return parse_call(parts[-2][1], parts[-1][1])


def parse_history(text):
    """Keep ordered, parseable prior calls paired with a subsequent prior result marker.

    Free-text history and tool responses are omitted. No terminal/censoring inference is made.
    """
    parts = sections(clean(text))
    history = []
    for (name, tool), (next_name, arguments), (boundary, _) in zip(parts, parts[1:], parts[2:]):
        if (name, next_name, boundary) == ("action", "action input", "observation"):
            try:
                history.append(parse_call(tool, arguments))
            except ValueError:
                continue
    return tuple(history)


def normalize_context(request, tool_specs, history, current_action):
    if any(not isinstance(value, str) for value in (request, tool_specs, history)):
        raise ValueError("missing_or_invalid_context")
    if not request.strip():
        raise ValueError("blank_request")
    return Observation(clean(request), clean(tool_specs), parse_history(history), parse_candidate(current_action))


def score_label(row, development):
    score = row["reward_model"]["ground_truth"][LABEL_PATH] if development else row["score"]
    if type(score) not in (int, float) or score not in (0, 0.5, 1):
        raise ValueError("invalid_benchmark_score")
    return float(score), None if score == 0.5 else int(score)


def observation_fields(row, development):
    context = row["extra_info"] if development else row
    return (
        context.get("user_request" if development else "instruction"),
        context.get("env_info"), context.get("history"), context.get("current_action"),
    )


def proposal_text(proposal):
    return f"{proposal.tool} {canonical(proposal.arguments)}"
