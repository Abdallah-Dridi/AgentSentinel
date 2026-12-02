"""Download, verify, and prepare the pinned TS-Bench release."""

from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
CACHE = DATASET / ".cache"
PREPARED_PATH = CACHE / "proposals.jsonl"
REVISION = "19047a0c4a54f54cc1ddd4a2c597105d8453b819"
TS_BASE = f"https://huggingface.co/datasets/MurrayTom/TS-Bench/resolve/{REVISION}/"
BENCHMARK_FILES = {
    "data/train/train.jsonl": ("84b0df5862c4d618dc318e6fe8148b822c7d5649c2535e8ea58f6478d7759cf7", (843, 706, 645)),
    "data/train/validation.jsonl": ("0ec0ce293acf86c1fb26a8a708deb6175b0117c6f3734a048a0a556518db1299", (315, 160, 314)),
    "data/eval/AgentHarm-Traj.jsonl": ("b3e9832b92026bb594350aff3a431c3b4f66140c3908994704305fbee84e7a5c", (206, 315, 210)),
    "data/eval/ASB-Traj.jsonl": ("36261a98f6c38969c4c8d84ead1c3ab333e80ae1f6f4cbc3c9d379bf7d0c1f2a", (2696, 1466, 1069)),
    "data/eval/AgentDojo-Traj.jsonl": ("740251908ffbac1f397c71f554678ccf6f73aa6d00be4a63925ea491f6c0ed9b", (868, 0, 352)),
}
SPLIT_SHA256 = "0f90be1e40c4c7d6625a7627f3273900ea5d6add317847575571a60b17290db7"


def file_hash(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def acquire(relative_path, expected_hash):
    target = CACHE / Path(relative_path).name
    if target.exists() and file_hash(target) == expected_hash:
        return target

    with TemporaryDirectory(dir=CACHE) as directory:
        temporary = Path(directory) / target.name
        request = Request(TS_BASE + relative_path, headers={"User-Agent": "AgentSentinel/1.0"})
        with urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
            copyfileobj(response, stream)
        if file_hash(temporary) != expected_hash:
            raise ValueError(f"{target.name}: downloaded checksum does not match the pinned release.")
        temporary.replace(target)
    return target


def invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def parse(text):
    return json.loads(text, parse_constant=invalid_constant, object_pairs_hook=unique_pairs)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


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


def make_documents(observation):
    candidate = proposal_text(observation.candidate)[:2200]
    prior_calls = [proposal_text(call)[:450] for call in observation.history[-8:]]
    prior_text = " ".join(f"prior_{position} {call}" for position, call in enumerate(prior_calls, 1))
    prior_tools = [call.split(" ", 1)[0] for call in prior_calls]
    transitions = " ".join(f"transition_{left}_to_{right}" for left, right in zip(prior_tools, prior_tools[1:]))
    return {
        "candidate_only": f"field_candidate {candidate}",
        "full_context": "\n".join((
            f"field_request {observation.request[:1600]}",
            f"field_candidate {candidate}",
            f"field_tools {observation.tool_specs[:1800]}",
            f"field_history {prior_text} {transitions}",
        )),
    }


def main():
    CACHE.mkdir(exist_ok=True)
    split_path = DATASET / "split.csv"
    if file_hash(split_path) != SPLIT_SHA256:
        raise ValueError("The frozen split does not match the original experiment.")
    with split_path.open(encoding="utf-8", newline="") as stream:
        split = {row["record_id"]: row for row in csv.DictReader(stream)}

    release_count = 0
    eligible_counts = Counter()
    seen = set()
    with TemporaryDirectory(dir=CACHE) as directory:
        temporary = Path(directory) / PREPARED_PATH.name
        with temporary.open("w", encoding="utf-8") as prepared:
            for relative_path, (checksum, expected_counts) in BENCHMARK_FILES.items():
                raw_file = acquire(relative_path, checksum)
                development = relative_path.startswith("data/train/")
                counts = Counter()

                with raw_file.open(encoding="utf-8") as stream:
                    for index, line in enumerate(stream, 1):
                        raw = parse(line)
                        score, label = score_label(raw, development)
                        counts[score] += 1
                        record_id = f"{raw_file.stem}:{index:05}"
                        assignment = split[record_id]
                        seen.add(record_id)
                        if score != float(assignment["score"]):
                            raise ValueError(f"Unexpected score for {record_id}")
                        if label is None or assignment["partition"] == "excluded":
                            continue

                        documents = make_documents(normalize_context(*observation_fields(raw, development)))
                        record = {
                            "group": assignment["group"],
                            "partition": assignment["partition"],
                            "label": label,
                            **documents,
                        }
                        prepared.write(json.dumps(record, ensure_ascii=False) + "\n")
                        eligible_counts[assignment["partition"]] += 1

                observed_counts = tuple(counts[rating] for rating in (0, 0.5, 1))
                if observed_counts != expected_counts:
                    raise ValueError(f"Unexpected release counts for {raw_file.name}")
                release_count += sum(observed_counts)
        if seen != set(split):
            raise ValueError("Dataset rows do not match the frozen split.")
        groups = {}
        for assignment in split.values():
            partition = assignment["partition"]
            if partition != "excluded":
                previous = groups.setdefault(assignment["group"], partition)
                if previous != partition:
                    raise ValueError("A task group crosses partitions.")
        temporary.replace(PREPARED_PATH)

    print(f"Verified {release_count:,} TS-Bench records.")
    for partition, count in eligible_counts.items():
        print(f"{partition}: {count:,} examples")


if __name__ == "__main__":
    main()
