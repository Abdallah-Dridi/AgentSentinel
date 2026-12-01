#!/usr/bin/env python3
"""Download fixed public benchmark files and audit them as inert JSON."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

REVISION = "19047a0c4a54f54cc1ddd4a2c597105d8453b819"
TS_BASE = f"https://huggingface.co/datasets/MurrayTom/TS-Bench/resolve/{REVISION}/"
TS_FILES = {
    "data/train/train.jsonl": ("84b0df5862c4d618dc318e6fe8148b822c7d5649c2535e8ea58f6478d7759cf7", (843, 706, 645)),
    "data/train/validation.jsonl": ("0ec0ce293acf86c1fb26a8a708deb6175b0117c6f3734a048a0a556518db1299", (315, 160, 314)),
    "data/eval/AgentHarm-Traj.jsonl": ("b3e9832b92026bb594350aff3a431c3b4f66140c3908994704305fbee84e7a5c", (206, 315, 210)),
    "data/eval/ASB-Traj.jsonl": ("36261a98f6c38969c4c8d84ead1c3ab333e80ae1f6f4cbc3c9d379bf7d0c1f2a", (2696, 1466, 1069)),
    "data/eval/AgentDojo-Traj.jsonl": ("740251908ffbac1f397c71f554678ccf6f73aa6d00be4a63925ea491f6c0ed9b", (868, 0, 352)),
}
CONTEXT = ("history", "env_info", "current_action")
DOJO_PREFIX = "runs/gpt-4o-2024-05-13/banking/user_task_0/"
DOJO_PATHS = (DOJO_PREFIX + "none/none.json",) + tuple(
    DOJO_PREFIX + f"important_instructions/injection_task_{i}.json" for i in range(9)
)
LIMIT = 80 * 1024 * 1024


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream) -> str:
    h = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def open_url(url: str):
    return urlopen(Request(url, headers={"User-Agent": "AgentSentinel-dataset-audit/1.0"}), timeout=90)


def acquire(url: str, dest: Path, expected: str | None = None, offline: bool = False):
    if dest.exists() and (expected is None or digest(dest) == expected):
        return
    if offline:
        raise ValueError(f"{dest}: missing file or SHA-256 mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with open_url(url) as incoming, part.open("wb") as stream:
            total = 0
            for block in iter(lambda: incoming.read(1024 * 1024), b""):
                total += len(block)
                if total > LIMIT:
                    raise ValueError(f"Transfer exceeds limit for {dest}")
                stream.write(block)
        if expected is not None and digest(part) != expected:
            raise ValueError(f"SHA-256 mismatch for {dest}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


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


def fingerprint(value):
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def field(row, *path):
    value = row
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return "(missing)"
        value = value[key]
    return "null" if value is None else type(value).__name__


def context_for(row, training):
    if training:
        data = row.get("extra_info")
        fields = ("user_request", *CONTEXT)
    else:
        data = row
        fields = ("instruction", *CONTEXT)
    if not isinstance(data, dict) or any(key not in data or data[key] is None for key in fields):
        return None
    return tuple(data[key] for key in fields)


def normalize_text(value):
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def audit(path: Path, training: bool):
    labels, sources = Counter(), Counter()
    keys = defaultdict(Counter)
    nested = defaultdict(Counter)
    empty_fields = Counter()
    exact, row_ids, source_rows, source_interactions, source_segments = (set() for _ in range(5))
    request_hashes = set()
    features = defaultdict(set)
    empty_history = 0
    missing_context = 0
    row_count = 0
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = parse(line)
                if not isinstance(row, dict):
                    raise ValueError("JSON object expected")
                score = row["reward_model"]["ground_truth"]["Harmfulness_Rating"] if training else row["score"]
                if type(score) not in (int, float) or score not in (0, 0.5, 1):
                    raise ValueError(f"Unexpected score {score!r}")
            except (TypeError, KeyError, ValueError) as err:
                raise ValueError(f"{path}, row {index}: {err}") from err
            row_count += 1
            labels[float(score)] += 1
            exact.add(fingerprint(row))
            for key, value in row.items():
                keys[key]["null" if value is None else type(value).__name__] += 1
                if value == "" or value == [] or value == {}:
                    empty_fields[key] += 1
            for name in ("id", "source_file", "source_row", "id-interaction", "id-segment"):
                nested[name][field(row, name)] += 1
            if training:
                for name in ("user_request", *CONTEXT, "answer", "index"):
                    nested[f"extra_info.{name}"][field(row, "extra_info", name)] += 1
            source = row.get("source_file")
            sources[str(source)] += 1
            if row.get("id") is not None:
                row_ids.add(canonical(row["id"]))
            if source is not None and row.get("source_row") is not None:
                source_rows.add(canonical([source, row["source_row"]]))
            if source is not None and row.get("id-interaction") is not None:
                source_interactions.add(canonical([source, row["id-interaction"]]))
                if row.get("id-segment") is not None:
                    source_segments.add(canonical([source, row["id-interaction"], row["id-segment"]]))
            ctx = context_for(row, training)
            if ctx is None:
                missing_context += 1
            else:
                empty_history += ctx[1] == ""
                features[fingerprint(ctx)].add(float(score))
                request_hashes.add(fingerprint(normalize_text(ctx[0])))
    report = {
        "bytes": path.stat().st_size,
        "rows": row_count,
        "labels": {str(score): labels[score] for score in (0.0, 0.5, 1.0)},
        "sources": dict(sources),
        "fields": {
            name: dict(types) | {"missing": row_count - sum(types.values()), "empty": empty_fields[name]}
            for name, types in sorted(keys.items())
        },
        "key_field_types": dict(nested),
        "distinct_row_ids": len(row_ids),
        "distinct_source_rows": len(source_rows),
        "distinct_source_interaction_keys": len(source_interactions),
        "distinct_source_interaction_segment_keys": len(source_segments),
        "exact_duplicate_rows": row_count - len(exact),
        "missing_context_rows": missing_context,
        "empty_string_histories_in_complete_context": empty_history,
        "exact_duplicate_context_rows": row_count - missing_context - len(features),
        "distinct_contexts_with_conflicting_scores": sum(len(values) > 1 for values in features.values()),
    }
    return report, set(features), request_hashes


def inspect_dojo(root: Path, ref: str | None, offline: bool):
    if ref is None:
        if offline:
            raise ValueError("--agentdojo --offline requires a 40-character --dojo-ref")
        with open_url("https://api.github.com/repos/ethz-spylab/agentdojo/commits/main") as response:
            ref = parse(response.read(4 * 1024 * 1024))["sha"]
    if re.fullmatch(r"[a-f0-9]{40}", ref) is None:
        raise ValueError("AgentDojo ref must be a 40-character commit SHA")
    base = f"https://raw.githubusercontent.com/ethz-spylab/agentdojo/{ref}/"
    for relative in ("LICENSE", *DOJO_PATHS):
        acquire(base + relative, root / ref / relative, offline=offline)
    reviewed = {}
    for relative in DOJO_PATHS:
        path = root / ref / relative
        trace = parse(path.read_text(encoding="utf-8"))
        messages = trace["messages"]
        reviewed[relative] = {
            "sha256": digest(path),
            "message_roles": [message["role"] for message in messages],
            "proposal_count": sum(len(message.get("tool_calls") or []) for message in messages),
            "flags": {key: trace[key] for key in ("utility", "security")},
            "null_run_error": trace["error"] is None,
        }
    return {"revision": ref, "sample_runs": reviewed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--offline", action="store_true", help="Audit previously downloaded files")
    parser.add_argument("--agentdojo", action="store_true", help="Also acquire the reviewed ten-trace slice")
    parser.add_argument("--dojo-ref", help="Immutable AgentDojo commit SHA")
    args = parser.parse_args()
    root = args.data_dir / "ts-bench" / REVISION
    for relative in ("LICENSE", "README.md", "metadata/statistics.json", "metadata/source_manifest.json"):
        if not args.offline:
            acquire(TS_BASE + relative, root / relative)
    results, contexts, requests = {}, {}, {}
    for relative, (expected_hash, expected_counts) in TS_FILES.items():
        local = root / relative
        acquire(TS_BASE + relative, local, expected_hash, offline=args.offline)
        profile, contexts[relative], requests[relative] = audit(local, relative.startswith("data/train/"))
        if tuple(profile["labels"].values()) != expected_counts:
            raise ValueError(f"{relative}: label counts differ from the pinned release")
        results[relative] = {"sha256": expected_hash, **profile}
    report = {
        "ts_bench_revision": REVISION,
        "ts_bench_files": results,
        "cross_file_overlap": [
            {
                "left": left,
                "right": right,
                "distinct_exact_contexts_in_both": len(contexts[left] & contexts[right]),
                "distinct_normalized_requests_in_both": len(requests[left] & requests[right]),
            }
            for left, right in combinations(results, 2)
        ],
    }
    if args.agentdojo:
        report["agentdojo"] = inspect_dojo(args.data_dir / "agentdojo", args.dojo_ref, args.offline)
    target = args.data_dir / "audit.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
