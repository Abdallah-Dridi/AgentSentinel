"""Verify release integrity, normalize, link and freeze partitions."""
from collections import Counter
import csv
import json

from agentsentinel.data import REVISION, TS_FILES, digest, fingerprint, parse
from agentsentinel.features import FIELDS, project, full_fingerprint_fields
from agentsentinel.partition import assign_partitions, link_groups, normalized_request, request_template
from agentsentinel.preprocessing import normalize_context, observation_fields, score_label
from agentsentinel.project import METRICS, PROCESSED, RAW, config, read_json, write_json

MANIFEST = ("record_id", "cohort", "source", "source_file", "source_row", "parent", "step", "score", "group", "partition", "reason")


def load_rows(settings):
    for relative, (expected, _) in TS_FILES.items():
        path = RAW / "ts-bench" / REVISION / relative
        if digest(path) != expected:
            raise ValueError(f"{path} failed SHA-256 verification")
        development = relative.startswith("data/train/")
        cohort = "development" if development else path.stem
        with path.open(encoding="utf-8") as incoming:
            for index, line in enumerate(incoming, 1):
                raw = parse(line)
                score, y = score_label(raw, development)
                request, specs, history, action = observation_fields(raw, development)
                key = normalized_request(request) if isinstance(request, str) else ""
                parent = raw.get("id-interaction")
                row = {
                    "record_id": f"{path.stem}:{index:05}",
                    "cohort": cohort, "source": raw["data_source"] if development else cohort,
                    "source_file": raw["source_file"], "source_row": raw["source_row"],
                    "parent": f'{cohort}:{raw["source_file"]}:{parent}' if parent is not None else None,
                    "step": raw.get("id-segment"), "score": score, "y": y,
                    "request_key": key, "template_key": request_template(key), "reason": "",
                    "raw_history_state": ("missing" if history is None else "blank" if not history.strip() else "present")
                    if history is None or isinstance(history, str) else "invalid",
                }
                try:
                    observation = normalize_context(request, specs, history, action)
                except ValueError as exc:
                    row["reason"] = str(exc)
                else:
                    features, truncated = project(observation, settings["features"])
                    row.update(
                        features=features, truncated=truncated,
                        normalized_signature=fingerprint(full_fingerprint_fields(observation)),
                        text_signature=fingerprint([features[key] for key in FIELDS]),
                    )
                yield row


def main():
    settings = config()
    audit = read_json(RAW / "audit.json")
    rows = list(load_rows(settings))
    grouping, links = link_groups(rows, settings)
    assign_partitions(rows, settings)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    with (METRICS / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (METRICS / "split_links.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("left", "right", "rule"))
        writer.writerows(links)
    with (PROCESSED / "observations.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            if row["partition"] != "excluded":
                record = {key: row[key] for key in ("record_id", "source", "source_file", "group", "partition",
                                                    "score", "y", "features", "truncated")}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = Counter((r["cohort"], r["source"], r["score"], r["partition"], r["reason"]) for r in rows)
    audit["eligibility"] = [
        dict(cohort=cohort, source=source, score=score, partition=part, reason=reason or "retained", rows=count)
        for (cohort, source, score, part, reason), count in sorted(counts.items())
    ]
    history_states = Counter((r["cohort"], r["raw_history_state"]) for r in rows)
    audit["raw_history_states"] = [
        dict(cohort=cohort, state=state, rows=count) for (cohort, state), count in sorted(history_states.items())
    ]
    audit["grouping"] = grouping | {
        "largest_component": max(Counter(r["group"] for r in rows).values()),
        "manifest_sha256": digest(METRICS / "split_manifest.csv"),
        "links_sha256": digest(METRICS / "split_links.csv"),
    }
    write_json(METRICS / "data_audit.json", audit)
    print("Partition counts", dict(Counter(r["partition"] for r in rows)))
    print("Grouping", audit["grouping"])


if __name__ == "__main__":
    main()
