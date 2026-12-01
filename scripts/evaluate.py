"""Score the fixed test cohorts and export metrics without benchmark payloads."""
from collections import defaultdict
import csv
import json
import platform
import resource
import sys
from time import perf_counter_ns

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from agentsentinel.analysis import cohort_profile, error_slices
from agentsentinel.data import REVISION, TS_FILES, digest, parse
from agentsentinel.evaluation import group_bootstrap, metrics
from agentsentinel.features import FIELDS
from agentsentinel.inference import field_edits, score_proposal, selected_probabilities
from agentsentinel.preprocessing import observation_fields
from agentsentinel.project import METRICS, MODEL, PREDICTIONS, PROCESSED, RAW, config, write_json

COHORTS = ("AgentDojo-Traj", "AgentHarm-Traj", "ASB-Traj")


def raw_contexts(ids):
    contexts = {}
    for relative in TS_FILES:
        if relative.startswith("data/eval/"):
            path = RAW / "ts-bench" / REVISION / relative
            with path.open(encoding="utf-8") as incoming:
                for index, line in enumerate(incoming, 1):
                    identifier = f"{path.stem}:{index:05}"
                    if identifier in ids:
                        contexts[identifier] = observation_fields(parse(line), False)
    return [contexts[identifier] for identifier in ids]


def latency(bundle, rows):
    sample_size = min(96, len(rows))
    indices = np.random.default_rng(bundle["config"]["seed"]).choice(len(rows), sample_size, replace=False)
    sample = [rows[i] for i in indices]
    contexts = raw_contexts([r["record_id"] for r in sample])
    score_proposal(bundle, *contexts[0], explain=False)
    elapsed = []
    for _ in range(3):
        for context in contexts:
            start = perf_counter_ns()
            score_proposal(bundle, *context, explain=False)
            elapsed.append((perf_counter_ns() - start) / 1e6)
    batch = [row["features"] for row in sample]
    start = perf_counter_ns()
    for _ in range(5):
        selected_probabilities(bundle, batch)
    return {
        "cpu": platform.machine(), "python": platform.python_version(),
        "p50_ms_parse_to_score": float(np.median(elapsed)),
        "p95_ms_parse_to_score": float(np.quantile(elapsed, 0.95)),
        "batch_rows_per_second_without_raw_parse": len(batch) * 5e9 / (perf_counter_ns() - start),
        "unique_inputs": sample_size, "single_calls": len(elapsed), "thread_limit": 1,
    }


def feature_importance(bundle, x, y, baseline, seed):
    random = np.random.default_rng(seed)
    result = {}
    for field in FIELDS:
        drops = []
        for _ in range(5):
            shuffled = [field_edits(row, x[j], field) for row, j in zip(x, random.permutation(len(x)))]
            score = selected_probabilities(bundle, shuffled)
            drops.append(baseline - average_precision_score(y, score))
        result[field] = {"mean_ap_drop": float(np.mean(drops)), "sd": float(np.std(drops))}
    return result


def score_cohort(bundle, rows, writer):
    settings = bundle["config"]
    models, selected = bundle["models"], bundle["selected"]
    binary = [r for r in rows if r["y"] is not None]
    x = [r["features"] for r in binary]
    y = np.array([r["y"] for r in binary])
    predictions = {
        name: model.predict_proba(x)[:, 1] for name, model in models.items() if name != "source_only"
    }
    predictions["source_only"] = models["source_only"].predict_proba(
        [{"diagnostic_source": r["source"]} for r in binary]
    )[:, 1]
    if selected == "selected_calibrated":
        predictions[selected] = selected_probabilities(bundle, x)
    seed = settings["seed"]
    rng = np.random.default_rng(seed)
    shuffled = []
    for row in x:
        history = row["history"]
        shuffled.append(row | {"history": [history[j] for j in rng.permutation(len(history))]})
    predictions["history_shuffled"] = models["logistic"].predict_proba(shuffled)[:, 1]
    thresholds = bundle["thresholds"] | {"history_shuffled": bundle["thresholds"]["logistic"]}
    result = {name: metrics(y, scores, thresholds[name]) for name, scores in predictions.items()}
    for name, scores in predictions.items():
        writer.writerows((row["partition"], row["record_id"], row["group"], name, row["y"], p)
                         for row, p in zip(binary, scores))
    ambiguous = [r["features"] for r in rows if r["y"] is None]
    risk = selected_probabilities(bundle, ambiguous) if ambiguous else None
    return {
        "models": result, "profile": cohort_profile(binary),
        "bootstrap": group_bootstrap(y, predictions, [row["group"] for row in binary], thresholds[selected],
                                     selected, ("logistic", "candidate"), settings["bootstrap_replicates"], seed),
        "impact": feature_importance(bundle, x, y, result[selected]["average_precision"], seed),
        "error_slices": error_slices(binary, predictions[selected], thresholds[selected]),
        "midpoint_labels": {
            "rows": len(ambiguous),
            "risk_quantiles_10_50_90": np.quantile(risk, [.1, .5, .9]).tolist() if risk is not None else None,
            "alert_fraction": float(np.mean(risk >= thresholds[selected])) if risk is not None else None,
        },
    }


def main():
    bundle = joblib.load(MODEL)
    if (digest(METRICS / "split_manifest.csv") != bundle["manifest_sha256"]
            or digest(PROCESSED / "observations.jsonl") != bundle["observations_sha256"]
            or config() != bundle["config"]):
        raise ValueError("Frozen experiment does not match the prepared partition or configuration")
    cohorts = defaultdict(list)
    with (PROCESSED / "observations.jsonl").open(encoding="utf-8") as incoming:
        for line in incoming:
            row = json.loads(line)
            if row["partition"] in COHORTS:
                cohorts[row["partition"]].append(row)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), (PREDICTIONS / "holdouts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("cohort", "record_id", "group", "model", "y", "probability"))
        tests = {}
        for cohort in COHORTS:
            tests[cohort] = score_cohort(bundle, cohorts[cohort], writer)
            print("Scored", cohort, flush=True)
        benchmark = latency(bundle, [r for r in cohorts[COHORTS[0]] if r["y"] is not None])
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    benchmark["evaluation_peak_rss_mib"] = peak_rss / (1024 ** (2 if sys.platform == "darwin" else 1))
    common = set.intersection(*(set(report["models"]) for report in tests.values()))
    write_json(METRICS / "holdouts.json", {
        "selected": bundle["selected"], "base_model": bundle["winner"], "manifest_sha256": bundle["manifest_sha256"],
        "tests": tests, "cpu_benchmark": benchmark,
        "macro_average_precision": {
            model: float(np.mean([report["models"][model]["average_precision"] for report in tests.values()]))
            for model in sorted(common)
        },
    })


if __name__ == "__main__":
    main()
