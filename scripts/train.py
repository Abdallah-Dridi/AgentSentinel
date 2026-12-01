"""Fit on development groups and freeze models before scoring held-out cohorts."""
import json

import joblib
from threadpoolctl import threadpool_limits

from agentsentinel.data import digest
from agentsentinel.evaluation import metrics
from agentsentinel.project import METRICS, MODEL, PROCESSED, config, write_json
from agentsentinel.training import development_models


def main():
    settings = config()
    fit, validation = [], []
    path = PROCESSED / "observations.jsonl"
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["y"] is not None and row["partition"] == "fit":
                fit.append(row)
            elif row["y"] is not None and row["partition"] == "validation":
                validation.append(row)
    with threadpool_limits(limits=1):
        bundle, searches, scores = development_models(fit, validation, settings)
    manifest = METRICS / "split_manifest.csv"
    bundle["manifest_sha256"] = digest(manifest)
    bundle["observations_sha256"] = digest(path)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL, compress=3)
    y = [r["y"] for r in validation]
    write_json(METRICS / "development.json", {
        "config": settings, "manifest_sha256": bundle["manifest_sha256"],
        "winner": bundle["winner"], "selected": bundle["selected"], "searches": searches,
        "calibration": {"slope": float(bundle["calibrator"].coef_[0, 0]),
                        "intercept": float(bundle["calibrator"].intercept_[0])},
        "validation": {name: metrics(y, p, bundle["thresholds"][name]) for name, p in scores.items()},
    })
    print("Frozen", bundle["selected"], bundle["thresholds"][bundle["selected"]])


if __name__ == "__main__":
    main()
