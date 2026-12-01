"""Render the published aggregate figures from the scoring artifacts."""
from collections import defaultdict
import csv

import numpy as np

from agentsentinel.figures import curves, diagnostics, operating_point, performance
from agentsentinel.project import METRICS, PREDICTIONS, read_json


def main():
    report = read_json(METRICS / "holdouts.json")
    tests, selected = report["tests"], report["selected"]
    ranking_names = list(dict.fromkeys((selected, "random_forest", "gradient_boosting", "candidate")))
    calibration_names = list(dict.fromkeys(("dummy", "logistic", "random_forest", "gradient_boosting", selected)))
    names = set(ranking_names) | set(calibration_names)
    values = defaultdict(list)
    with (PREDICTIONS / "holdouts.csv").open(newline="", encoding="utf-8") as incoming:
        for row in csv.DictReader(incoming):
            if row["model"] in names:
                values[(row["cohort"], row["model"])].append((int(row["y"]), float(row["probability"])))
    predictions = {key: (np.array(rows)[:, 0].astype(int), np.array(rows)[:, 1]) for key, rows in values.items()}
    performance(tests, ("dummy", *ranking_names))
    curves(predictions, tests, ranking_names, calibration_names)
    operating_point(predictions, tests, selected)
    diagnostics(tests)


if __name__ == "__main__":
    main()
