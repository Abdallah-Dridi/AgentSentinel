"""Shared paths and configuration for repository entry points."""
import json
from pathlib import Path

import yaml

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
METRICS = Path("results/metrics")
FIGURES = Path("results/figures")
PREDICTIONS = Path("results/predictions")
MODEL = Path("models/experiment.joblib")


def config():
    return yaml.safe_load(Path("configs/experiment.yaml").read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
