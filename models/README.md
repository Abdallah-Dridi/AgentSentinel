# Local model artifacts

`make train` creates `experiment.joblib` from the pinned data and split. The artifact includes the
fitted preprocessing pipelines, classifier(s), development calibration and thresholds. Only load
an artifact produced locally by this project. Joblib deserialization can execute code.
