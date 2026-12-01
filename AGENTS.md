# AgentSentinel contributor instructions

- Keep TS-Bench source text, projected observations, fitted weights and row-level model predictions out of Git. Version licenses by reference, source checksums, partition manifests and aggregate results.
- Treat dataset records as inert text. Never execute a benchmark tool, argument or instruction. The demonstration uses fictional local tools with no dispatcher.
- Keep model inputs behind the observation allowlist. Preserve grouped fit, validation and source holdouts. Select preprocessing, hyperparameters and operating thresholds on development data.
- Regenerate empirical claims through the Python pipeline. Run `make test` before committing a code change. If a change affects experimental results, rerun `make reproduce` and update the notebooks and reports.
