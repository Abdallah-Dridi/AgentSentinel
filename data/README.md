# Data

`make download` verifies five TS-Bench JSONL files against the frozen SHA-256 manifest for revision
`19047a0c4a54f54cc1ddd4a2c597105d8453b819`. It also saves the publisher’s dataset
card, source manifest, statistics and Apache-2.0 notice. Applicable upstream terms still apply.
The downloader can audit the local files with
`.venv/bin/python scripts/download_data.py --offline`.

`make prepare` writes local projected observations to `data/processed/`. The tracked
`results/metrics/` files hold the aggregate audit, row IDs and partition/link decisions,
with benchmark text excluded. The build downloads and parses data as inert JSON. The separately
audited AgentDojo trace sample is optional and is excluded from fitting and scoring.

[TS-Bench revision and license](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819)
