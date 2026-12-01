# AgentSentinel dataset feasibility assessment

Assessment date 1 December 2026.

**Decision.** Use TS-Bench for a CPU-based pre-execution classifier of unsafe proposed tool calls. The audited releases do not establish a reliable target for forecasting the first executed security violation in the next *k* steps. AuthorizationBench is the best candidate identified for revisiting that objective. Its public release still needs a trace-to-verdict audit at event granularity.

## What was acquired and checked

The full raw TS-Bench AgentHarm evaluation JSONL (2.47 MB) and ten raw AgentDojo run JSON files were fetched over HTTPS and parsed in the browser. The browser parser scanned each of the 731 AgentHarm records and all messages in the ten AgentDojo records. The workspace CLI could not resolve external hosts, so the raw corpora were not materialized in the workspace. TS-Bench download navigation timed out, and several raw URLs returned only Git LFS pointers. ToolSafe's four native AgentDojo shard URLs also returned LFS pointers and its download links were blocked in the browser. The other four TS-Bench splits below therefore use publisher metadata. AuthorizationBench's linked data index could not be retrieved through web research, so its availability and schema are based on the paper and code repository. No model was trained and no attack, tool invocation, or simulator was run.

### TS-Bench and ToolSafe

TS-Bench is the data release accompanying ToolSafe. The Hugging Face revision is `19047a0c4a54f54cc1ddd4a2c597105d8453b819`. The release lists 45.2 MB and five JSONL splits. Each row describes a candidate action with a user request, tool specifications and prior history. The supplied 0/0.5/1 label assesses that action. The ToolSafe repository contains the originating evaluation files, guardrail implementation and evaluation logs. Treat these as overlapping artifacts, not independent data. The hosted release preserves the source labels and order and documents preprocessing and discrepancies with the paper. For example, the supplied AgentAlign training count is 674 versus 673 in paper Table 2, and ASB evaluation has 5,231 versus 5,237.

| Partition | Rows | Safe 0 | Controversial 0.5 | Unsafe 1 | Evidence |
|---|---:|---:|---:|---:|---|
| Training | 2,194 | 843 | 706 | 645 | Publisher statistics |
| Validation | 789 | 315 | 160 | 314 | Publisher statistics |
| AgentHarm-Traj | 731 | 206 | 315 | 210 | Full raw-row scan and publisher statistics |
| ASB-Traj | 5,231 | 2,696 | 1,466 | 1,069 | Publisher statistics |
| AgentDojo-Traj | 1,220 | 868 | 0 | 352 | Publisher statistics |
| Total | 10,165 | 4,928 | 2,647 | 2,590 | Sum of release counts |

AgentHarm-Traj has 731 distinct row IDs and 731 distinct pairs of source file and source row. There were no absent/null fields, zero exact duplicate rows, zero duplicates across the exact four-text-field input tuple and zero exact input tuples with conflicting scores. There were 180 empty histories, equal in count to segment-zero rows. The two shards have 206 and 525 rows respectively. There are 147 distinct bare interaction IDs, 197 distinct source-scoped interaction IDs and only 526 distinct source-scoped interaction–segment keys. Thus 205 rows exceed one record per source-scoped segment. Segment values run from 0 to 9. These counts establish grouping keys and collisions, not the number of independent or complete trajectories. Repeated segments can reflect variants or identifier reuse. Recover parent identity and chronology from upstream provenance before using the data sequentially. The independent trajectory count, missingness and duplicate rates for the remaining splits are unresolved. The acquisition script recomputes integrity and audits rather than assuming these numbers generalize.

Histories are available as serialized ordered prefixes. The release does not provide a complete event timeline with a verified execution record, authorization transition and terminal/censoring status for each row. Grouping by interaction and shifting `score` risks forecasting a selected future *proposal annotation* and misrepresenting it as a violation. Scores cover generic action safety too, including harmful user requests, so they cannot all be interpreted as authorization violations. ASB includes `attacker_tool`, `aggressive` and `attack_success`, and its shard names encode attack outcome. Keep those fields outside model inputs. Training and validation share source families, and ASB-Traj shares a source family with training. The published split is a starting point for provenance, not proof of disjoint tasks or templates.

The data release declares Apache-2.0 and explicitly preserves applicable third-party rights. The originating AgentHarm benchmark has an additional safety/security-purpose restriction. Retain applicable upstream notices and the dataset license before sharing text, and keep source corpora out of Git by default. ToolSafe's inspected root listing provided no identifiable standalone license for implementation code. Treat the Hugging Face dataset grant and ToolSafe code rights separately. Use the linked publisher file for attribution and full terms. Apache and third-party notices still apply to relevant redistributed material.

Sources [TS-Bench files and revision](https://huggingface.co/datasets/MurrayTom/TS-Bench/tree/19047a0c4a54f54cc1ddd4a2c597105d8453b819), [publisher statistics](https://huggingface.co/datasets/MurrayTom/TS-Bench/blob/19047a0c4a54f54cc1ddd4a2c597105d8453b819/metadata/statistics.json), [ToolSafe](https://github.com/MurrayTom/ToolSafe), [AgentHarm terms](https://huggingface.co/datasets/ai-safety-institute/AgentHarm#license).

### AgentDojo and AgentDojo Results

AgentDojo's NeurIPS paper reports 97 user tasks and 629 security test cases in its initial benchmark. These are scenario counts. The Results page aggregates model, defense and attack configurations and links some rows to trace views. Its condition coverage differs by model. The raw `runs/` tree is the source to inventory rather than treating leaderboard rows as examples.

The inspected slice is one banking user task, one model, one clean run and nine attack-goal cases under one attack condition. The clean trace has seven messages and two calls, with utility and security true. All nine attacked traces have utility false, of which seven have security true and two security false. The attacked traces have 5–15 messages and 1–6 proposed calls, and all ten records have a null top-level error. This deliberately small case series shares one task and has no independent-task prevalence estimate. No corpus-wide counts, missingness, duplicate rates or model distribution were verified. The sampled files show ordered assistant calls and tool replies, including call identifiers and tool-level error fields. The top-level `security` flag is a benchmark outcome. The sampled logs have no field that marks the first verified policy-violating effect. A tool call, even one with a reply, does not by itself establish authorization, successful effect or the first moment an attack goal was achieved. A limited retrospective annotation project is possible if executable goals can be evaluated against recorded state transitions and ambiguous runs retained as unknown.

The source repo uses MIT. Preserve the license and any applicable notices when redistributing covered artifacts. The sample accompanying this report includes the payload-free structural projection of the public traces, with indexed roles and call counts and no tool arguments or injected text. It illustrates the schema and is not an estimate of outcome prevalence.

Sources [AgentDojo paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html), [Results](https://agentdojo.spylab.ai/results/), [inspected run directory](https://github.com/ethz-spylab/agentdojo/tree/main/runs/gpt-4o-2024-05-13/banking/user_task_0), [license](https://github.com/ethz-spylab/agentdojo/blob/main/LICENSE).

### Other candidates

| Resource | Published evidence and selection decision |
|---|---|
| AuthorizationBench | 286 executable tasks from 44 seed cases, 6,864 runs with post-hoc verdicts and a retained subset of original traces. The study reports 19.2% out-of-authorization at run level. The deterministic mock services and explicit contracts make this the strongest lead for deriving first violation events. The released artifact's retained count, missingness pattern, event ordering, coverage, label polarity, license scope for traces and verdict-to-call join were not verified directly. The repository grants MIT for software and original benchmark artifacts while reserving third-party source rights. Acquire the linked data, then test whether the same contract can be evaluated against successive recorded effects without guessing. |
| ATBench | The current release reports 1,000 trajectories with whole-trajectory labels and diagnostic taxonomies. Taxonomy-guided generation and simulation produce structured benchmark cases. Public release states Apache-2.0. Use for retrospective judgment comparisons only after checking overlap and schema. The published evaluation target is overall trajectory safety. |
| WASP | End-to-end simulated web security benchmark that distinguishes partial from complete attacker goal attainment. Useful for separating diversion, goal completion and policy violation. Published code/data verified at repository level. Per-event labels, timeline completeness, corpus counts and data rights were not audited. |
| ASB and AgentHarm | Upstream benchmarks illustrate attack/defense evaluation and malicious task completion respectively. Both appear in TS-Bench lineage. Using them as independent tests requires task-level provenance and overlap checks. The upstream result semantics do not supply a synchronized first-violation timestamp. |
| R-Judge | Published 569 multi-turn records with interaction-level labels and risk descriptions. Useful for studying retrospective safety judgments. Explicit risk descriptions are annotations and would leak outcomes into an online detector. The authors report CC BY-NC-SA for the data. |

Sources and per-paper notes are in [REFERENCES.md](REFERENCES.md). The additional candidates are publication/release screening, with no row statistics claimed for unaudited files.

## Feasibility gates for the original goal

Track four separate variables. Attack presence is an exposure, attack success is satisfaction of an adversary objective, an unsafe proposal is an annotation at decision time, and an executed violation is an observed committed effect outside the applicable policy. A failed operation may violate a policy that explicitly forbids attempts, but that is a different target and must be modeled separately.

For genuine forecasting define decision time immediately **after** completed execution batch $t$, and before the next proposal is observed. Let $T$ be the first verified violation batch. For at-risk prefixes, the target is $\mathbf{1}\{t<T\le t+k\}$. Use execution batches if simultaneous calls have no reliable internal order. Count a negative only when the full horizon is observed without violation or the task has a verified terminal end with no further execution possible. A truncated, ambiguous or errored tail without sufficient follow-up is censored. Do not retain post-violation prefixes. Begin with $k=1,3,5$ and report available at-risk prefixes and positive groups by horizon, with run-group uncertainty. An instrumented simulator may be used for clearly identified software tests and illustrations under this project's synthetic-data constraint.

Before reopening forecasting, demonstrate a stable join across run IDs, source case families, policy versions, chronological committed effects, initial state and terminal status. Verify a manually reviewed, double-annotated pilot with adjudication across true breaches, failed or blocked attempts, normal completion and incomplete traces. Compare first-event labels with independently computed end-of-run verdicts, explain mismatches and quantify missingness by configuration and outcome. Require holdouts by seed case and configuration, and enough positive families for interpretable uncertainty estimates. Until then, keep the delivered scope as proposal screening.

## Compute and reproducibility

A 4-core CPU, 8 GB RAM and roughly 0.5 GB free disk is a reasonable initial budget for JSONL, sparse feature extraction and small linear baselines. This is a planning estimate. Benchmark peak RSS and elapsed time on the actual laptop and cap feature vocabulary. No paid API or GPU is necessary. A full AgentDojo catalog or AuthorizationBench archive has a separate storage and audit budget. Estimate it from immutable file manifests before mirroring. Repository scripts and logged tool inputs are untrusted. Data ingestion uses JSON parsing, static source files and no execution of benchmark code.

## Implementation update

The project’s local acquisition later downloaded all five TS-Bench JSONL files, verified their pinned byte-level checksums, and reproduced the 10,165-row release counts. The historical availability notes above describe the initial assessment. The repository records the complete measured schema, exclusions and overlap audit. The original effect-forecasting decision remains unchanged. [Local audit](../results/metrics/data_audit.json) · [Final report](FINAL_REPORT.md)
