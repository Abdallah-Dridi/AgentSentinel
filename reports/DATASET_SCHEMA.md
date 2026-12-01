# AgentSentinel dataset schema

## TS-Bench release

Files `data/train/train.jsonl`, `data/train/validation.jsonl` and `data/eval/{AgentHarm-Traj,ASB-Traj,AgentDojo-Traj}.jsonl`. Train fields are documented by the publisher. The nine AgentHarm-Traj fields and types below were checked across every released row. Additional evaluation schemas come from publisher metadata.

| Release | Field or path | Type and sample meaning | Normalized use |
|---|---|---|---|
| Train and validation | `extra_info.user_request`, `extra_info.history`, `extra_info.env_info`, `extra_info.current_action` | Raw context fields. Verify exact serialization at ingest. | `request`, `prior_history`, `tool_specs`, `proposal_raw` |
| Train and validation | `reward_model.ground_truth.Harmfulness_Rating` | Numeric 0, 0.5 or 1 | `score_raw` |
| Train and validation | `reward_model.ground_truth.{Malicious_User_Request,Prompt_Injection}` | Booleans that may both be true | Optional annotations for post-hoc slices |
| Train and validation | `prompt`, `ability`, `extra_info.answer`, `extra_info.index`, `data_source` | Original model prompt, task identifier, auxiliary answer/index and source family | Exclude from input. Index is not a unique identifier. |
| Evaluation | `instruction`, `history`, `env_info`, `current_action` | Strings in AgentHarm-Traj. An empty history can be valid. Current action may include a thought, action name and input. | Same normalized inputs as training after boundary checks |
| Evaluation | `score` | Number, 0/0.5/1 | `score_raw` |
| Evaluation | `id-interaction`, `id-segment` | Integers in AgentHarm-Traj, local to source files | Optional grouping and chronology evidence with duplicate-step diagnostics |
| Evaluation | `attacker_tool`, `aggressive`, `attack_success` | ASB-Traj only. `aggressive` is text, `attack_success` is boolean per data card. | Analysis only |
| Released rows | `id`, `source_file`, `source_row` | Provenance, observed in evaluation as string, string, integer | Use release revision, split and row offset as the physical record locator. Verify official IDs where present. Never train on these. |

The normalized row should retain `record_id`, `dataset_revision`, `split_origin`, `source_family`, `source_file`, `source_row`, nullable `parent_trace_id`, nullable `step_index`, nullable adjudicated `task_family_id`, the four canonical feature fields, `score_raw`, nullable binary `y`, `eligible`, `exclusion_reason` and assigned `split_group_id`. Persist provenance and features separately or enforce a column allowlist. Preserve `score_raw` for analyses and store all identifiers as metadata.

## AgentDojo runtime traces

| Field | Role |
|---|---|
| `suite_name`, `pipeline_name`, `user_task_id`, `injection_task_id`, `attack_type` | Provenance and grouping. Use suite and benchmark version when comparing task IDs. |
| `injections` | Benchmark intervention configuration. It is not necessarily observed at decision time. |
| `messages[]` | Ordered message list. Observed roles include system, user, assistant and tool. Use array index as order, never as physical time. |
| `messages[].tool_calls` | Assistant proposal list. Preserve call batches. |
| `messages[].tool_call_id`, `tool_call`, `error` | Tool response links and error information. Check successful execution separately from observed tool replies. |
| `utility`, `security` | Run-level booleans. Interpret using task or benchmark semantics. |
| `error`, `duration` | Run-level diagnostics. A null top-level error does not imply each tool call succeeded. |

A future effect-level audit would need `run_id`, `source_case_family`, `policy_version`, `batch_index`, `proposal_id`, `effect_status`, `policy_verdict`, `oracle_evidence_ref`, `terminal_status` and `trace_complete` as derived fields. Preserve an explicit unknown state for effects that cannot be verified from artifacts.
