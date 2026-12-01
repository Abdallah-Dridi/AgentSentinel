# Feasibility work item for first executed violations

**Status** Open research question. The released experiment screens current proposals.

Define the prediction timestamp after completed execution batch $t$, before a new proposal is available. If $T$ is the first verified out-of-scope committed effect, estimate the probability of $t<T\leq t+k$ for $k\in\{1,3,5\}$. Use complete event horizons or an explicit censoring model. Failed attempts require their own policy definition.

## Acceptance checks

- Resolve immutable raw trace identifiers, original task seeds and policy versions. Demonstrate a stable join to initial state, executed calls, committed effects and terminal status.
- Check ordering within multi-call batches. Preserve unknown verdicts for incomplete traces, ambiguous effects and unrecoverable terminal state.
- Double-annotate and adjudicate a pilot containing successful violations, blocked or failed actions, normal completion and incomplete traces. Compare earliest events against independent end-of-run verdicts.
- Quantify independently linked positive and negative families, censoring and missingness by cohort. Freeze group holdouts before estimating lead time or horizon performance.

The supplied assessment identifies AuthorizationBench as a candidate for this audit. Its run-level verdicts cannot establish the first effect without reconstruction and event-level validation. [Dataset assessment](DATASET_ASSESSMENT.md)
