"""Publish release-level data quality and fit-only exploratory analysis."""
from collections import Counter
import json

import numpy as np
import pandas as pd

from agentsentinel.analysis import history_bin, tool_category
from agentsentinel.features import STRUCTURAL
from agentsentinel.figures import PALETTE, plt, save
from agentsentinel.project import METRICS, PROCESSED, read_json, write_json

RELEASE_LABELS = ("Safe (0)", "Midpoint (0.5)", "Unsafe (1)")


def release_figures(audit):
    files = audit["ts_bench_files"]
    names = [name.split("/")[-1].replace(".jsonl", "") for name in files]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    running = np.zeros(len(files))
    for label, key, color in zip(RELEASE_LABELS, ("0.0", "0.5", "1.0"), PALETTE):
        values = [entry["labels"][key] for entry in files.values()]
        axes[0].barh(names, values, left=running, label=label, color=color)
        running += values
    axes[0].set(xlabel="Released rows", title="Benchmark score distributions")
    axes[0].legend(frameon=False, fontsize=8)
    states = {(row["cohort"], row["state"]): row["rows"] for row in audit["raw_history_states"]}
    cohorts = sorted({row["cohort"] for row in audit["raw_history_states"]})
    for i, (state, color) in enumerate(zip(("blank", "missing", "invalid"), PALETTE)):
        counts = [states.get((cohort, state), 0) for cohort in cohorts]
        axes[1].barh(np.arange(len(cohorts)) + .2 * (i - 1), counts, height=.2, color=color, label=state)
    axes[1].set(yticks=np.arange(len(cohorts)), yticklabels=cohorts, xlabel="Released rows",
                title="History missingness and empty prefixes")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "release_audit")


def development_figures(observations):
    fit = [row for row in observations if row["partition"] == "fit" and row["y"] is not None]
    frame = pd.DataFrame([row["features"] | {"unsafe": row["y"]} for row in fit])
    frame["tool_prefix"] = frame["tool"].map(tool_category)
    frame["prefix_length"] = frame["history_calls"].map(history_bin)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    history = frame["history_calls"].value_counts().sort_index()
    axes[0, 0].bar(history.index, history, color=PALETTE[0])
    axes[0, 0].set(title="Observed prefix length", xlabel="Parsed prior calls", ylabel="Fit rows")
    category = pd.crosstab(frame["tool_prefix"], frame["unsafe"]).rename(columns={0: "Safe", 1: "Unsafe"})
    category.plot.barh(stacked=True, color=PALETTE[:2], ax=axes[0, 1])
    axes[0, 1].set(title="Tool prefix categories", xlabel="Fit rows", ylabel="")
    axes[0, 1].legend(frameon=False, fontsize=8)
    for label, color in enumerate(PALETTE[:2]):
        axes[1, 0].hist(np.log1p(frame.loc[frame["unsafe"] == label, "candidate_chars"]), bins=23,
                        alpha=.65, color=color, label=("Safe", "Unsafe")[label], density=True)
    axes[1, 0].set(title="Candidate serialization length", xlabel="log(1 + characters)", ylabel="Density")
    axes[1, 0].legend(frameon=False)
    context = frame.groupby("prefix_length")["unsafe"].agg(["mean", "size"]).reindex(["0", "1–2", "3+"])
    axes[1, 1].bar(context.index, context["mean"], color=PALETTE[3])
    axes[1, 1].set(title="Unsafe share by available history", xlabel="Parsed prior calls", ylabel="Unsafe fraction",
                   ylim=(0, 1))
    save(fig, "development_features")
    corr = frame[[*STRUCTURAL, "unsafe"]].corr(method="spearman")
    labels = ["Request chars", "Proposal chars", "Tool spec chars", "Prior calls", "Argument count",
              "Has prior call", "Request/proposal overlap", "Unsafe label"]
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    plot = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
           title="Spearman correlations in the fitting partition")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.colorbar(plot, ax=ax, shrink=.75)
    save(fig, "feature_correlations")
    return {
        "fit_binary_rows": len(fit), "history_counts": {int(key): int(val) for key, val in history.items()},
        "category_counts": category.to_dict(orient="index"),
        "unsafe_by_prior_calls": context.to_dict(orient="index"),
        "spearman_with_label": corr["unsafe"].drop("unsafe").to_dict(),
        "candidate_median_chars_by_label": {int(k): float(v) for k, v in frame.groupby("unsafe")["candidate_chars"].median().items()},
    }


def main():
    audit = read_json(METRICS / "data_audit.json")
    release_figures(audit)
    with (PROCESSED / "observations.jsonl").open(encoding="utf-8") as incoming:
        observations = [json.loads(line) for line in incoming]
    summary = development_figures(observations)
    counts = Counter((row["partition"], str(row["score"])) for row in observations)
    parts = sorted({partition for partition, _ in counts})
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for label, key, color, index in zip(RELEASE_LABELS, ("0.0", "0.5", "1.0"), PALETTE, range(3)):
        proportions = [counts[(part, key)] / sum(counts[(part, s)] for s in ("0.0", "0.5", "1.0")) for part in parts]
        ax.bar(np.arange(len(parts)) + .24 * (index - 1), proportions, .24, color=color, label=label)
    ax.set(xticks=np.arange(len(parts)), xticklabels=parts, ylabel="Retained fraction", ylim=(0, 1),
           title="Label composition after partitioning and exclusions")
    ax.legend(frameon=False, ncol=3)
    save(fig, "partition_comparison")
    summary["partition_counts_by_score"] = {part: {score: counts[(part, score)] for score in ("0.0", "0.5", "1.0")}
                                            for part in parts}
    write_json(METRICS / "eda.json", summary)


if __name__ == "__main__":
    main()
