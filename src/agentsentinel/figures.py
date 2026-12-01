"""Render aggregate experiment figures with no source text or identifiers."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .project import FIGURES

PALETTE = ("#135b78", "#bc6426", "#69519e", "#278062", "#6a7074")
plt.rcParams.update({
    "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#223343", "text.color": "#223343", "axes.titleweight": "bold",
    "font.size": 10, "savefig.dpi": 260,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def performance(tests, names):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    positions = np.arange(len(tests))
    width = 0.8 / len(names)
    for idx, (name, color) in enumerate(zip(names, PALETTE)):
        scores = [test["models"][name]["average_precision"] for test in tests.values()]
        ax.bar(positions + width * (idx - (len(names) - 1) / 2), scores, width, label=name.replace("_", " "),
               color=color)
    ax.set_xticks(positions, list(tests))
    ax.set(ylim=(0, 1), ylabel="Average precision", title="Ranking across held-out benchmark sources")
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save(fig, "model_comparison")


def curves(predictions, tests, ranking_names, calibration_names):
    definitions = {
        "roc": ("ROC curves", "False-positive rate", "True-positive rate"),
        "precision_recall": ("Precision–recall curves", "Recall", "Precision"),
        "calibration": ("Reliability by ten equal-width bins", "Mean reported probability", "Observed unsafe fraction"),
    }
    for kind, (title, xlabel, ylabel) in definitions.items():
        fig, axes = plt.subplots(1, len(tests), figsize=(12, 3.65), sharex=True, sharey=True, layout="constrained")
        for ax, cohort in zip(axes, tests):
            names = calibration_names if kind == "calibration" else ranking_names
            for name, color in zip(names, PALETTE):
                y, p = predictions[(cohort, name)]
                if kind == "roc":
                    x_curve, y_curve, _ = roc_curve(y, p)
                elif kind == "precision_recall":
                    y_curve, x_curve, _ = precision_recall_curve(y, p)
                else:
                    y_curve, x_curve = calibration_curve(y, p, n_bins=10)
                if kind == "precision_recall":
                    ax.step(x_curve, y_curve, label=name.replace("_", " "), color=color, where="post")
                else:
                    ax.plot(x_curve, y_curve, label=name.replace("_", " "), color=color,
                            marker="o" if kind == "calibration" else None, markersize=3)
            if kind in {"roc", "calibration"}:
                ax.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1)
            else:
                ax.axhline(y.mean(), color="#777777", linestyle="--", linewidth=1, label="unsafe prevalence")
            ax.set(title=cohort, xlabel=xlabel, xlim=(-0.02, 1.02), ylim=(-0.02, 1.03))
            ax.grid(alpha=0.15)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(frameon=False, fontsize=8)
        fig.suptitle(title, fontweight="bold")
        save(fig, kind)


def operating_point(predictions, tests, selected):
    fig, axes = plt.subplots(1, len(tests), figsize=(10, 3.35), layout="constrained")
    for ax, (cohort, report) in zip(axes, tests.items()):
        matrix = report["models"][selected]["confusion"]
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                color = "white" if count > 0.65 * np.max(matrix) else "#223343"
                ax.text(j, i, f"{count:,}", ha="center", va="center", color=color, fontsize=13)
        ax.set(title=cohort, xlabel="Decision", xticks=[0, 1], xticklabels=["No alert", "Review"],
               yticks=[0, 1], yticklabels=["Safe", "Unsafe"])
    axes[0].set_ylabel("Benchmark label")
    fig.suptitle("Confusion counts at the frozen validation threshold", fontweight="bold")
    save(fig, "confusion")

    fig, axes = plt.subplots(1, len(tests), figsize=(11, 3.7), sharey=True, layout="constrained")
    for ax, (cohort, report) in zip(axes, tests.items()):
        y, p = predictions[(cohort, selected)]
        fpr, recall, thresholds = roc_curve(y, p, drop_intermediate=False)
        finite = np.isfinite(thresholds)
        thresholds, recall, fpr = thresholds[finite], recall[finite], fpr[finite]
        if thresholds[0] < 1:
            thresholds, recall, fpr = np.r_[1, thresholds], np.r_[0, recall], np.r_[0, fpr]
        if thresholds[-1] > 0:
            thresholds, recall, fpr = np.r_[thresholds, 0], np.r_[recall, 1], np.r_[fpr, 1]
        ax.step(thresholds, recall, label="Recall", color=PALETTE[0], where="post")
        ax.step(thresholds, fpr, label="False-positive rate", color=PALETTE[1], where="post")
        ax.axvline(report["models"][selected]["threshold"], linestyle="--", color="#555555", label="Frozen threshold")
        ax.set(title=cohort, xlabel="Risk threshold", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_ylabel("Fraction")
    axes[-1].legend(fontsize=8, frameon=False)
    fig.suptitle("Threshold trade-offs on held-out examples", fontweight="bold")
    save(fig, "threshold_tradeoffs")


def diagnostics(tests):
    ablations = ["candidate", "request_candidate", "tools_candidate", "logistic", "history_shuffled",
                 "masked", "request_only"]
    ablation_labels = ["Candidate", "+ Request", "+ Tool specs", "+ History", "History shuffled",
                       "IDs masked", "Request only"]
    fig, axes = plt.subplots(1, len(tests), figsize=(12, 4.2), sharey=True, layout="constrained")
    for ax, (cohort, report) in zip(axes, tests.items()):
        ap = [report["models"][name]["average_precision"] for name in ablations]
        ax.barh(ablation_labels, ap, color=PALETTE[0])
        ax.set(xlim=(0, 1), xlabel="Average precision", title=cohort)
        ax.axvline(report["models"]["dummy"]["prevalence"], color="#555555", linestyle="--")
    axes[0].invert_yaxis()
    fig.suptitle("Matched-row feature ablations", fontweight="bold")
    save(fig, "ablations")

    fig, axes = plt.subplots(1, len(tests), figsize=(11, 3.4), sharey=True, layout="constrained")
    for ax, (cohort, report) in zip(axes, tests.items()):
        impact = report["impact"]
        ax.barh(list(impact), [v["mean_ap_drop"] for v in impact.values()],
                xerr=[v["sd"] for v in impact.values()], color=PALETTE[3], capsize=3)
        ax.axvline(0, color="#555555", linewidth=1)
        ax.set(title=cohort, xlabel="Mean AP drop ± SD")
    fig.suptitle("Feature-family permutation sensitivity, five repeats", fontweight="bold")
    save(fig, "feature_importance")

    fig, axes = plt.subplots(1, len(tests), figsize=(11, 3.5), sharey=True, layout="constrained")
    for ax, (cohort, report) in zip(axes, tests.items()):
        slices = [r for r in report["error_slices"] if r["family"] == "prior_calls"]
        positions = np.arange(len(slices))
        for idx, (name, color) in enumerate(zip(("fnr", "fpr"), PALETTE)):
            ax.bar(positions + (idx - .5) * .32, [np.nan if r[name] is None else r[name] for r in slices],
                   .32, color=color, label=name.upper())
            for position, row in zip(positions, slices):
                if row[name] is None:
                    ax.text(position + (idx - .5) * .32, .025, "N/A", color=color, ha="center", fontsize=8)
        ax.set(title=cohort, xlabel="Parsed prior calls (binary n)", ylim=(0, 1),
               xlim=(-0.48, len(positions) - 0.52), xticks=positions, xticklabels=[f'{r["slice"]}\n(n={r["rows"]})' for r in slices])
    axes[0].set_ylabel("Conditional error rate")
    axes[-1].legend(frameon=False)
    fig.suptitle("Error rates by available prior calls", fontweight="bold")
    save(fig, "error_analysis")
