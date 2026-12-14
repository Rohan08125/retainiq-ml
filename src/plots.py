import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def training_plots(report, target):
    table = pd.DataFrame(report["validation"])
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(table, x="average_precision", y="model", ax=ax)
    ax.set(xlabel="Validation average precision", ylabel=None, xlim=(0, 1))
    save(fig, target / "model-comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, result in report["validation_curves"].items():
        axes[0].plot(result["roc"]["fpr"], result["roc"]["tpr"], label=name)
        axes[1].plot(result["pr"]["recall"], result["pr"]["precision"], label=name)
    calibration = report["test_curves"]["calibration"]
    axes[2].plot(calibration["predicted"], calibration["observed"], marker="o")
    for axis in (axes[0], axes[2]):
        axis.plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Validation ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Validation precision–recall")
    axes[2].set(xlabel="Mean score", ylabel="Observed churn rate", title="Winner test reliability")
    axes[1].legend(fontsize=7)
    save(fig, target / "model-curves.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for row, axis in zip(report["validation"], axes.flat):
        sns.heatmap(row["confusion_matrix"], annot=True, fmt="d", cbar=False, cmap="Blues", ax=axis)
        axis.set(title=row["model"], xlabel="Predicted", ylabel="Observed")
    save(fig, target / "validation-confusion.png")

    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(report["test"]["confusion_matrix"], annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax)
    ax.set(title="Selected model · test", xlabel="Predicted", ylabel="Observed")
    save(fig, target / "test-confusion.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    explanation = report["explainability"]
    top = list(explanation["global"])[:10]
    values = pd.DataFrame(explanation["summary"]).query("feature in @top")
    sns.stripplot(values, x="contribution", y="feature", order=top, hue="contribution",
                  palette="coolwarm", legend=False, alpha=.65, ax=ax)
    ax.axvline(0, color="black", alpha=.4)
    ax.set(title=explanation["method"], xlabel="Signed probability contribution", ylabel=None)
    save(fig, target / "explanation-summary.png")

    trade = pd.DataFrame(report["threshold_tradeoffs"])
    selected = trade.sort_values(["cost_per_customer", "threshold"], ascending=[True, False]).iloc[0]
    default = trade.loc[trade.threshold.eq(.5)].iloc[0]
    fig, (performance, cost) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    performance.plot(trade.threshold, trade.precision, label="Precision", color="#1d4ed8")
    performance.plot(trade.threshold, trade.recall, label="Recall", color="#0f766e")
    performance.set(ylabel="Validation metric", ylim=(0, 1.04))
    performance.legend(loc="upper right")
    cost.plot(trade.threshold, trade.cost_per_customer, color="#7e22ce")
    cost.set(xlabel="Decision threshold", ylabel="Assumed cost / customer ($)", xlim=(0, 1))
    for row, color in [(selected, "#7e22ce"), (default, "#64748b")]:
        for axis in (performance, cost):
            axis.axvline(row.threshold, color=color, ls="--", alpha=.7)
        cost.scatter(row.threshold, row.cost_per_customer, color=color, zorder=3,
                     label=f"{row.threshold:.2f} cutoff · ${row.cost_per_customer:.2f}/customer")
    cost.legend(loc="upper left")
    fig.suptitle("Validation threshold trade-off")
    save(fig, target / "threshold-tradeoff.png")
