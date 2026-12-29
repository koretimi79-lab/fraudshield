"""Score the saved model on the untouched test period and write the final numbers.

Run this after the model and thresholds are settled. Going back to retune after
seeing these results would turn the test set into a second validation set.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraudshield.costs import evaluate_threshold
from fraudshield.data import RAW_COLUMNS, REPLAY_FILE, ROOT, load_raw, time_split
from fraudshield.scoring import Scorer

REPORTS = ROOT / "reports"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def bootstrap_pr_auc(y, probability, rounds=1000, seed=42) -> list[float]:
    """95% interval from resampling the test set. Wide, because frauds are few."""
    rng = np.random.default_rng(seed)
    y, probability = np.asarray(y), np.asarray(probability)
    scores = []
    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        scores.append(average_precision_score(y[rows], probability[rows]))
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)


def plot_precision_recall(y, probability, at_review, at_block):
    precision, recall, _ = precision_recall_curve(y, probability)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.step(recall, precision, where="post", color=BLUE, linewidth=2)
    for point, name, offset in ((at_review, "Review", (-12, -20)), (at_block, "Block", (12, 4))):
        ax.plot(point["recall"], point["precision"], "o", color=ORANGE, markersize=9,
                markeredgecolor="white", markeredgewidth=2)  # fmt: skip
        ax.annotate(f"{name} threshold", (point["recall"], point["precision"]), xytext=offset,
                    textcoords="offset points", color=INK,
                    ha="right" if offset[0] < 0 else "left")  # fmt: skip
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    style(ax, "Precision and recall on the test period", "Recall", "Precision")
    fig.savefig(REPORTS / "figures" / "precision_recall.png", dpi=150, bbox_inches="tight")


def plot_cost(review, block):
    table = pd.read_csv(REPORTS / "validation_thresholds.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(table["threshold"], table["cost"], color=BLUE, linewidth=2)
    top = table["cost"].max()
    for x, name in ((review, "review"), (block, "block")):
        ax.axvline(x, color=MUTED, linewidth=1, linestyle="--")
        ax.text(x + 0.01, top * 0.95, f"{name} {x:.2f}", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter("${x:,.0f}")
    style(ax, "Total cost at each threshold (validation period)", "Threshold", "Cost")
    fig.savefig(REPORTS / "figures" / "cost_by_threshold.png", dpi=150, bbox_inches="tight")


def main():
    _, _, test = time_split(load_raw())
    scorer = Scorer()
    y, amount = test["Class"], test["Amount"]
    probability = scorer.probabilities(test)

    at_review = evaluate_threshold(y, probability, amount, scorer.review, scorer.fee)
    at_block = evaluate_threshold(y, probability, amount, scorer.block, scorer.fee)
    results = {
        "run": scorer.metadata["run"],
        "transactions": len(test),
        "frauds": int(y.sum()),
        "fraud_dollars": round(float(amount[y == 1].sum()), 2),
        "pr_auc": round(float(average_precision_score(y, probability)), 4),
        "pr_auc_95_interval": bootstrap_pr_auc(y, probability),
        "at_review": at_review,
        "at_block": at_block,
    }
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    (REPORTS / "test_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    plot_precision_recall(y, probability, at_review, at_block)
    plot_cost(scorer.review, scorer.block)

    # The dashboard replays these rows, so it works without the 150 MB CSV.
    replay = test[[*RAW_COLUMNS, "Class"]].reset_index(drop=True)
    replay.to_parquet(REPLAY_FILE, index=False, compression="zstd")


if __name__ == "__main__":
    main()
