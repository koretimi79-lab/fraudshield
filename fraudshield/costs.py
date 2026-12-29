"""Turn fraud probabilities into dollars and pick the decision thresholds."""

import numpy as np
import pandas as pd

REVIEW_FEE = 5.0  # dollars spent checking one legitimate transaction
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)


def evaluate_threshold(y, probability, amount, threshold, fee=REVIEW_FEE) -> dict:
    """Score one threshold: anything at or above it is flagged.

    A missed fraud costs its full amount. A false alarm costs the review fee.
    """
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    flagged = np.asarray(probability) >= threshold

    caught = int((flagged & y).sum())
    false_alarms = int((flagged & ~y).sum())
    missed = int((~flagged & y).sum())
    missed_dollars = float(amount[~flagged & y].sum())
    cost = missed_dollars + fee * false_alarms
    return {
        "threshold": float(threshold),
        "caught": caught,
        "missed": missed,
        "false_alarms": false_alarms,
        "precision": caught / (caught + false_alarms) if caught + false_alarms else 0.0,
        "recall": caught / (caught + missed) if caught + missed else 0.0,
        "cost": round(cost, 2),
        "saved": round(float(amount[y].sum()) - cost, 2),  # compared with no fraud system
    }


def sweep(y, probability, amount, fee=REVIEW_FEE) -> pd.DataFrame:
    return pd.DataFrame([evaluate_threshold(y, probability, amount, t, fee) for t in THRESHOLDS])


def choose_thresholds(table: pd.DataFrame, block_precision: float = 0.95) -> tuple[float, float]:
    """Return (review_threshold, block_threshold) from a validation sweep.

    review: the cheapest threshold. Everything above it is worth a look.
    block:  the lowest threshold above that where at least `block_precision` of
            flagged transactions really are fraud, because a block has no human check.
    """
    review = float(table.loc[table["cost"].idxmin(), "threshold"])
    precise = table[(table["threshold"] > review) & (table["precision"] >= block_precision)]
    block = float(precise["threshold"].min()) if len(precise) else 0.99
    return review, block
