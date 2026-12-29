import pandas as pd
import pytest

from fraudshield.costs import choose_thresholds, evaluate_threshold, sweep
from fraudshield.data import FEATURES, V_COLUMNS, make_features, time_split


def test_split_keeps_time_order_and_every_row():
    df = pd.DataFrame({"Time": range(99, -1, -1)})
    train, val, test = time_split(df)
    assert (len(train), len(val), len(test)) == (70, 15, 15)
    assert train["Time"].max() < val["Time"].min()
    assert val["Time"].max() < test["Time"].min()


def test_hour_wraps_around_on_the_second_day():
    df = pd.DataFrame({name: [0.0, 0.0] for name in V_COLUMNS} | {"Amount": 1.0})
    df["Time"] = [3 * 3600, 27 * 3600 + 10]
    features = make_features(df)
    assert list(features.columns) == FEATURES
    assert features["Hour"].tolist() == [3, 3]


def test_cost_counts_missed_amounts_and_review_fees():
    result = evaluate_threshold(
        y=[1, 1, 0, 0], probability=[0.9, 0.1, 0.8, 0.1], amount=[100, 40, 7, 9], threshold=0.5
    )
    assert (result["caught"], result["missed"], result["false_alarms"]) == (1, 1, 1)
    assert result["cost"] == 45  # $40 missed fraud + one $5 review
    assert result["saved"] == 95  # $140 of fraud with no system, minus that $45
    assert result["precision"] == result["recall"] == 0.5


def test_thresholds_are_cheapest_then_most_precise():
    table = sweep(y=[1, 0, 0, 1], probability=[0.9, 0.6, 0.2, 0.4], amount=[100, 1, 1, 100])
    review, block = choose_thresholds(table)
    assert (review, block) == (0.21, 0.61)
    assert table.loc[table["threshold"] == review, "cost"].item() == pytest.approx(5)
