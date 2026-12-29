import json

import numpy as np
import pytest

from fraudshield.data import FEATURES, ROOT, make_features
from fraudshield.scoring import top_reasons


def test_decisions_change_exactly_at_the_thresholds(scorer):
    assert scorer.decide(scorer.review - 0.001) == "approve"
    assert scorer.decide(scorer.review) == "review"
    assert scorer.decide(scorer.block - 0.001) == "review"
    assert scorer.decide(scorer.block) == "block"


def test_shap_impacts_add_up_to_the_model_output(scorer, transactions):
    features = make_features(transactions.head(50))
    total = scorer.explainer.shap_values(features).sum(axis=1) + scorer.explainer.expected_value
    log_odds = scorer.model.predict(features, output_margin=True)
    np.testing.assert_allclose(total, log_odds, atol=1e-3)


def test_top_reasons_are_sorted_and_only_point_toward_fraud():
    impact = np.zeros(len(FEATURES))
    impact[[2, 5, 7]] = [0.5, 2.0, -3.0]
    reasons = top_reasons(np.arange(len(FEATURES)), impact)
    assert [r["feature"] for r in reasons] == ["V6", "V3"]


def test_saved_model_reproduces_the_reported_test_results(scorer, transactions):
    reported = json.loads((ROOT / "reports" / "test_metrics.json").read_text())
    is_fraud = transactions["Class"] == 1
    flagged = scorer.probabilities(transactions) >= scorer.review
    assert int((flagged & is_fraud).sum()) == reported["at_review"]["caught"]
    assert int((flagged & ~is_fraud).sum()) == reported["at_review"]["false_alarms"]
    assert reported["at_review"]["threshold"] == pytest.approx(scorer.review)
