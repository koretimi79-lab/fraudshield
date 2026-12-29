"""Load the saved model and turn transactions into decisions with reasons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from fraudshield.data import FEATURES, ROOT, make_features

ARTIFACTS = ROOT / "artifacts"


class Scorer:
    def __init__(self, folder: Path = ARTIFACTS):
        self.metadata = json.loads((Path(folder) / "metadata.json").read_text())
        if self.metadata["features"] != FEATURES:
            raise ValueError("The saved model used different features. Run scripts.train again.")
        self.review = self.metadata["review_threshold"]
        self.block = self.metadata["block_threshold"]
        self.fee = self.metadata["review_fee"]
        self.model = XGBClassifier()
        self.model.load_model(Path(folder) / "model.json")
        self.explainer = shap.TreeExplainer(self.model)

    def decide(self, probability: float) -> str:
        if probability >= self.block:
            return "block"
        if probability >= self.review:
            return "review"
        return "approve"

    def probabilities(self, transactions: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(make_features(transactions))[:, 1]

    def score(self, transactions: pd.DataFrame) -> list[dict]:
        """One result per row: probability, decision, and top reasons."""
        features = make_features(transactions)
        probabilities = self.model.predict_proba(features)[:, 1]
        impacts = self.explainer.shap_values(features)
        return [
            {
                "fraud_probability": round(float(p), 4),
                "decision": self.decide(p),
                "top_reasons": top_reasons(row, impact),
            }
            for p, row, impact in zip(probabilities, features.to_numpy(), impacts, strict=True)
        ]


def top_reasons(row, impact, count: int = 3) -> list[dict]:
    """The features that pushed this transaction hardest toward fraud.

    Impact is a SHAP value in log-odds. Features that pushed toward "legitimate"
    are left out, so a very safe transaction can have fewer than three reasons.
    """
    strongest = np.argsort(impact)[::-1][:count]
    return [
        {
            "feature": FEATURES[i],
            "value": round(float(row[i]), 4),
            "impact": round(float(impact[i]), 4),
        }
        for i in strongest
        if impact[i] > 0
    ]
