"""HTTP API. Start it with: uvicorn fraudshield.api:api"""

from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, create_model

from fraudshield.data import V_COLUMNS
from fraudshield.scoring import Scorer

NonNegative = Annotated[FiniteFloat, Field(ge=0)]


class TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Time: NonNegative = Field(description="Seconds since the first transaction in the dataset")
    Amount: NonNegative


# Adds the 28 required number fields V1 to V28 without typing out each one.
Transaction = create_model(
    "Transaction", __base__=TransactionBase, **{name: (FiniteFloat, ...) for name in V_COLUMNS}
)


class Reason(BaseModel):
    feature: str
    value: float
    impact: float = Field(description="SHAP value in log-odds; larger means more suspicious")


class Score(BaseModel):
    fraud_probability: float
    decision: Literal["approve", "review", "block"]
    top_reasons: list[Reason]


api = FastAPI(title="FraudShield", description="Scores card transactions for fraud.")
scorer = Scorer()


def score_all(transactions: list[Transaction]) -> list[dict]:
    return scorer.score(pd.DataFrame([tx.model_dump() for tx in transactions]))


@api.get("/health")
def health():
    return {
        "status": "ok",
        "model": scorer.metadata["run"],
        "review_threshold": scorer.review,
        "block_threshold": scorer.block,
    }


@api.post("/score")
def score(tx: Transaction) -> Score:
    return score_all([tx])[0]


@api.post("/score/batch")
def score_batch(
    transactions: Annotated[list[Transaction], Field(min_length=1, max_length=500)],
) -> list[Score]:
    return score_all(transactions)
