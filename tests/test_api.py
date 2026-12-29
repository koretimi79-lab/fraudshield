import pytest
from fastapi.testclient import TestClient

from fraudshield.api import api
from fraudshield.data import RAW_COLUMNS

client = TestClient(api)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_score_returns_the_documented_shape(transaction):
    response = client.post("/score", json=transaction)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"fraud_probability", "decision", "top_reasons"}
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"approve", "review", "block"}
    assert len(body["top_reasons"]) <= 3


@pytest.mark.parametrize(
    "change",
    [
        {"Amount": -1},
        {"Amount": "lots"},
        {"Time": -5},
        {"V1": None},
        {"V1": "nan"},
        {"V1": "inf"},
        {"V29": 1.0},
    ],
)
def test_bad_values_are_rejected(transaction, change):
    assert client.post("/score", json=transaction | change).status_code == 422


@pytest.mark.parametrize("field", ["Time", "V14", "Amount"])
def test_missing_fields_are_rejected(transaction, field):
    del transaction[field]
    assert client.post("/score", json=transaction).status_code == 422


def test_batch_matches_single_scores(transactions):
    rows = transactions[RAW_COLUMNS].head(5).to_dict("records")
    batch = client.post("/score/batch", json=rows).json()
    assert batch == [client.post("/score", json=row).json() for row in rows]


def test_batch_size_is_limited(transaction):
    assert client.post("/score/batch", json=[]).status_code == 422
    assert client.post("/score/batch", json=[transaction] * 501).status_code == 422
