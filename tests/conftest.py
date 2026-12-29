import pandas as pd
import pytest

from fraudshield.data import RAW_COLUMNS, REPLAY_FILE
from fraudshield.scoring import Scorer


@pytest.fixture(scope="session")
def scorer():
    return Scorer()


@pytest.fixture(scope="session")
def transactions():
    """Real transactions from the test period."""
    return pd.read_parquet(REPLAY_FILE)


@pytest.fixture
def transaction(transactions):
    return transactions.loc[0, RAW_COLUMNS].to_dict()
