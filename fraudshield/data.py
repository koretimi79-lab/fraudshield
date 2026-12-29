"""Load the transactions, split them by time, and build model features."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "creditcard.csv"
REPLAY_FILE = ROOT / "data" / "test_transactions.parquet"

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *V_COLUMNS, "Amount"]
FEATURES = [*V_COLUMNS, "Amount", "Hour"]


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m scripts.download_data")
    return pd.read_csv(path)


def time_split(df: pd.DataFrame, train: float = 0.70, val: float = 0.15):
    """Oldest 70% for training, next 15% for validation, newest 15% for testing.

    A random split would let the model train on transactions that happened after
    the ones it is graded on, which is information a live system never has.
    """
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    train_end = int(len(df) * train)
    val_end = int(len(df) * (train + val))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction columns into the columns the model expects.

    Raw `Time` counts seconds since the first transaction, so every future value
    is larger than anything seen in training. Hour of day repeats, so it carries over.
    """
    features = df[[*V_COLUMNS, "Amount"]].astype(float)
    features["Hour"] = (df["Time"] // 3600) % 24
    return features[FEATURES]
