"""Download creditcard.csv and check it is the full dataset.

This is Kaggle's "Credit Card Fraud Detection" dataset (mlg-ulb/creditcardfraud).
TensorFlow hosts the same file for its imbalanced-data tutorial, so no Kaggle
account is needed. A copy downloaded from Kaggle into data/ works too.
"""

import urllib.request

from fraudshield.data import RAW_CSV, load_raw

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def main():
    if not RAW_CSV.exists():
        RAW_CSV.parent.mkdir(exist_ok=True)
        print(f"Downloading about 150 MB from {URL}")
        partial = RAW_CSV.with_suffix(".csv.part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(RAW_CSV)

    df = load_raw()
    if (len(df), int(df["Class"].sum())) != (284_807, 492):
        raise SystemExit("Unexpected row counts. Delete data/creditcard.csv and try again.")
    print(f"Ready: {len(df):,} transactions, {df['Class'].sum()} fraud")


if __name__ == "__main__":
    main()
