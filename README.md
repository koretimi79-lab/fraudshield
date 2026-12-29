# 🛡️ FraudShield

FraudShield scores card transactions for fraud in real time. Each one gets a fraud score, a decision (approve, review or block) and the top reasons behind it. The model is trained on 284,807 real European card transactions, of which 492 (0.17%) are fraud. It is graded on a later period that it never saw.

![Dashboard after replaying the full test period](docs/dashboard.png)

## Results

Final numbers on the test period: the newest 42,722 transactions, 52 of them fraud. The model and thresholds were chosen before this data was scored.

| Threshold | Fraud caught | False alarms | Precision | Recall | Money saved |
|---|---|---|---|---|---|
| Review or block (score ≥ 0.05) | 39 of 52 | 36 | 52% | 75% | $3,616 |
| Block only (score ≥ 0.51) | 39 of 52 | 7 | 85% | 75% | $3,761 |

**PR-AUC is 0.765** (95% interval 0.65 to 0.87). Money saved is measured against having no fraud system, which would have lost $6,169.

What these numbers say:

- **The test score is lower than validation (0.864).** With about 50 frauds in each period, a few cases move the score a lot, which is why the interval is wide.
- **The review band did not pay off on the test period.** On validation it caught 5 more frauds. On test it caught none and added 29 false alarms.
- **Blocking is less precise than planned.** The block threshold gave 96% precision on validation and 85% on test.

![Precision and recall on the test period](reports/figures/precision_recall.png)

### Experiments

Twelve runs, compared by PR-AUC on the validation period and logged to MLflow:

| Run | What it tries | Validation PR-AUC |
|---|---|---|
| **xgb_slow** (chosen) | 800 trees, slower learning, row and column sampling | **0.864** |
| xgb_unweighted | No correction for rare fraud | 0.861 |
| xgb_deep | Depth 7 | 0.859 |
| xgb_weight_sqrt | Fraud weighted by √(normal / fraud) | 0.857 |
| xgb_subsampled | Row and column sampling | 0.855 |
| logreg_smote | Logistic regression with SMOTE | 0.846 |
| logreg_balanced | Logistic regression with balanced classes | 0.843 |
| xgb_shallow | Depth 3 | 0.837 |
| xgb_weight_full | Fraud weighted by normal / fraud | 0.835 |
| xgb_smote_50_50 | XGBoost, SMOTE to equal classes | 0.833 |
| xgb_smote_10pct | XGBoost, SMOTE to 1 fraud per 10 normal | 0.827 |
| logreg | Plain logistic regression | 0.782 |

The top few are too close to call with 56 validation frauds. SMOTE helped logistic regression and hurt XGBoost.

## What the data showed

From [the notebook](notebooks/01_explore.ipynb):

- Always answering "not fraud" is 99.83% accurate, so accuracy is useless here.
- The median fraud is small ($9.25, against $22.00 for normal payments), but a few large ones pull the average up to $122.
- Normal payments drop overnight and fraud does not, so the fraud rate peaks around 2 AM. The model uses hour of day for this reason.
- V1 to V28 are anonymized by the bank. V17, V14 and V12 differ most between fraud and normal.
- There are no missing values. 1,081 rows are exact duplicates, and they are kept.

## How it works

```mermaid
flowchart LR
    CSV[creditcard.csv] --> Split[Split by time<br/>70 / 15 / 15]
    Split --> Train[Train 12 candidates]
    Train --> MLflow[(MLflow)]
    Train --> Model[Saved model<br/>and thresholds]
    Split --> Eval[Evaluate once<br/>on test period]
    Model --> Eval
    Model --> API[FastAPI /score<br/>with SHAP reasons]
    Eval --> Replay[Test transactions]
    Replay --> Dash[Streamlit dashboard]
    Dash <--> API
```

| Path | What it does |
|---|---|
| `fraudshield/data.py` | Loads data, splits by time, builds features |
| `fraudshield/costs.py` | Dollar costs and threshold choice |
| `fraudshield/scoring.py` | Decisions and SHAP reasons |
| `fraudshield/api.py` | The HTTP API |
| `scripts/` | Download, train and evaluate |
| `dashboard/app.py` | The live dashboard |

[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) explains each design decision.

## Run it

You need Python 3.13. The trained model is included, so you can start the app straight away. On a Mac, XGBoost also needs `brew install libomp`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

uvicorn fraudshield.api:api      # API docs at http://localhost:8000/docs
```

In a second terminal, with the environment activated:

```bash
API_URL=http://localhost:8000 streamlit run dashboard/app.py
```

On Windows PowerShell, run `$env:API_URL="http://localhost:8000"` first, then the `streamlit` command. Without `API_URL`, the dashboard runs the model itself and needs no API.

Or run both with Docker: `docker compose up --build`, then open http://localhost:8501.

### Train it yourself

```bash
python -m scripts.download_data  # about 150 MB, no account needed
python -m scripts.train          # about a minute
python -m scripts.evaluate
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Test it

```bash
pytest
ruff check .
```

## API

`POST /score` takes `Time`, `V1` to `V28` and `Amount`:

```json
{
  "fraud_probability": 0.9998,
  "decision": "block",
  "top_reasons": [
    {"feature": "V14", "value": -14.2668, "impact": 4.511},
    {"feature": "V4", "value": 6.5023, "impact": 1.4403},
    {"feature": "V10", "value": -3.4734, "impact": 1.4201}
  ]
}
```

`POST /score/batch` takes a list of up to 500. Bad input, such as a negative amount or a missing field, gets a 422 error.

## Limits

- The data covers two days in September 2013, so it cannot show how fraud changes over months.
- The features are anonymized. "V14 was unusual" is a real reason, but not one a customer could understand.
- `fraud_probability` ranks transactions well but is not a calibrated probability, because training gives fraud extra weight.
- The cost model assumes that every review costs $5 and always reaches the right answer.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), collected by Worldline and the [Machine Learning Group](http://mlg.ulb.ac.be) of ULB (Université Libre de Bruxelles). The download script uses the copy hosted for [TensorFlow's imbalanced data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). `data/test_transactions.parquet` is the test period from that dataset, shared under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/).
