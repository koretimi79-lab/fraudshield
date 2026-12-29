# FraudShield walkthrough

Read this next to the code. Each section covers one decision, why it was made, and where it lives.

## 1. Split by time (`data.py`, `time_split`)

The oldest 70% of transactions train the model, the next 15% are for choosing between models, and the newest 15% are for the final grade.

A random split would put later transactions in training and earlier ones in the test. The model would learn from the future, which a live system cannot do. It is the same kind of leak as letting neighboring satellite tiles land in both training and test.

For the same reason, the raw `Time` column is not a feature. It only ever grows, so every test value is larger than anything seen in training. Hour of day repeats, so it carries over.

## 2. PR-AUC instead of accuracy or ROC-AUC (`train.py`)

Accuracy fails because "never fraud" scores 99.83%.

ROC-AUC is misleading for a quieter reason. It uses the false alarm *rate*, and with 42,670 normal test transactions, a tiny rate of 0.5% still means 213 false alarms for 52 frauds. Precision shows that problem and ROC-AUC hides it. PR-AUC summarizes precision across every level of recall.

## 3. Handling rare fraud (`train.py`, `candidates`)

Two approaches are compared:

- **Weighting** makes each fraud count more during training (`scale_pos_weight`).
- **SMOTE** invents new fraud examples between real ones. It sits inside an imblearn `Pipeline`, which applies it only while fitting. Validation and test data stay real.

Milder weighting beat full weighting, and SMOTE hurt XGBoost. The differences are small compared with the noise from only 56 validation frauds.

## 4. Two thresholds (`costs.py`)

A missed fraud costs its amount. A false alarm costs a $5 review.

- **Review (0.05)** is the threshold with the lowest total cost on validation.
- **Block (0.51)** is the lowest threshold where at least 95% of flagged validation transactions were fraud. A block has no human check, so it needs to be right more often.

The review threshold is low because $5 is cheap next to a typical loss. On validation, dropping to 0.05 caught a few extra frauds worth more than their reviews.

![Cost at each threshold](../reports/figures/cost_by_threshold.png)

The dip at 0.05 is narrow, which means it depends on a few transactions. That is a warning sign, and on the test period the extra reviews found nothing.

## 5. SHAP reasons (`scoring.py`)

SHAP splits one prediction into a contribution per feature. The contributions plus a base value add up exactly to the model's output in log-odds, and a test checks this. The API returns the three largest contributions toward fraud.

## 6. API and dashboard (`api.py`, `dashboard/app.py`)

Pydantic checks every request before the model sees it. The model loads once at startup, not on every request. It is saved as JSON instead of a pickle, because loading a pickle can run hidden code.

The dashboard and the API share the same `Scorer`, so they cannot disagree.
