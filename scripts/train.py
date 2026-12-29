"""Train every candidate, log each run to MLflow, and save the best XGBoost model.

Only the training and validation periods are used here. The test period is
scored by scripts/evaluate.py.
"""

import json

import mlflow
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraudshield.costs import REVIEW_FEE, choose_thresholds, evaluate_threshold, sweep
from fraudshield.data import FEATURES, ROOT, load_raw, make_features, time_split

SEED = 42
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"


def xgb(**params):
    settings = {
        "n_estimators": 400,
        "max_depth": 5,
        "learning_rate": 0.05,
        "eval_metric": "aucpr",
        "random_state": SEED,
        "n_jobs": 4,
    }
    return XGBClassifier(**(settings | params))


def logreg(**params):
    return LogisticRegression(max_iter=2000, **params)


def candidates(imbalance: float) -> dict:
    """Name -> model. imbalance is legitimate / fraud count in the training data."""
    return {
        "logreg": Pipeline([("scale", StandardScaler()), ("model", logreg())]),
        "logreg_balanced": Pipeline(
            [("scale", StandardScaler()), ("model", logreg(class_weight="balanced"))]
        ),
        # The imblearn Pipeline applies SMOTE in fit() only, never when predicting.
        "logreg_smote": Pipeline(
            [
                ("scale", StandardScaler()),
                ("smote", SMOTE(random_state=SEED)),
                ("model", logreg()),
            ]
        ),
        "xgb_unweighted": xgb(),
        "xgb_weight_sqrt": xgb(scale_pos_weight=imbalance**0.5),
        "xgb_weight_full": xgb(scale_pos_weight=imbalance),
        "xgb_smote_10pct": Pipeline(
            [("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)), ("model", xgb())]
        ),
        "xgb_smote_50_50": Pipeline([("smote", SMOTE(random_state=SEED)), ("model", xgb())]),
        "xgb_shallow": xgb(max_depth=3, scale_pos_weight=imbalance**0.5),
        "xgb_deep": xgb(max_depth=7, scale_pos_weight=imbalance**0.5),
        "xgb_subsampled": xgb(subsample=0.8, colsample_bytree=0.8, scale_pos_weight=imbalance**0.5),
        "xgb_slow": xgb(
            n_estimators=800,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=imbalance**0.5,
        ),
    }


def describe(model) -> dict:
    """The settings worth comparing between runs."""
    steps = dict(model.steps) if isinstance(model, Pipeline) else {"model": model}
    keep = {
        "n_estimators", "max_depth", "learning_rate", "scale_pos_weight", "subsample",
        "colsample_bytree", "min_child_weight", "class_weight",
    }  # fmt: skip
    params = {k: v for k, v in steps["model"].get_params().items() if k in keep and v is not None}
    params["algorithm"] = type(steps["model"]).__name__
    params["smote"] = steps["smote"].sampling_strategy if "smote" in steps else "none"
    return params


def main():
    train, val, _ = time_split(load_raw())
    X_train, y_train = make_features(train), train["Class"]
    X_val, y_val = make_features(val), val["Class"]
    print(f"train {len(train):,} rows, {y_train.sum()} fraud")
    print(f"validation {len(val):,} rows, {y_val.sum()} fraud\n")

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("fraudshield")

    rows, fitted = [], {}
    for name, model in candidates((y_train == 0).sum() / y_train.sum()).items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            probability = model.predict_proba(X_val)[:, 1]
            table = sweep(y_val, probability, val["Amount"])
            metrics = {
                "val_pr_auc": float(average_precision_score(y_val, probability)),
                "val_lowest_cost": float(table["cost"].min()),
            }
            mlflow.log_params(describe(model))
            mlflow.log_metrics(metrics)
        rows.append({"run": name, **metrics})
        fitted[name] = (model, table)
        print(f"{name:18} PR-AUC {metrics['val_pr_auc']:.4f}")

    results = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    REPORTS.mkdir(exist_ok=True)
    results.round(4).to_csv(REPORTS / "experiments.csv", index=False)

    # The service explains decisions with SHAP's TreeExplainer, so it needs a tree model.
    best = next(name for name in results["run"] if name.startswith("xgb"))
    model, table = fitted[best]
    if isinstance(model, Pipeline):
        model = model.named_steps["model"]
    review, block = choose_thresholds(table)
    table.round(4).to_csv(REPORTS / "validation_thresholds.csv", index=False)

    ARTIFACTS.mkdir(exist_ok=True)
    model.save_model(ARTIFACTS / "model.json")
    probability = model.predict_proba(X_val)[:, 1]
    metadata = {
        "run": best,
        "features": FEATURES,
        "review_threshold": review,
        "block_threshold": block,
        "review_fee": REVIEW_FEE,
        "validation": {
            "pr_auc": round(float(average_precision_score(y_val, probability)), 4),
            "at_review": evaluate_threshold(y_val, probability, val["Amount"], review),
            "at_block": evaluate_threshold(y_val, probability, val["Amount"], block),
        },
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"\nSaved {best}: review at {review}, block at {block}")
    print(json.dumps(metadata["validation"], indent=2))


if __name__ == "__main__":
    main()
