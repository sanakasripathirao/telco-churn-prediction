"""
Telco Customer Churn — end-to-end classification project.

Goal
----
Predict which customers will churn, so a retention team can target offers at the
right people instead of discounting everyone.

Design decisions worth defending in an interview
------------------------------------------------
1. Stratified split + stratified 5-fold CV, because churn is imbalanced (~27%).
2. All preprocessing lives inside a Pipeline, so the encoder/scaler are fitted on
   training folds only. Fitting them on the full dataset would leak test
   information into the model and inflate the score.
3. Class imbalance is handled with class_weight="balanced" rather than by
   resampling, so the predicted probabilities stay calibrated.
4. The decision threshold is tuned on the training folds, not on the test set.
   Optimising a threshold on the test set is the most common way people
   accidentally overfit a reported number.
5. Model selection is by cross-validated ROC-AUC. The holdout set is touched
   exactly once, at the end.

Run
---
    python src/churn_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Telco-Customer-Churn.csv"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
def load() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    print(f"raw shape: {df.shape}")
    return df


# ----------------------------------------------------------------------------
# 2. Clean
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict = {"raw_rows": int(len(df))}

    # TotalCharges is stored as text and contains blanks. Blank means the
    # customer has not been billed yet (tenure == 0), so 0 is the correct value
    # -- not the column mean, and not a dropped row.
    blank_total = df["TotalCharges"].astype(str).str.strip().eq("").sum()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # customerID carries no signal and would let a tree memorise rows.
    df = df.drop(columns=["customerID"])

    report["blank_totalcharges_filled_with_zero"] = int(blank_total)
    report["duplicate_rows"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # Target -> 0/1
    report["churn_rate_pct"] = round(float((df["Churn"] == "Yes").mean() * 100), 2)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    report["clean_rows"] = int(len(df))
    report["features"] = int(df.shape[1] - 1)
    return df, report


# ----------------------------------------------------------------------------
# 3. Light feature engineering
# ----------------------------------------------------------------------------
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many add-on services each customer actually pays for.

    A single "number of services" feature is easier for a linear model to use
    than eleven separate yes/no columns, and it matches the business intuition
    that switching cost rises with the number of services a customer depends on.
    """
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    df["num_services"] = (df[service_cols] == "Yes").sum(axis=1)
    return df


# ----------------------------------------------------------------------------
# 4. Build the modelling pipeline
# ----------------------------------------------------------------------------
def build_pipeline(model) -> Pipeline:
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "num_services"]
    categorical = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    return Pipeline([("pre", pre), ("model", model)])


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def main() -> None:
    df = load()
    df, report = clean(df)
    df = engineer(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"train: {X_train.shape}  test: {X_test.shape}")

    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores: dict[str, float] = {}
    fitted: dict[str, Pipeline] = {}

    for name, model in candidates.items():
        pipe = build_pipeline(model)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = round(float(scores.mean()), 4)
        print(f"{name:20s} CV ROC-AUC = {scores.mean():.4f} +/- {scores.std():.4f}")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

    best_name = max(cv_scores, key=cv_scores.get)
    best = fitted[best_name]
    print(f"\nselected: {best_name} (CV ROC-AUC {cv_scores[best_name]})")

    # --- threshold tuning on TRAIN predictions only ---
    train_proba = best.predict_proba(X_train)[:, 1]
    thresholds = np.linspace(0.10, 0.90, 81)
    f1s = [f1_score(y_train, (train_proba >= t).astype(int)) for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(f1s))])
    print(f"tuned threshold (train): {best_threshold:.2f}")

    # --- single evaluation on the holdout ---
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= best_threshold).astype(int)

    auc = roc_auc_score(y_test, proba)
    metrics = {
        "dataset": "IBM Telco Customer Churn",
        "cleaning": report,
        "cv_roc_auc": cv_scores,
        "selected_model": best_name,
        "decision_threshold": round(best_threshold, 2),
        "holdout": {
            "roc_auc": round(float(auc), 4),
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        },
    }

    print(f"\nHOLDOUT ROC-AUC : {auc:.4f}")
    print(classification_report(y_test, pred, target_names=["stayed", "churned"], digits=3))

    # --- what drives churn ---
    perm = permutation_importance(
        best, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1
    )
    drivers = (
        pd.DataFrame(
            {"feature": X_test.columns, "importance": perm.importances_mean, "std": perm.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    drivers.to_csv(OUT / "feature_importance.csv", index=False)
    print("\nTop churn drivers:")
    print(drivers.head(8).to_string(index=False))

    # --- segment view for the business ---
    segment = (
        df.groupby("Contract", observed=True)
        .agg(customers=("Churn", "size"), churn_rate=("Churn", "mean"))
        .assign(churn_rate=lambda d: (d["churn_rate"] * 100).round(1))
        .sort_values("churn_rate", ascending=False)
    )
    print("\nChurn rate by contract type:")
    print(segment.to_string())
    metrics["churn_by_contract"] = {
        k: {"customers": int(v["customers"]), "churn_rate_pct": float(v["churn_rate"])}
        for k, v in segment.iterrows()
    }

    # --- business framing: what a missed churner costs ---
    # Assumption stated openly: losing a customer costs ~12 months of their
    # monthly charge; a wasted retention offer costs ~1 month of discount.
    cm = np.array(metrics["holdout"]["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    avg_monthly = float(df.loc[df["Churn"] == 1, "MonthlyCharges"].mean())
    cost_fn = avg_monthly * 12
    cost_fp = avg_monthly * 1
    metrics["business_impact"] = {
        "avg_monthly_charge_churners": round(avg_monthly, 2),
        "assumed_cost_missed_churner": round(cost_fn, 2),
        "assumed_cost_wasted_offer": round(cost_fp, 2),
        "caught_churners": int(tp),
        "missed_churners": int(fn),
        "false_alarms": int(fp),
        "est_value_of_catching_them": round(float(tp * cost_fn - fp * cost_fp), 2),
    }
    print(
        f"\nCaught {tp} of {tp + fn} churners. "
        f"Est. value vs. blanket-discount baseline: ${metrics['business_impact']['est_value_of_catching_them']:,.0f}"
    )

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # --- serving artifact for the full-stack app (app.py) ---
    joblib.dump(
        {
            "pipeline": best,
            "threshold": round(best_threshold, 4),
            "feature_columns": list(X.columns),
            "model_name": best_name,
            "roc_auc_holdout": round(float(auc), 4),
        },
        OUT / "model.joblib",
        compress=3,
    )
    print(f"saved serving artifact to {OUT / 'model.joblib'}")

    # --- charts ---
    fig, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{best_name} (AUC = {auc:.3f})", lw=2)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Churn model — ROC curve (holdout)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(cm, display_labels=["stayed", "churned"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Holdout confusion matrix (threshold {best_threshold:.2f})")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    top = drivers.head(10).iloc[::-1]
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#1F3B57")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("Top 10 churn drivers (permutation importance, holdout)")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote metrics + 3 charts to {OUT}")


if __name__ == "__main__":
    main()
