"""Training script for Lab Assignment Extra Model (Breast Cancer Diagnostic Classifier).

Trains and compares multiple classifiers with a saved StandardScaler preprocessing
artifact so that Streamlit serving uses the exact same scaling pipeline as training.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models_extra"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    dataset = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = dataset.data
    y: pd.Series = dataset.target  # 0 = malignant, 1 = benign
    feature_names = list(X.columns)
    class_names = ["Malignant", "Benign"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save preprocessing artifact (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison = []
    best_name = ""
    best_score = -1.0
    best_model = None

    for name, clf in candidates.items():
        cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        y_prob = clf.predict_proba(X_test_scaled)[:, 1]

        metrics = {
            "model_name": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        comparison.append(metrics)

        score_key = metrics["roc_auc"] + metrics["f1_score"]
        if score_key > best_score:
            best_score = score_key
            best_name = name
            best_model = clf

    assert best_model is not None
    joblib.dump(best_model, MODEL_DIR / "extra_model.pkl")

    if hasattr(best_model, "coef_"):
        raw_imp = np.abs(best_model.coef_[0])
    else:
        raw_imp = best_model.feature_importances_
    norm_imp = raw_imp / (raw_imp.sum() + 1e-12)
    feature_importance = sorted(
        [
            {"feature": fname, "importance": round(float(imp), 5)}
            for fname, imp in zip(feature_names, norm_imp)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )
    top_features = [item["feature"] for item in feature_importance[:10]]

    feature_stats = {}
    benign_df = X[y == 1]
    malignant_df = X[y == 0]
    for col in feature_names:
        feature_stats[col] = {
            "min": round(float(X[col].min()), 5),
            "max": round(float(X[col].max()), 5),
            "mean": round(float(X[col].mean()), 5),
            "benign_mean": round(float(benign_df[col].mean()), 5),
            "malignant_mean": round(float(malignant_df[col].mean()), 5),
            "step": round(float((X[col].max() - X[col].min()) / 200.0), 5) or 0.001,
        }

    test_probs = best_model.predict_proba(X_test_scaled)[:, 1]
    benign_idx = int(np.argmax(test_probs))
    malignant_idx = int(np.argmin(test_probs))
    borderline_idx = int(np.argmin(np.abs(test_probs - 0.5)))

    presets = {
        "benign_case": {
            "label": "Typical Benign Case",
            "description": "High-confidence benign tumor profile from test set",
            "values": {col: round(float(X_test.iloc[benign_idx][col]), 5) for col in feature_names},
        },
        "malignant_case": {
            "label": "Typical Malignant Case",
            "description": "High-confidence malignant tumor profile from test set",
            "values": {col: round(float(X_test.iloc[malignant_idx][col]), 5) for col in feature_names},
        },
        "borderline_case": {
            "label": "Borderline Case",
            "description": "Near-threshold diagnostic profile requiring close review",
            "values": {col: round(float(X_test.iloc[borderline_idx][col]), 5) for col in feature_names},
        },
    }

    best_metrics = next(m for m in comparison if m["model_name"] == best_name)
    metadata = {
        "dataset_name": "Breast Cancer Wisconsin (Diagnostic)",
        "num_samples": int(len(X)),
        "num_features": len(feature_names),
        "class_names": class_names,
        "feature_names": feature_names,
        "top_features": top_features,
        "best_model_name": best_name,
        "best_metrics": best_metrics,
        "model_comparison": comparison,
        "feature_importance": feature_importance,
        "feature_stats": feature_stats,
        "presets": presets,
    }

    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    sample_batch = X_test.head(10).copy()
    sample_batch.to_csv(MODEL_DIR / "sample_batch.csv", index=False)

    print(f"Best model: {best_name}")
    print(json.dumps(best_metrics, indent=2))
    print(f"Saved artifacts to: {MODEL_DIR}")


if __name__ == "__main__":
    main()
