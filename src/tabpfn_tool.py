"""
TabPFN-4 classifier — fit once at startup, predict per request.

Loads crop_yield.csv, splits 80/20 for test accuracy, trains TabPFN.
Subsequent calls to predict_best_crop() only run predict_proba() — no re-fit.

When SAP_RPT_TOKEN is set, predict_best_crop() also calls SAP-RPT-Decisions
(/api/systemone) to cross-check the top-1 recommendation and returns a
calibrated confidence label from both models.

Feature importance is computed once at startup via permutation importance
on the hold-out test set (n_repeats=1) and exposed via get_feature_importance().
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.rpt_tool import confidence_label, rpt_confidence

DATA_PATH = Path(__file__).parent.parent / "data" / "crop_yield.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

_clf = None
_classes: list[str] = []
_test_accuracy: float | None = None
_feature_importances: list[dict] | None = None  # ranked list, most important first


def _init():
    global _clf, _classes, _test_accuracy, _feature_importances

    from tabpfn_client import TabPFNClassifier

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    _clf = TabPFNClassifier(model_path="v4_default")
    _clf.fit(X_train, y_train)
    _classes = list(_clf.classes_)

    y_pred = _clf.predict(X_test)
    _test_accuracy = float((y_pred == y_test).mean())

    # Permutation importance — shuffles each feature once and measures accuracy drop.
    # Uses a small sample (100 rows) to limit API calls during startup.
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_test), size=min(100, len(X_test)), replace=False)
    perm = permutation_importance(
        _clf, X_test[idx], y_test[idx],
        n_repeats=1, scoring="accuracy", random_state=42,
    )
    ranked = sorted(
        zip(FEATURES, perm.importances_mean.tolist()),
        key=lambda x: x[1], reverse=True,
    )
    _feature_importances = [
        {"feature": f, "importance": round(imp, 4)} for f, imp in ranked
    ]

    return _test_accuracy


def startup() -> float:
    """Fit model at startup and return test accuracy on 20% hold-out."""
    return _init()


def get_test_accuracy() -> float | None:
    return _test_accuracy


def get_feature_importance() -> list[dict]:
    """Return features ranked by permutation importance (most important first)."""
    if _feature_importances is None:
        _init()
    return _feature_importances or []


def predict_best_crop(
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> dict:
    """
    Returns Top-3 crops with probabilities plus a dual-model confidence label.

    When SAP_RPT_TOKEN is set the top-1 recommendation is cross-checked via
    SAP-RPT-Decisions (/api/systemone) and both scores feed into the confidence
    label.  When the token is absent only TabPFN probabilities are used.
    """
    if _clf is None:
        _init()

    features = {
        "N": N, "P": P, "K": K,
        "temperature": temperature, "humidity": humidity,
        "ph": ph, "rainfall": rainfall,
    }
    X = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    proba = _clf.predict_proba(X)[0]
    top3_idx = np.argsort(proba)[::-1][:3]

    top3 = [
        {"crop": _classes[i], "tabpfn_probability": round(float(proba[i]), 4)}
        for i in top3_idx
    ]
    top1_crop = top3[0]["crop"]
    top1_tabpfn_p = top3[0]["tabpfn_probability"]

    # Cross-check top-1 with SAP-RPT-Decisions
    rpt_p = rpt_confidence(features, top1_crop)

    top3[0]["rpt_probability"] = round(rpt_p, 4) if rpt_p is not None else None
    top3[0]["confidence"] = confidence_label(top1_tabpfn_p, rpt_p)

    return {"recommendations": top3, "models": "TabPFN-4" + (" + SAP-RPT-1.6" if rpt_p is not None else "")}
