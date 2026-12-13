"""
TabPFN-4 classifier — fit once at startup, predict per request.

Loads crop_yield.csv, splits 80/20 for test accuracy, trains TabPFN.
Subsequent calls to predict_best_crop() only run predict_proba() — no re-fit.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent.parent / "data" / "crop_yield.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

_clf = None
_classes: list[str] = []
_test_accuracy: float | None = None


def _init():
    global _clf, _classes, _test_accuracy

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
    return _test_accuracy


def startup() -> float:
    """Fit model at startup and return test accuracy on 20% hold-out."""
    return _init()


def get_test_accuracy() -> float | None:
    return _test_accuracy


def predict_best_crop(
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> list[dict]:
    """
    Returns Top-3 crops with probabilities.
    Model must be initialized via startup() before calling this.
    """
    if _clf is None:
        _init()

    X = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    proba = _clf.predict_proba(X)[0]
    top3_idx = np.argsort(proba)[::-1][:3]

    return [
        {"crop": _classes[i], "probability": round(float(proba[i]), 4)}
        for i in top3_idx
    ]
