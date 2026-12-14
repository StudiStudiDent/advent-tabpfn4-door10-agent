"""
TabPFN-4 classifier — fit once at startup, predict per request.

Two backends, selected by USE_TABPFN_MCP env var:

  USE_TABPFN_MCP=0 (default): tabpfn-client SDK
      TabPFNClassifier.fit() at startup, .predict_proba() per request.

  USE_TABPFN_MCP=1: TabPFN MCP server (api.priorlabs.ai)
      Uploads train CSV at startup (dataset_id cached), calls
      fit_and_predict_from_dataset per request (KV-cache reuse).
      Requires PRIORLABS_API_KEY (or TABPFN_TOKEN).

Both backends expose the same public interface:
  startup() -> float
  get_test_accuracy() -> float | None
  get_feature_importance() -> list[dict]
  predict_best_crop(N, P, K, temperature, humidity, ph, rainfall) -> dict

When SAP_RPT_TOKEN is set, predict_best_crop() additionally cross-checks the
top-1 recommendation via SAP-RPT-1.6 Decisions (/api/systemone) and returns
a dual-model confidence label.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src import session
from src.rpt_tool import confidence_label, rpt_confidence

DATA_PATH = Path(__file__).parent.parent / "data" / "crop_yield.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

_use_mcp: bool = os.environ.get("USE_TABPFN_MCP", "0").strip() == "1"

# --- tabpfn-client state ---
_clf = None
_classes_sdk: list[str] = []

# --- shared state (both backends) ---
_classes: list[str] = []
_test_accuracy: float | None = None
_test_n_rows: int = 0
_feature_importances: list[dict] | None = None


# ---------------------------------------------------------------------------
# tabpfn-client backend
# ---------------------------------------------------------------------------

def _init_sdk():
    global _clf, _classes_sdk, _classes, _test_accuracy, _test_n_rows, _feature_importances

    from tabpfn_client import TabPFNClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES].values, df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    _clf = TabPFNClassifier(model_path="v4_default")
    _clf.fit(X_train, y_train)
    _classes_sdk = list(_clf.classes_)
    _classes = _classes_sdk

    y_pred = _clf.predict(X_test)
    _test_accuracy = float((y_pred == y_test).mean())
    _test_n_rows = len(X_test)

    # Permutation importance — 100-row sample, 1 repeat to limit API calls.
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


# ---------------------------------------------------------------------------
# MCP backend
# ---------------------------------------------------------------------------

def _init_mcp():
    global _classes, _test_accuracy, _test_n_rows, _feature_importances

    from src import tabpfn_mcp
    accuracy, classes, importances = tabpfn_mcp.startup()
    _classes = classes
    _test_accuracy = accuracy
    _feature_importances = importances
    # infer from same 80/20 split used by tabpfn_mcp.startup()
    _test_n_rows = int(len(pd.read_csv(DATA_PATH)) * 0.2)
    return accuracy


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def startup() -> float:
    """Fit / connect at startup. Returns test accuracy on 20% hold-out."""
    if _use_mcp:
        return _init_mcp()
    return _init_sdk()


def get_test_accuracy() -> float | None:
    return _test_accuracy


def get_test_n_rows() -> int:
    return _test_n_rows


def get_feature_importance() -> list[dict]:
    """Return features ranked by permutation importance (most important first)."""
    if _feature_importances is None:
        startup()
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
    Returns Top-3 crops with probabilities and a dual-model confidence label.

    Backend is selected by USE_TABPFN_MCP:
      0 (default): tabpfn-client .predict_proba() — no network round-trip after startup
      1:           TabPFN MCP server — uploads 1-row CSV, fit_and_predict (KV-cache reuse)

    When SAP_RPT_TOKEN is set the top-1 recommendation is cross-checked via
    SAP-RPT-Decisions and both scores feed into the confidence label.
    """
    features = {
        "N": N, "P": P, "K": K,
        "temperature": temperature, "humidity": humidity,
        "ph": ph, "rainfall": rainfall,
    }

    if _use_mcp:
        from src import tabpfn_mcp
        if tabpfn_mcp._train_dataset_id is None:
            _init_mcp()
        proba_list = tabpfn_mcp.predict(features)
        proba = np.array(proba_list)
        classes = tabpfn_mcp._classes or _classes
    else:
        if _clf is None:
            _init_sdk()
        X = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
        proba = _clf.predict_proba(X)[0]
        classes = _classes_sdk or _classes

    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [
        {"crop": classes[i], "tabpfn_probability": round(float(proba[i]), 4)}
        for i in top3_idx
    ]
    top1_crop = top3[0]["crop"]
    top1_tabpfn_p = top3[0]["tabpfn_probability"]

    rpt_p = rpt_confidence(features, top1_crop)
    top3[0]["rpt_probability"] = round(rpt_p, 4) if rpt_p is not None else None
    top3[0]["confidence"] = confidence_label(top1_tabpfn_p, rpt_p)

    session.SESSION["last_crops"] = [r["crop"] for r in top3]

    backend = "TabPFN-4-MCP" if _use_mcp else "TabPFN-4"
    return {
        "recommendations": top3,
        "models": backend + (" + SAP-RPT-1.6" if rpt_p is not None else ""),
    }
