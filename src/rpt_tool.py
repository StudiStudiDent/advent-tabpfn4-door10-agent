"""
SAP-RPT-1.6 Decisions confidence checker.

Uses /api/systemone to ask: "Are these conditions well-suited for <crop>?"
Returns calibrated probability 0.0–1.0, or None when SAP_RPT_TOKEN is unset.
"""

import os
from pathlib import Path

import pandas as pd
import requests

RPT_BASE = "https://rpt.cloud.sap"
DATA_PATH = Path(__file__).parent.parent / "data" / "crop_yield.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

_examples_per_crop: dict[str, list[dict]] = {}


def _build_examples(crop: str, n_per_class: int = 15) -> list[dict]:
    """Few-shot examples for the noul question from crop_yield.csv."""
    if crop in _examples_per_crop:
        return _examples_per_crop[crop]

    df = pd.read_csv(DATA_PATH)
    pos = df[df["label"] == crop].sample(
        min(n_per_class, len(df[df["label"] == crop])), random_state=42
    )
    neg = df[df["label"] != crop].sample(
        min(n_per_class, len(df[df["label"] != crop])), random_state=42
    )

    examples = []
    for _, row in pos.iterrows():
        examples.append(
            {
                "state": {col: round(float(row[col]), 4) for col in FEATURES},
                "answers": {"suitable": True},
            }
        )
    for _, row in neg.iterrows():
        examples.append(
            {
                "state": {col: round(float(row[col]), 4) for col in FEATURES},
                "answers": {"suitable": False},
            }
        )

    _examples_per_crop[crop] = examples
    return examples


def rpt_confidence(features: dict, crop: str) -> float | None:
    """
    Ask SAP-RPT-Decisions: P(these soil+climate conditions suit <crop>)?

    Returns probability 0.0–1.0, or None if SAP_RPT_TOKEN is not set
    (caller should treat None as 'RPT unavailable').
    """
    token = os.environ.get("SAP_RPT_TOKEN", "").strip()
    if not token:
        return None

    payload = {
        "model": "sap-rpt-1.6",
        "state": {col: round(float(features[col]), 4) for col in FEATURES},
        "questions": {
            "suitable": {
                "type": "noul",
                "instructions": (
                    f"Are these soil and climate conditions well-suited "
                    f"for growing {crop}?"
                ),
                "criteria": {
                    "true": "The nutrient levels, temperature, humidity and rainfall match typical requirements for this crop.",
                    "false": "One or more conditions fall outside the range where this crop typically thrives.",
                },
            }
        },
        "examples": _build_examples(crop),
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            f"{RPT_BASE}/api/systemone",
            json=payload,
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        result = resp.json()
        # noul answer is a float probability of true
        return float(result["answers"]["suitable"])
    except Exception:
        return None


def confidence_label(tabpfn_p: float, rpt_p: float | None) -> str:
    """
    Combine TabPFN and RPT probabilities into a human-readable confidence badge.
    """
    if rpt_p is None:
        if tabpfn_p >= 0.70:
            return f"HIGH  (TabPFN {tabpfn_p:.0%})"
        elif tabpfn_p >= 0.45:
            return f"MODERATE  (TabPFN {tabpfn_p:.0%})"
        else:
            return f"LOW  (TabPFN {tabpfn_p:.0%})"

    agree = abs(tabpfn_p - rpt_p) < 0.25
    both_high = tabpfn_p >= 0.60 and rpt_p >= 0.60

    if both_high and agree:
        return f"HIGH  (TabPFN {tabpfn_p:.0%} · RPT {rpt_p:.0%} — both agree)"
    elif agree:
        return f"MODERATE  (TabPFN {tabpfn_p:.0%} · RPT {rpt_p:.0%})"
    else:
        return f"UNCERTAIN  (TabPFN {tabpfn_p:.0%} vs RPT {rpt_p:.0%} — models disagree)"
