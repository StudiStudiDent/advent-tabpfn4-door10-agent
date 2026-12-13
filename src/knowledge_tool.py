"""
Crop knowledge base from training data.

Computes Median + IQR per crop as reference values.
Uses IQR/1.35 ≈ σ for 1-sigma flagging.
Explicitly labeled as "reference values from synthetic benchmark dataset."
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent.parent / "data" / "crop_yield.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

_kb: dict[str, dict] = {}


def _build_kb():
    global _kb
    df = pd.read_csv(DATA_PATH)
    for crop, group in df.groupby(TARGET):
        stats = {}
        for feat in FEATURES:
            median = group[feat].median()
            iqr = group[feat].quantile(0.75) - group[feat].quantile(0.25)
            sigma = iqr / 1.35  # IQR ≈ 1.35σ for normal distribution
            stats[feat] = {
                "median": round(float(median), 2),
                "iqr": round(float(iqr), 2),
                "sigma": round(float(sigma), 2),
            }
        _kb[str(crop)] = stats


def _get_kb() -> dict[str, dict]:
    if not _kb:
        _build_kb()
    return _kb


def lookup_crop_requirements(crop_name: str) -> dict:
    """
    Returns median ± IQR reference values for a crop.
    Note: derived from a synthetic benchmark dataset — use as indicative reference only.
    """
    kb = _get_kb()
    crop_name = crop_name.strip().lower()
    if crop_name not in kb:
        available = sorted(kb.keys())
        return {"error": f"Unknown crop '{crop_name}'", "available_crops": available}

    result = {
        "crop": crop_name,
        "reference_values": {
            feat: {
                "median": stats["median"],
                "typical_range": f"{stats['median'] - stats['iqr']:.1f} – {stats['median'] + stats['iqr']:.1f}",
            }
            for feat, stats in kb[crop_name].items()
        },
        "note": "Reference values derived from synthetic benchmark dataset (Kaggle Crop Recommendation). Use as indicative ranges only.",
    }
    return result


def compare_to_ideal(user_conditions: dict, crop_name: str) -> dict:
    """
    Compares user conditions to crop median ± 1σ.
    Flags each feature as: within_range | too_low | too_high.
    """
    kb = _get_kb()
    crop_name = crop_name.strip().lower()
    if crop_name not in kb:
        return {"error": f"Unknown crop '{crop_name}'"}

    flags = {}
    for feat, stats in kb[crop_name].items():
        if feat not in user_conditions:
            flags[feat] = {"status": "unknown", "advice": "Value not provided"}
            continue
        val = float(user_conditions[feat])
        median = stats["median"]
        sigma = stats["sigma"] if stats["sigma"] > 0 else 0.1

        if val < median - sigma:
            status = "too_low"
            diff = abs(val - median)
            advice = f"{feat} is {diff:.1f} below optimal median ({median}); consider increasing."
        elif val > median + sigma:
            status = "too_high"
            diff = abs(val - median)
            advice = f"{feat} is {diff:.1f} above optimal median ({median}); may still work but monitor closely."
        else:
            status = "within_range"
            advice = f"{feat} looks good (median: {median})."

        flags[feat] = {"status": status, "user_value": val, "crop_median": median, "advice": advice}

    overall = "good_fit" if all(v["status"] == "within_range" for v in flags.values() if v.get("status") != "unknown") else "partial_fit"
    return {"crop": crop_name, "overall": overall, "details": flags}
