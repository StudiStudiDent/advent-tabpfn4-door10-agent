"""
LLM-based parameter extractor.

Extracts soil/climate parameters (N, P, K, ph, temperature, humidity, rainfall)
from free-form natural language using Claude's JSON output.
Writes found values into session["soil"] (N, P, K, ph) and session["climate"]
(temperature, humidity, rainfall).
"""

import json
import os
import re

import openai

from src import session

FEATURES = {
    "N": "nitrogen content (kg/ha), typically 0-140",
    "P": "phosphorus content (kg/ha), typically 5-145",
    "K": "potassium content (kg/ha), typically 5-205",
    "ph": "soil pH, typically 3.5-9.5",
    "temperature": "annual mean temperature in °C",
    "humidity": "annual mean relative humidity in %",
    "rainfall": "annual rainfall in mm",
}

_SYSTEM = """You are a parameter extraction assistant.
Extract numeric values for soil and climate features from the user's text.
Return ONLY a valid JSON object with the keys you found.
Omit keys that are not mentioned or cannot be inferred.
Use numeric values only (no units, no strings).

Available keys and their meaning:
N: nitrogen content (kg/ha), typical range 0-140
P: phosphorus content (kg/ha), typical range 5-145
K: potassium content (kg/ha), typical range 5-205
ph: soil pH, typical range 3.5-9.5
temperature: annual mean temperature in °C
humidity: annual mean relative humidity in %
rainfall: annual rainfall in mm

Qualitative hints → reasonable numeric estimates:
- "high nitrogen" → N: 90
- "low phosphorus" → P: 20
- "neutral pH" → ph: 7.0
- "acidic soil" → ph: 5.5
- "alkaline soil" → ph: 8.0
- "moderate humidity" → humidity: 65
- "low rainfall" → rainfall: 400

Default when not mentioned at all:
- K (potassium): always include K: 40 if the user did not mention potassium at all.
  40 kg/ha is the dataset-median fallback. This keeps predictions deterministic.

Return only a JSON object, nothing else."""


def _client():
    return openai.OpenAI()


def extract_params_from_text(text: str) -> dict:
    """
    Extract soil/climate parameters from free-form text using Claude.
    Returns dict of found parameters and writes them into session["soil"]
    (N, P, K, ph) and session["climate"] (temperature, humidity, rainfall).
    """
    client = _client()
    response = client.chat.completions.create(
        model="claude-haiku-4-5",
        max_tokens=256,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": text},
        ],
    )

    if not response.choices:
        return {"error": "No response from LLM (empty choices)"}

    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        return {"error": "LLM returned empty response"}
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        params = json.loads(raw)
    except json.JSONDecodeError:
        return {"error": f"Could not parse response: {raw}"}

    # Only keep valid feature keys with numeric values
    valid = {}
    for k, v in params.items():
        if k in FEATURES:
            try:
                valid[k] = float(v)
            except (TypeError, ValueError):
                pass

    # Soil params: N, P, K, ph
    soil_keys = {"N", "P", "K", "ph"}
    soil = {k: v for k, v in valid.items() if k in soil_keys}
    climate = {k: v for k, v in valid.items() if k not in soil_keys}

    # Track whether K came from text or the prompt's dataset-median default
    user_mentioned_k = bool(
        re.search(r"\bk\b|\bpotassium\b|\bpotash\b", text, re.IGNORECASE)
    )
    defaults_applied = ["K=40 (dataset median)"] if "K" in soil and not user_mentioned_k else []

    session.SESSION["soil"].update(soil)
    session.SESSION["climate"].update(climate)

    result = {
        "extracted": valid,
        "session_soil": dict(session.SESSION["soil"]),
        "session_climate": dict(session.SESSION["climate"]),
    }
    if defaults_applied:
        result["defaults_applied"] = defaults_applied
    return result
