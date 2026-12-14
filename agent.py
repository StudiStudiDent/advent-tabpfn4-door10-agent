"""
Crop Recommendation Agent — Claude router loop.

The router (Claude claude-sonnet-4-6) decides which tools to call based on the
user query and system_prompt.txt routing rules.

Tools are defined as Tool dataclass instances — schema generation and dispatch
both derive from the same definition, so adding a tool is one block of code.

Tools:
  E  extract_params_from_text  — parse soil params from free text (Haiku)
  D  get_weather_forecast      — Open-Meteo 30-year climate normals
  A  predict_best_crop         — TabPFN-4 (or TabPFN-4-MCP) top-3 prediction
  B  lookup_crop_requirements  — Median+IQR knowledge base
  C  compare_to_ideal          — 1-sigma flagging
  F  get_feature_importance    — permutation importance on hold-out test set
"""

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import openai

from src import session
from src import weather_tool, tabpfn_tool, knowledge_tool, extract_tool

ROUTER_MODEL = "claude-sonnet-4-6"
CLASSIFIER_MODEL = "claude-haiku-4-5"
SYSTEM_PROMPT_PATH = Path(__file__).parent / "system_prompt.txt"

DIM = "\033[2m"
RESET = "\033[0m"

_CLASSIFY_SYSTEM = """\
You are classifying a farming question. Reply with JSON only — no other text.

Classify as exactly one of:
- "prediction": user wants a crop recommendation from their soil/location conditions → TabPFN will be called
- "lookup": user wants to know what conditions a specific crop needs → no TabPFN
- "comparison": user wants to compare their current conditions against a specific crop → no TabPFN
- "general": general/conversational question that needs neither TabPFN nor a lookup

{"type": "...", "reason": "one short sentence"}\
"""


def classify_query(user_message: str, session_soil: dict, session_climate: dict) -> dict:
    """Classify a query as prediction / lookup / comparison / general before tool dispatch."""
    client = _client()
    ctx = ""
    if session_soil:
        ctx += f"Session soil: {session_soil}\n"
    if session_climate:
        ctx += f"Session climate: {session_climate}\n"
    content = f"{ctx}Question: {user_message}"
    try:
        response = client.chat.completions.create(
            model=CLASSIFIER_MODEL,
            max_tokens=80,
            messages=[
                {"role": "system", "content": _CLASSIFY_SYSTEM},
                {"role": "user", "content": content},
            ],
        )
        text = response.choices[0].message.content or ""
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
    except Exception:
        pass
    return {"type": "general", "reason": "classification unavailable"}


def _client() -> openai.OpenAI:
    # Reads OPENAI_BASE_URL and OPENAI_API_KEY from env automatically.
    # For LiteLLM: export OPENAI_BASE_URL=http://localhost:6655/litellm/v1
    #              export OPENAI_API_KEY=<hyperspace_key>
    return openai.OpenAI()


# ---------------------------------------------------------------------------
# Tool registry — single source of truth for schema + dispatch
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema object
    fn: Callable[..., Any]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _wrap_extract(text: str) -> dict:
    return extract_tool.extract_params_from_text(text)


def _wrap_weather(city_name: str) -> dict:
    return weather_tool.get_weather_forecast(city_name)


def _wrap_predict(
    N: float, P: float, K: float,
    temperature: float, humidity: float, ph: float, rainfall: float,
) -> dict:
    # Merge with session state; explicit args take priority.
    params = session.get_all_params()
    params.update({
        "N": N, "P": P, "K": K,
        "temperature": temperature, "humidity": humidity,
        "ph": ph, "rainfall": rainfall,
    })
    return tabpfn_tool.predict_best_crop(
        N=params["N"], P=params["P"], K=params["K"],
        temperature=params["temperature"], humidity=params["humidity"],
        ph=params["ph"], rainfall=params["rainfall"],
    )


def _wrap_lookup(crop_name: str) -> dict:
    return knowledge_tool.lookup_crop_requirements(crop_name)


def _wrap_compare(crop_name: str, user_conditions: dict | None = None) -> dict:
    conditions = user_conditions or session.get_all_params()
    return knowledge_tool.compare_to_ideal(conditions, crop_name)


def _wrap_importance() -> list[dict]:
    return tabpfn_tool.get_feature_importance()


TOOL_REGISTRY: list[Tool] = [
    Tool(
        name="extract_params_from_text",
        description=(
            "Extract soil and climate parameters (N, P, K, ph, temperature, humidity, "
            "rainfall) from free-form natural language. Use when the user describes soil "
            "quality or climate in words rather than numbers."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The user's text containing soil/climate descriptions.",
                }
            },
            "required": ["text"],
        },
        fn=_wrap_extract,
    ),
    Tool(
        name="get_weather_forecast",
        description=(
            "Fetch 30-year climatological normals (1991-2020) for a city using "
            "Open-Meteo ERA5. Returns annual mean temperature (°C), humidity (%), "
            "and rainfall (mm/year). Call this BEFORE predict_best_crop when the user "
            "mentions a location and weather params are not in session state."
        ),
        parameters={
            "type": "object",
            "properties": {
                "city_name": {
                    "type": "string",
                    "description": "City or region name, e.g. 'Nairobi' or 'Punjab, India'.",
                }
            },
            "required": ["city_name"],
        },
        fn=_wrap_weather,
    ),
    Tool(
        name="predict_best_crop",
        description=(
            "Predict the Top-3 most suitable crops using TabPFN-4 (or TabPFN-4-MCP when "
            "USE_TABPFN_MCP=1). The top-1 recommendation is cross-checked by SAP-RPT-1.6 "
            "Decisions (/api/systemone) to produce a dual-model confidence label. "
            "Requires all 7 feature values: N, P, K, temperature, humidity, ph, rainfall. "
            "Values are taken from session state if not provided explicitly."
        ),
        parameters={
            "type": "object",
            "properties": {
                "N": {"type": "number", "description": "Nitrogen content (kg/ha)"},
                "P": {"type": "number", "description": "Phosphorus content (kg/ha)"},
                "K": {"type": "number", "description": "Potassium content (kg/ha)"},
                "temperature": {"type": "number", "description": "Mean temperature (°C)"},
                "humidity": {"type": "number", "description": "Mean relative humidity (%)"},
                "ph": {"type": "number", "description": "Soil pH"},
                "rainfall": {"type": "number", "description": "Annual rainfall (mm)"},
            },
            "required": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        },
        fn=_wrap_predict,
    ),
    Tool(
        name="lookup_crop_requirements",
        description=(
            "Look up the typical soil and climate requirements for a specific crop "
            "from the knowledge base. Returns median values and typical ranges."
        ),
        parameters={
            "type": "object",
            "properties": {
                "crop_name": {
                    "type": "string",
                    "description": "Crop name, e.g. 'rice', 'coffee', 'maize'.",
                }
            },
            "required": ["crop_name"],
        },
        fn=_wrap_lookup,
    ),
    Tool(
        name="compare_to_ideal",
        description=(
            "Compare current user conditions to ideal conditions for a specific crop. "
            "Flags each feature as within_range, too_low, or too_high using 1-sigma bounds. "
            "Uses current session state for user conditions unless overridden."
        ),
        parameters={
            "type": "object",
            "properties": {
                "crop_name": {
                    "type": "string",
                    "description": "Crop name to compare against.",
                },
                "user_conditions": {
                    "type": "object",
                    "description": "Optional override for user conditions. If omitted, session state is used.",
                },
            },
            "required": ["crop_name"],
        },
        fn=_wrap_compare,
    ),
    Tool(
        name="get_feature_importance",
        description=(
            "Return the 7 soil/climate features ranked by their importance to the "
            "TabPFN-4 crop prediction, measured by permutation importance on the "
            "hold-out test set. Use when the user asks which features matter most, "
            "which inputs drive the recommendation, or how reliable the prediction is."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        fn=_wrap_importance,
    ),
]

_TOOL_MAP: dict[str, Tool] = {t.name: t for t in TOOL_REGISTRY}
TOOLS = [t.schema() for t in TOOL_REGISTRY]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def _run_tool(name: str, args: dict) -> str:
    tool = _TOOL_MAP.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        result = tool.fn(**args)
    except KeyError as e:
        result = {"error": f"Missing parameter: {e}"}
    except Exception as e:
        result = {"error": str(e)}
    return json.dumps(result, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------

def _trace_result(tool_name: str, parsed: Any) -> None:
    if tool_name == "predict_best_crop" and isinstance(parsed, dict) and "recommendations" in parsed:
        recs = parsed["recommendations"]
        top1 = recs[0]
        conf = top1.get("confidence", "")
        models = parsed.get("models", "TabPFN-4")
        print(f"  [RESULT] {models}")
        for r in recs:
            label = f"  ★ confidence: {conf}" if r is top1 else ""
            prob_key = "tabpfn_probability" if "tabpfn_probability" in r else "probability"
            rpt = f"  RPT {r['rpt_probability']:.0%}" if r.get("rpt_probability") is not None else ""
            print(f"    {r['crop']:12s}  TabPFN {r.get(prob_key, 0):.0%}{rpt}{label}")

    elif tool_name == "get_feature_importance" and isinstance(parsed, list):
        max_imp = max((r["importance"] for r in parsed), default=0.001)
        print(f"  [RESULT] Feature importance (permutation, hold-out test set)")
        for r in parsed:
            bar_len = int(r["importance"] / max_imp * 20) if max_imp > 0 else 0
            bar = "█" * bar_len
            print(f"    {r['feature']:12s}  {r['importance']:+.4f}  {bar}")

    else:
        print(f"  [RESULT] {json.dumps(parsed, ensure_ascii=False)[:200]}")


# ---------------------------------------------------------------------------
# Main agentic loop
# ---------------------------------------------------------------------------

def chat(user_message: str, messages: list, trace: bool = False) -> tuple[str, list]:
    """
    Run one turn of the agentic loop.
    Returns (assistant_text, updated_messages).
    messages does NOT include the system prompt — it's prepended per call.
    """
    client = _client()
    system_prompt = SYSTEM_PROMPT_PATH.read_text()

    messages = messages + [{"role": "user", "content": user_message}]

    classification = classify_query(
        user_message,
        session_soil=session.SESSION.get("soil", {}),
        session_climate=session.SESSION.get("climate", {}),
    )
    if trace:
        print(f"  {DIM}[ROUTE: {classification['type'].upper()}] {classification['reason']}{RESET}")
    system_prompt = (
        system_prompt
        + f"\n\n[QUERY CLASSIFICATION: {classification['type'].upper()} — {classification['reason']}]"
    )

    while True:
        api_messages = [{"role": "system", "content": system_prompt}] + messages

        response = client.chat.completions.create(
            model=ROUTER_MODEL,
            max_tokens=2048,
            messages=api_messages,
            tools=TOOLS,
        )

        if not response.choices:
            err = "Error: router returned no response."
            messages = messages + [{"role": "assistant", "content": err}]
            return err, messages

        choice = response.choices[0]

        if choice.finish_reason == "stop":
            text = choice.message.content or ""
            messages = messages + [{"role": "assistant", "content": text}]
            return text, messages

        if choice.finish_reason == "tool_calls":
            tool_calls = choice.message.tool_calls or []

            assistant_msg: dict = {
                "role": "assistant",
                "content": choice.message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages = messages + [assistant_msg]

            for tc in tool_calls:
                args = json.loads(tc.function.arguments)
                if trace:
                    print(f"  [TOOL] {tc.function.name}({json.dumps(args, ensure_ascii=False)})")
                result = _run_tool(tc.function.name, args)
                if trace:
                    _trace_result(tc.function.name, json.loads(result))
                messages = messages + [
                    {"role": "tool", "tool_call_id": tc.id, "content": result}
                ]

        else:
            break

    return "", messages
