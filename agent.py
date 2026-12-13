"""
Crop Recommendation Agent — Claude router loop.

The router (Claude claude-sonnet-4-6) decides which tools to call based on the
user query and system_prompt.txt routing rules.

Tools:
  E  extract_params_from_text  — parse soil params from free text (Haiku)
  D  get_weather_forecast      — Open-Meteo 30-year climate normals
  A  predict_best_crop         — TabPFN-4 top-3 prediction
  B  lookup_crop_requirements  — Median+IQR knowledge base
  C  compare_to_ideal          — 1-sigma flagging
"""

import json
import sys
from pathlib import Path

import anthropic

from src import session
from src import weather_tool, tabpfn_tool, knowledge_tool, extract_tool

ROUTER_MODEL = "claude-sonnet-4-6"
SYSTEM_PROMPT_PATH = Path(__file__).parent / "system_prompt.txt"

TOOLS = [
    {
        "name": "extract_params_from_text",
        "description": (
            "Extract soil and climate parameters (N, P, K, ph, temperature, humidity, "
            "rainfall) from free-form natural language. Use when the user describes soil "
            "quality or climate in words rather than numbers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The user's text containing soil/climate descriptions.",
                }
            },
            "required": ["text"],
        },
    },
    {
        "name": "get_weather_forecast",
        "description": (
            "Fetch 30-year climatological normals (1991-2020) for a city using "
            "Open-Meteo ERA5. Returns annual mean temperature (°C), humidity (%), "
            "and rainfall (mm/year). Call this BEFORE predict_best_crop when the user "
            "mentions a location and weather params are not in session state."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "city_name": {
                    "type": "string",
                    "description": "City or region name, e.g. 'Nairobi' or 'Punjab, India'.",
                }
            },
            "required": ["city_name"],
        },
    },
    {
        "name": "predict_best_crop",
        "description": (
            "Predict the Top-3 most suitable crops using TabPFN-4. "
            "Requires all 7 feature values: N, P, K, temperature, humidity, ph, rainfall. "
            "Values are taken from session state if not provided."
        ),
        "input_schema": {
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
    },
    {
        "name": "lookup_crop_requirements",
        "description": (
            "Look up the typical soil and climate requirements for a specific crop "
            "from the knowledge base. Returns median values and typical ranges."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "crop_name": {
                    "type": "string",
                    "description": "Crop name, e.g. 'rice', 'coffee', 'maize'.",
                }
            },
            "required": ["crop_name"],
        },
    },
    {
        "name": "compare_to_ideal",
        "description": (
            "Compare current user conditions to ideal conditions for a specific crop. "
            "Flags each feature as within_range, too_low, or too_high using 1-sigma bounds. "
            "Uses current session state for user conditions unless overridden."
        ),
        "input_schema": {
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
    },
]


def _run_tool(name: str, args: dict) -> str:
    """Execute a tool call and return JSON result string."""
    try:
        if name == "extract_params_from_text":
            result = extract_tool.extract_params_from_text(args["text"])
        elif name == "get_weather_forecast":
            result = weather_tool.get_weather_forecast(args["city_name"])
        elif name == "predict_best_crop":
            # Merge with session state for missing params
            params = session.get_all_params()
            params.update(args)  # explicit args override session
            result = tabpfn_tool.predict_best_crop(
                N=params["N"], P=params["P"], K=params["K"],
                temperature=params["temperature"], humidity=params["humidity"],
                ph=params["ph"], rainfall=params["rainfall"],
            )
        elif name == "lookup_crop_requirements":
            result = knowledge_tool.lookup_crop_requirements(args["crop_name"])
        elif name == "compare_to_ideal":
            conditions = args.get("user_conditions") or session.get_all_params()
            result = knowledge_tool.compare_to_ideal(conditions, args["crop_name"])
        else:
            result = {"error": f"Unknown tool: {name}"}
    except KeyError as e:
        result = {"error": f"Missing parameter: {e}"}
    except Exception as e:
        result = {"error": str(e)}

    return json.dumps(result, ensure_ascii=False)


def chat(user_message: str, messages: list, trace: bool = False) -> tuple[str, list]:
    """
    Run one turn of the agentic loop.
    Returns (assistant_text, updated_messages).
    """
    client = anthropic.Anthropic()
    system_prompt = SYSTEM_PROMPT_PATH.read_text()

    messages = messages + [{"role": "user", "content": user_message}]

    while True:
        response = client.messages.create(
            model=ROUTER_MODEL,
            max_tokens=2048,
            system=system_prompt,
            messages=messages,
            tools=TOOLS,
        )

        # Collect assistant content
        assistant_blocks = response.content
        messages = messages + [{"role": "assistant", "content": assistant_blocks}]

        if response.stop_reason == "end_turn":
            # Extract text response
            text = " ".join(
                block.text for block in assistant_blocks
                if hasattr(block, "text")
            ).strip()
            return text, messages

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in assistant_blocks:
                if block.type != "tool_use":
                    continue
                if trace:
                    print(f"  [TOOL] {block.name}({json.dumps(block.input, ensure_ascii=False)})")
                result = _run_tool(block.name, block.input)
                if trace:
                    parsed = json.loads(result)
                    print(f"  [RESULT] {json.dumps(parsed, ensure_ascii=False)[:200]}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
            messages = messages + [{"role": "user", "content": tool_results}]
            # Continue loop — Claude will process results and reply

        else:
            # Unexpected stop reason
            break

    return "", messages
