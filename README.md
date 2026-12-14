# Advent of TabPFN-4 — Door 10: Best Predictive Agent

A conversational agent that helps small farmers choose the right crop from natural-language
descriptions of their soil and location, powered by TabPFN-4 and Claude.

## Dataset note

`data/crop_yield.csv` is the [Kaggle Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
(2,200 rows, 22 crops, 100 rows/class). The dataset is **synthetic** — each class follows
a tight Gaussian distribution. It is used here as an illustrative benchmark, not as a
real agronomic reference. Test accuracy on a 20% hold-out is reported at startup.

## Architecture

```
User input (natural language)
        │
        ▼
  session.py  ← persists soil + climate across turns
        │
  Router (Claude claude-sonnet-4-6)
   reads system_prompt.txt routing rules
        │
   ┌────┼────┬────┬────┬────┐
   ▼    ▼    ▼    ▼    ▼    ▼
   E    D    A    B    C    F
```

| Tool | File | What it does |
|------|------|-------------|
| E — `extract_params_from_text` | `src/extract_tool.py` | Claude Haiku extracts N/P/K/pH from free text |
| D — `get_weather_forecast` | `src/weather_tool.py` | Open-Meteo ERA5 30-year climatological normals |
| A — `predict_best_crop` | `src/tabpfn_tool.py` | TabPFN-4 + SAP-RPT-1.6 Decisions confidence |
| B — `lookup_crop_requirements` | `src/knowledge_tool.py` | Median+IQR from training data |
| C — `compare_to_ideal` | `src/knowledge_tool.py` | 1-sigma flagging per feature |
| F — `get_feature_importance` | `src/tabpfn_tool.py` | Permutation importance ranked by accuracy drop |

## Dual-model confidence

Tool A combines two pretrained in-context learners — no gradient descent in either:

1. **TabPFN-4** (`src/tabpfn_tool.py`) — tabular classification, fit once at startup, `predict_proba()` per request. Returns top-3 crops with class probabilities.

2. **SAP-RPT-1.6 Decisions** (`src/rpt_tool.py`) — structured decision endpoint (`POST /api/systemone`) at [rpt.cloud.sap](https://rpt.cloud.sap/). Given the same 7 soil/climate features as `state`, it asks a `noul` question ("Are these conditions well-suited for `<crop>`?") against 30 few-shot examples drawn from the full dataset. Returns a probability of suitability.

The two probabilities are combined into a single confidence label:

| TabPFN | RPT | Label |
|--------|-----|-------|
| ≥ 60% | ≥ 60% · diff < 25 pp | `HIGH — both models agree` |
| any | any · diff < 25 pp | `MODERATE` |
| any | any · diff ≥ 25 pp | `UNCERTAIN — models disagree` |
| ≥ 70% | unavailable | `HIGH` (TabPFN only) |
| ≥ 45% | unavailable | `MODERATE` (TabPFN only) |
| < 45% | unavailable | `LOW` (TabPFN only) |

Example trace output (requires `SAP_RPT_TOKEN`):
```
  [RESULT] TabPFN-4 + SAP-RPT-1.6
    rice          TabPFN 82%  RPT 87%  ★ confidence: HIGH  (TabPFN 82% · RPT 87% — both agree)
    maize         TabPFN 11%
    coffee        TabPFN  7%
```

Set `SAP_RPT_TOKEN` to enable the cross-check; without it the agent runs on TabPFN alone.

## Feature importance

Tool F (`get_feature_importance`) answers "which inputs drove this prediction?" using
permutation importance computed once at startup on the 20% hold-out test set.
Permutation importance shuffles each feature independently and measures the resulting
accuracy drop — a large drop means the model relies heavily on that feature.

Example response:
```
rainfall      0.3821   ████████████████████
humidity      0.2104   ███████████
temperature   0.1693   █████████
ph            0.1134   ██████
N             0.0812   ████
K             0.0441   ██
P             0.0218   █
```

The agent surfaces this whenever the user asks "which features matter?", "how confident
should I be?", or "what does the model focus on?".

**Routing rules (system_prompt.txt):**
- City mentioned + weather not in session → D before A
- Soil params in natural language + not in session → E before A
- Follow-up questions → agent reads session state, does not ask again

## Routing

Every query passes through a two-step routing decision before tools are called:

**Step 1 — Query classification** (fast LLM call, `claude-haiku-4-5`):
Classifies the query as `prediction`, `lookup`, `comparison`, or `general`.

**Step 2 — Tool selection** (router, `claude-sonnet-4-6`):
Picks the specific tools consistent with the classification.

Example routing trace:
```
[ROUTE: PREDICTION] User wants crop recommendation from Nairobi soil and climate
  [TOOL] extract_params_from_text({"text": "high nitrogen, low phosphorus, pH 6.5"})
  [TOOL] get_weather_forecast({"city_name": "Nairobi, Kenya"})
  [TOOL] predict_best_crop({...})

[ROUTE: LOOKUP] User wants to know rice requirements — no TabPFN needed
  [TOOL] lookup_crop_requirements({"crop_name": "rice"})
```

| Classification | TabPFN called | Tools |
|---|---|---|
| prediction | yes | E → D → A |
| lookup | no | B |
| comparison | no | B → C |
| general / meta | no | F (feature importance) |

## TabPFN MCP server

Tool A (`predict_best_crop`) supports two prediction backends, switchable via env var:

**Default — `tabpfn-client` SDK**
```bash
# No extra config — TABPFN_TOKEN is enough
python demo.py
```

**MCP backend (`USE_TABPFN_MCP=1`)**
```bash
export USE_TABPFN_MCP=1
export PRIORLABS_API_KEY=...   # from platform.priorlabs.ai
python demo.py
```

The MCP backend calls the [TabPFN MCP server](https://docs.priorlabs.ai/agentic/mcp) at
`https://api.priorlabs.ai/mcp/server` using the official `mcp` Python client
(`streamable_http_client` + `ClientSession`). The startup flow:

1. Upload `crop_yield_train.csv` via `upload_dataset` → PUT to presigned URL → store `train_dataset_id`
2. Upload 20% test split → `fit_and_predict_from_dataset` → compute held-out accuracy
3. Run permutation importance (8 × `fit_and_predict` with same `train_dataset_id` → TabPFN KV-cache reuse)

Per-prediction: upload 1-row CSV → `fit_and_predict_from_dataset` (KV-cache hit, fast after startup).
Confidence cross-check via SAP-RPT-1.6 Decisions is applied on top of either backend.

## Climate data

Weather is fetched from [Open-Meteo ERA5 Climate API](https://climate-api.open-meteo.com/v1/climate),
returning 30-year averages (1991-2020) in the same units as the training data:
temperature (°C), humidity (%), rainfall (mm/year). No API key required.

`weather_tool_earthengine.py` shows the equivalent Earth Engine query pattern for
[WeatherNext 3](https://deepmind.google/discover/blog/weathernext/) (Google DeepMind, Sep 2026).
WeatherNext 3 provides 15-day forecasts, not climatological normals — the ERA5 approach is
therefore more consistent with the training data.

## How to run

```bash
pip install -r requirements.txt
export TABPFN_TOKEN=...
export SAP_RPT_TOKEN=bfm_...  # optional — enables dual-model confidence check
                               # get token at https://rpt.cloud.sap/ → Settings
# LiteLLM-compatible OpenAI endpoint (or any OpenAI-compatible proxy):
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=http://localhost:6655/litellm/v1
python demo.py
```

Output shows, for each turn:
- Routing trace (which tools were called with which arguments)
- TabPFN-4 top-3 predictions with probabilities
- 1-sigma fit assessment per feature

```bash
python demo.py --scripted   # scripted scenarios only, no interactive mode
```

The agent uses Anthropic models via a LiteLLM-compatible proxy. If running directly against the Anthropic API, use:

```bash
# LiteLLM proxy (default):
export OPENAI_API_KEY=<litellm-key>
export OPENAI_BASE_URL=http://localhost:6655/litellm/v1

# Direct Anthropic via OpenAI-compatible layer:
export OPENAI_API_KEY=<anthropic-api-key>
export OPENAI_BASE_URL=https://api.anthropic.com
```

Models used: `claude-sonnet-4-6` (router), `claude-haiku-4-5` (query classifier).

## Demo scenarios

| Scenario | Route | Input | Tools |
|----------|-------|-------|-------|
| 1 | PREDICTION | "In Nairobi, Kenya. High nitrogen, low phosphorus, pH 6.5." | {E,D} → A |
| 2 | COMPARISON | "What conditions does coffee need? Would it work?" | B → C |
| 3 | COMPARISON | "What about rice instead?" | B → C (session state) |
| 4 | LOOKUP | "What nitrogen level does maize typically need?" | B only |
| 5 | PREDICTION | "I moved to Mumbai, India. Keep my soil. What do you recommend?" | D → A (session soil) |

Scenarios 2–3 test session state: soil and climate from scenario 1 are reused without re-asking.
Scenario 4 demonstrates that the agent does not call TabPFN for a pure knowledge lookup.
Scenario 5 shows the agent fetching new climate data while keeping the session soil values.
