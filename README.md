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
   ┌────┼────┬────┬────┐
   ▼    ▼    ▼    ▼    ▼
   E    D    A    B    C
```

| Tool | File | What it does |
|------|------|-------------|
| E — `extract_params_from_text` | `src/extract_tool.py` | Claude Haiku extracts N/P/K/pH from free text |
| D — `get_weather_forecast` | `src/weather_tool.py` | Open-Meteo ERA5 30-year climatological normals |
| A — `predict_best_crop` | `src/tabpfn_tool.py` | TabPFN-4, fit once at startup |
| B — `lookup_crop_requirements` | `src/knowledge_tool.py` | Median+IQR from training data |
| C — `compare_to_ideal` | `src/knowledge_tool.py` | 1-sigma flagging per feature |

**Routing rules (system_prompt.txt):**
- City mentioned + weather not in session → D before A
- Soil params in natural language + not in session → E before A
- Follow-up questions → agent reads session state, does not ask again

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

## Demo scenarios

| Scenario | Input | Expected routing |
|----------|-------|-----------------|
| 1 | "In Nairobi, Kenya. High nitrogen, low phosphorus, pH 6.5." | E → D → A |
| 2 | "What conditions does coffee need? Would it work?" | B → C |
| 3 | "What about rice instead?" | B → C (session state used, no re-query) |

Scenario 3 tests that the agent uses session state from scenarios 1–2 without
asking the user to restate soil or climate values.
