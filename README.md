# Advent of TabPFN-4 — Door 10: Best Predictive Agent

Dataset: Crop Recommendation Dataset (2,200 rows, 22 crops, 7 soil/weather features)

## What we built

A Claude-based routing agent that handles natural language queries from farmers. The agent decides whether to call TabPFN-4 for predictions, look up a knowledge base, or combine both.

**Three routing scenarios:**
1. "What crop should I grow?" → TabPFN-4 predicts the best crop from N/P/K/temperature/humidity/pH/rainfall
2. "What does rice need?" → knowledge base lookup
3. "Will wheat work for my conditions?" → TabPFN prediction + requirement comparison

## How to run

```bash
pip install "tabpfn-client>=0.11.2" anthropic
export TABPFN_TOKEN=...
export ANTHROPIC_API_KEY=...
python demo.py
```

## Architecture

```
User query
    ↓
Router (Claude claude-sonnet-4-6)
    ├── predict_best_crop(N, P, K, temp, humidity, pH, rainfall) → TabPFN-4
    ├── lookup_crop_requirements(crop_name) → knowledge_base.py
    └── compare_to_ideal(conditions, crop) → both
```

Data: `data/crop_yield.csv` (not in repo, 22 crops x 100 rows each, perfectly balanced).
