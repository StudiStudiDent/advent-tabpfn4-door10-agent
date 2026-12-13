"""
WeatherNext 3 — Google DeepMind Earth Engine stub.

This file shows how to replace weather_tool.py with WeatherNext 3
once you have a GCP project. It is commented out because WeatherNext 3
requires Google Earth Engine authentication (OAuth + project billing).

WeatherNext 3 facts:
  - Published: September 2026, Google DeepMind
  - Resolution: 5 km global, hourly forecasts
  - Horizon: 15 days, 64 ensemble members
  - Access: Google Earth Engine (ee.ImageCollection)

WeatherNext 3 is designed for short-term weather forecasting.
For crop recommendation we need climatological normals (30-year averages),
so weather_tool.py uses Open-Meteo ERA5 instead — same units, no GCP needed.

To swap in WeatherNext 3 for a live weather comparison demo:
  1. pip install earthengine-api
  2. Run `earthengine authenticate` (OAuth browser flow)
  3. Replace the get_weather_forecast import in agent.py:
       from weather_tool_earthengine import get_weather_forecast

The stub code below shows the Earth Engine query pattern.
"""

# import ee
# import numpy as np
#
# def _init_ee():
#     ee.Authenticate()
#     ee.Initialize(project="your-gcp-project-id")
#
#
# def get_weather_forecast(city_name: str) -> dict:
#     """
#     WeatherNext 3 stub: fetch ensemble mean temperature and precipitation
#     for the next 15 days at city location.
#
#     NOTE: Returns short-term forecast values, NOT climatological normals.
#     Predictions trained on annual averages will be less accurate with these.
#     Use weather_tool.py (ERA5) for a fair comparison.
#     """
#     _init_ee()
#
#     # Geocode city (would use Nominatim or GCP Geocoding API)
#     lat, lon = ..., ...
#     point = ee.Geometry.Point([lon, lat])
#
#     # WeatherNext 3 ImageCollection on Earth Engine
#     # (actual collection ID subject to GEE catalog registration)
#     collection = (
#         ee.ImageCollection("GOOGLE/WEATHERNEXT3/HOURLY_ENSEMBLE")
#         .filterDate(ee.Date(ee.Date.now()), ee.Date(ee.Date.now()).advance(15, "day"))
#         .filterBounds(point)
#     )
#
#     # Ensemble mean over 64 members
#     ensemble_mean = collection.select("temperature_2m").mean()
#     temp = ensemble_mean.reduceRegion(
#         reducer=ee.Reducer.mean(), geometry=point, scale=5000
#     ).getInfo()["temperature_2m"]
#
#     precip = (
#         collection.select("precipitation")
#         .sum()
#         .reduceRegion(reducer=ee.Reducer.mean(), geometry=point, scale=5000)
#         .getInfo()["precipitation"]
#     )
#
#     return {
#         "location": city_name,
#         "temperature_c": round(temp - 273.15, 2),   # K → °C
#         "rainfall_mm_15day": round(precip, 2),
#         "source": "WeatherNext 3 (Google DeepMind, 15-day forecast ensemble mean)",
#         "warning": "Short-term forecast — not equivalent to climatological normals used in training data.",
#     }


def get_weather_forecast(city_name: str) -> dict:
    raise NotImplementedError(
        "WeatherNext 3 requires a GCP project and Earth Engine auth. "
        "See the commented stub above. Use weather_tool.py for Open-Meteo ERA5."
    )
