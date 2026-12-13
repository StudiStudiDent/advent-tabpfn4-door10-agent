"""
Open-Meteo Climate API wrapper.

Returns 30-year climatological normals (1991-2020) matching the units
of the crop_yield.csv training data:
  - temperature  : °C  (annual mean of daily means)
  - humidity     : %   (annual mean of daily means)
  - rainfall     : mm  (annual total, averaged over 30 years)

Geocoding via Open-Meteo Geocoding API (no API key required).
"""

import requests
from src import session

_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
_CLIMATE_URL = "https://climate-api.open-meteo.com/v1/climate"

# ERA5-Land reanalysis, good global coverage at 0.1° resolution
_CLIMATE_MODEL = "ERA5"
_START = "1991-01-01"
_END = "2020-12-31"


def _geocode(city_name: str) -> tuple[float, float, str]:
    resp = requests.get(_GEO_URL, params={"name": city_name, "count": 1}, timeout=10)
    resp.raise_for_status()
    results = resp.json().get("results", [])
    if not results:
        raise ValueError(f"City not found: {city_name!r}")
    r = results[0]
    label = f"{r['name']}, {r.get('country', '')}"
    return r["latitude"], r["longitude"], label


def _fetch_climate(lat: float, lon: float) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": _START,
        "end_date": _END,
        "models": _CLIMATE_MODEL,
        "daily": "temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
    }
    resp = requests.get(_CLIMATE_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _annual_mean(values: list) -> float:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def _annual_rainfall(values: list) -> float:
    """Sum all daily precipitation values, then scale to match ~12 months mean."""
    vals = [v for v in values if v is not None]
    total = sum(vals)
    years = len(vals) / 365.25
    return round(total / years, 2) if years > 0 else 0.0


def get_weather_forecast(city_name: str) -> dict:
    """
    Fetch 30-year climatological normals for a city.
    Returns dict with temperature (°C), humidity (%), rainfall (mm/year).
    Writes results into session["climate"] and session["location"].
    """
    lat, lon, label = _geocode(city_name)
    data = _fetch_climate(lat, lon)

    daily = data.get("daily", {})
    temperature = _annual_mean(daily.get("temperature_2m_mean", []))
    humidity = _annual_mean(daily.get("relative_humidity_2m_mean", []))
    rainfall = _annual_rainfall(daily.get("precipitation_sum", []))

    climate = {
        "temperature": temperature,
        "humidity": humidity,
        "rainfall": rainfall,
    }
    session.SESSION["climate"].update(climate)
    session.SESSION["location"] = label

    return {
        "location": label,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "rainfall_mm_year": rainfall,
        "source": "Open-Meteo ERA5 climatological normals 1991-2020",
    }
