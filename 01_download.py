"""
Download crop yield data for the Smallholder Crop Yield Agent (Door 10).

Dataset: FAO crop yield data + World Bank climate indicators
Sources:
- Kaggle crop yield dataset (28k rows, country/year/crop/yield + rainfall/pesticides)
- Fallback: direct CSV from GitHub mirror

Target: hg/ha_yield (yield in hectograms per hectare, regression)
Features: country, item (crop type), year, average_rain_fall_mm_per_year,
          pesticides_tonnes, avg_temp
"""
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Public GitHub mirror of Kaggle crop yield dataset
CROP_URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/crop_production.csv"

# Better: use the well-known Kaggle dataset via GitHub mirror
CROP_YIELD_URL = (
    "https://raw.githubusercontent.com/abhinav-TB/Crop-Yield-Prediction/master/"
    "crop_yield.csv"
)

# Fallback with more features (country + climate)
CROP_WORLD_URL = (
    "https://raw.githubusercontent.com/nikhil1909/Crop-Yield-Prediction/main/"
    "yield_df.csv"
)


def download() -> Path:
    out = DATA_DIR / "crop_yield.csv"
    if out.exists():
        print(f"Already downloaded: {out}")
        return out

    for url in [CROP_WORLD_URL, CROP_YIELD_URL]:
        try:
            print(f"Downloading crop yield data from:\n  {url}")
            urllib.request.urlretrieve(url, out)
            df = pd.read_csv(out)
            print(f"  Rows: {len(df):,}  Columns: {list(df.columns)}")
            if len(df) > 1000:
                return out
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    raise RuntimeError("All download sources failed")


if __name__ == "__main__":
    path = download()
    df = pd.read_csv(path)
    print(f"\nSample:\n{df.head(3).to_string()}")
    print(f"\nCrops: {df.iloc[:,1].nunique() if df.shape[1]>1 else 'n/a'} unique")
