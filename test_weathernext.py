"""
Test WeatherNext 3 Earth Engine connection.

Steps before running:
  1. Apply for access (if not done):
     https://docs.google.com/forms/d/e/1FAIpQLSeCf1JY8G78UDWzbm0ly9kJxfSjUIJT5WyMR_HiNqCm-IHIBg/viewform

  2. Authenticate (one-time, opens browser):
     earthengine authenticate
     OR: .venv/bin/python3 -c "import ee; ee.Authenticate()"

  3. (Optional) Set GCP project:
     export GCP_PROJECT=your-project-id

  4. Run this test:
     .venv/bin/python3 test_weathernext.py
"""

import sys
import os


def test_ee_init():
    print("1. Testing Earth Engine initialization...")
    try:
        import ee
        project = os.environ.get("GCP_PROJECT")
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        print("   ✓ EE initialized")
        return True
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        print("   → Run: earthengine authenticate")
        return False


def test_weathernext_access():
    print("2. Testing WeatherNext 3 collection access...")
    try:
        import ee
        col = ee.ImageCollection("weathernext_3_0_0_0p1deg").limit(1)
        info = col.getInfo()
        n = len(info.get("features", []))
        print(f"   ✓ Collection accessible ({n} images in sample)")
        if n > 0:
            bands = info["features"][0].get("bands", [])
            print(f"   Available bands: {[b['id'] for b in bands[:10]]}")
        return True
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        if "not allowlisted" in str(e) or "access" in str(e).lower():
            print("   → Submit access form:")
            print("     https://docs.google.com/forms/d/e/1FAIpQLSeCf1JY8G78UDWzbm0ly9kJxfSjUIJT5WyMR_HiNqCm-IHIBg/viewform")
        return False


def test_point_query():
    print("3. Testing point query for Nairobi...")
    try:
        from weather_tool_earthengine import get_weather_forecast
        result = get_weather_forecast("Nairobi")
        print(f"   ✓ Got result:")
        for k, v in result.items():
            print(f"     {k}: {v}")
        return True
    except NotImplementedError as e:
        print(f"   ✗ Stub: {e}")
        return False
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False


if __name__ == "__main__":
    print("WeatherNext 3 connection test\n" + "=" * 40)
    ok1 = test_ee_init()
    ok2 = test_weathernext_access() if ok1 else False
    ok3 = test_point_query() if ok2 else False
    print()
    if ok3:
        print("All tests passed — WeatherNext integration is ready.")
        print("To use it in the agent, change agent.py line:")
        print("  from src import weather_tool  →  import weather_tool_earthengine as weather_tool")
    else:
        status = []
        if not ok1:
            status.append("EE auth missing  → earthengine authenticate")
        if ok1 and not ok2:
            status.append("WeatherNext access pending  → submit form above")
        for s in status:
            print(f"  Blocked: {s}")
        sys.exit(1)
