SESSION: dict = {
    "soil": {},      # N, P, K, ph — persists across turns
    "climate": {},   # temperature, humidity, rainfall from weather tool
    "last_crops": [], # top-3 from last prediction
    "location": "",   # city name from last weather call
}

def reset():
    SESSION["soil"].clear()
    SESSION["climate"].clear()
    SESSION["last_crops"].clear()
    SESSION["location"] = ""

def get_all_params() -> dict:
    """Merge soil + climate into the 7 feature dict TabPFN needs."""
    params = {}
    params.update(SESSION["soil"])
    params.update(SESSION["climate"])
    return params

def missing_features() -> list[str]:
    """Return which of the 7 required features are still unknown."""
    required = {"N", "P", "K", "ph", "temperature", "humidity", "rainfall"}
    return sorted(required - set(get_all_params().keys()))
