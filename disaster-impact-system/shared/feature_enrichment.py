import json
import math
import os
from functools import lru_cache
from typing import Dict

REGION_PROFILES: Dict[str, Dict[str, float]] = {
    "Kerala": {"lat": 9.9816, "lon": 76.2999, "density_factor": 1.2},
    "Maharashtra": {"lat": 19.0760, "lon": 72.8777, "density_factor": 1.35},
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "density_factor": 1.8},
    "Assam": {"lat": 26.1445, "lon": 91.7362, "density_factor": 1.15},
    "TamilNadu": {"lat": 13.0827, "lon": 80.2707, "density_factor": 1.25},
    "Gujarat": {"lat": 23.0225, "lon": 72.5714, "density_factor": 1.05},
    "Uttarakhand": {"lat": 30.3165, "lon": 78.0322, "density_factor": 0.75},
    "Rajasthan": {"lat": 26.9124, "lon": 75.7873, "density_factor": 0.9}
}

SEASON_MAP = {
    "Winter": {12, 1, 2},
    "Summer": {3, 4, 5},
    "Monsoon": {6, 7, 8, 9, 10, 11}
}

DEFAULT_REGION = "Kerala"
DEFAULT_SEASON = "Monsoon"
DEFAULT_DENSITY = 1.0

default_weather = {
    "temperature": 30,
    "humidity": 75,
    "rain_mm": 120,
    "wind_kmph": 20
}


@lru_cache(maxsize=1)
def _load_weather_data(base_dir: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    static_path = os.path.join(base_dir, "backend", "static", "weather_samples.json")
    if not os.path.exists(static_path):
        return {}
    with open(static_path, "r", encoding="utf-8") as fp:
        try:
            return json.load(fp)
        except json.JSONDecodeError:
            return {}


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    # Use Haversine to get distance in km for regional approximation.
    r = 6371
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def infer_region(lat: float, lon: float) -> str:
    if lat is None or lon is None:
        return DEFAULT_REGION
    best_region = DEFAULT_REGION
    best_distance = float("inf")
    for region, meta in REGION_PROFILES.items():
        distance = _haversine(lat, lon, meta["lat"], meta["lon"])
        if distance < best_distance:
            best_region = region
            best_distance = distance
    return best_region


def infer_season(month: float) -> str:
    try:
        index = int(round(float(month)))
    except (ValueError, TypeError):
        return DEFAULT_SEASON
    if index < 1 or index > 12:
        return DEFAULT_SEASON
    for name, months in SEASON_MAP.items():
        if index in months:
            return name
    return DEFAULT_SEASON


def _get_base_dir(provided: str | None = None) -> str:
    if provided:
        return provided
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def get_weather_metrics(region: str, season: str, base_dir: str | None = None) -> Dict[str, float]:
    data = _load_weather_data(_get_base_dir(base_dir))
    season_data = data.get(region, {}).get(season)
    if not season_data:
        return default_weather.copy()
    metrics = {k: float(v) for k, v in season_data.items()}
    return {
        "temperature": metrics.get("temperature", default_weather["temperature"]),
        "humidity": metrics.get("humidity", default_weather["humidity"]),
        "rain_mm": metrics.get("rain_mm", default_weather["rain_mm"]),
        "wind_kmph": metrics.get("wind_kmph", default_weather["wind_kmph"])
    }


def augment_feature_vector(features: Dict[str, float], base_dir: str | None = None) -> Dict[str, float]:
    result = dict(features)
    lat = features.get("latitude")
    lon = features.get("longitude")
    month = features.get("month")

    region = infer_region(lat, lon)
    season = infer_season(month)
    weather = get_weather_metrics(region, season, base_dir)
    density = REGION_PROFILES.get(region, {}).get("density_factor", DEFAULT_DENSITY)

    result.update({
        "region_key": region,
        "season_key": season,
        "region_density": density,
        "weather_temperature": weather["temperature"],
        "weather_humidity": weather["humidity"],
        "weather_rain_mm": weather["rain_mm"],
        "weather_wind_kmph": weather["wind_kmph"]
    })
    return result


def augment_dataframe(frame, base_dir: str | None = None):
    import pandas as pd

    def _augment_row(row):
        enriched = augment_feature_vector(
            {
                "latitude": row.get("Latitude"),
                "longitude": row.get("Longitude"),
                "month": row.get("Start Month")
            },
            base_dir=base_dir
        )
        return pd.Series(
            {
                "Region Key": enriched["region_key"],
                "Season Key": enriched["season_key"],
                "Region Density": enriched["region_density"],
                "Weather Temperature": enriched["weather_temperature"],
                "Weather Humidity": enriched["weather_humidity"],
                "Weather Rain_mm": enriched["weather_rain_mm"],
                "Weather Wind_kmph": enriched["weather_wind_kmph"],
            }
        )

    enrichment = frame.apply(_augment_row, axis=1)
    for column in enrichment.columns:
        frame[column] = enrichment[column]
    return frame
