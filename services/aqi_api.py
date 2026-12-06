"""Open-Meteo client (no API key needed): geocoding + air quality."""
import time
from datetime import datetime, timezone
import requests

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
_cache = {}

# Open-Meteo field -> our component name (all values are ug/m3)
FIELDS = {"pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2",
          "ozone": "o3", "sulphur_dioxide": "so2", "carbon_monoxide": "co"}
VARS = ",".join(FIELDS)


class AQIError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def _get(url, params, ttl=600):
    key = (url, tuple(sorted(params.items())))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    try:
        resp = requests.get(url, params=params, timeout=15)
    except requests.RequestException:
        raise AQIError("Could not reach the air-quality service.")
    if resp.status_code == 429:
        raise AQIError("API rate limit reached. Try again later.", 429)
    if not resp.ok:
        raise AQIError(f"Air-quality service error ({resp.status_code}).")
    data = resp.json()
    _cache[key] = (time.time(), data)
    return data


def _ts(iso):
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp())


def _components(values):
    comps = {name: values.get(field) for field, name in FIELDS.items()}
    return {k: v for k, v in comps.items() if v is not None}


def _hourly_rows(data):
    h = data.get("hourly", {})
    rows = []
    for i, t in enumerate(h.get("time", [])):
        comps = _components({f: h[f][i] for f in FIELDS if f in h})
        if "pm2_5" in comps:
            rows.append({"ts": _ts(t), "components": comps})
    return rows


def geocode(city):
    data = _get(GEO_URL, {"name": city, "count": 1, "language": "en", "format": "json"}, ttl=86400)
    results = data.get("results")
    if not results:
        raise AQIError(f"City '{city}' not found.", 404)
    g = results[0]
    return {"name": g["name"], "country": g.get("country_code", ""), "state": g.get("admin1", ""),
            "lat": g["latitude"], "lon": g["longitude"]}


def current(lat, lon):
    data = _get(AIR_URL, {"latitude": lat, "longitude": lon, "current": VARS, "timezone": "GMT"})
    cur = data.get("current") or {}
    comps = _components(cur)
    if not comps:
        raise AQIError("No air-quality data for this location.", 404)
    return {"ts": _ts(cur["time"]) // 3600 * 3600, "components": comps}  # floor to the hour


def forecast(lat, lon):
    data = _get(AIR_URL, {"latitude": lat, "longitude": lon, "hourly": VARS,
                          "forecast_days": 4, "timezone": "GMT"})
    now = time.time()
    return [r for r in _hourly_rows(data) if r["ts"] >= now]


def history(lat, lon, start, end):
    days = min(92, int((time.time() - start) // 86400) + 1)
    data = _get(AIR_URL, {"latitude": lat, "longitude": lon, "hourly": VARS,
                          "past_days": days, "forecast_days": 1, "timezone": "GMT"}, ttl=3600)
    return [r for r in _hourly_rows(data) if start <= r["ts"] <= end]