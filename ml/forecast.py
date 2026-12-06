"""On-demand PM2.5 forecaster.

For any city, the first request downloads the last 60 days of hourly data,
trains a small Random Forest, evaluates it on a time-based split against a
naive "same as now" baseline, and caches it for 6 hours. If the model does
not beat the baseline, the baseline is served instead (honest fallback).
"""
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from services import aqi_api, aqi_calc, db
from ml.features import HORIZON, FEATURES, to_hourly, make_frame

TRAIN_DAYS = 60
MIN_ROWS = 200
CACHE_TTL = 6 * 3600
_cache = {}
_lock = threading.Lock()


def _records(rows):
    return [{"ts": datetime.fromtimestamp(r["ts"], tz=timezone.utc).replace(tzinfo=None),
             "components": r["components"]} for r in rows]


def _train(geo, key):
    end = int(time.time())
    rows = aqi_api.history(geo["lat"], geo["lon"], end - TRAIN_DAYS * 86400, end)
    db.save_readings(key, geo, rows)  # grows your own history (no-op without MongoDB)
    df = to_hourly(_records(rows))
    if df.empty or "pm2_5" not in df:
        return {"error": "No PM2.5 data available for this location."}

    data = make_frame(df).join(df["pm2_5"].shift(-HORIZON).rename("y")).dropna()
    if len(data) < MIN_ROWS:
        return {"error": "Not enough recent data for this location to train a model."}

    split = int(len(data) * 0.8)  # chronological split, no shuffling
    train, test = data.iloc[:split], data.iloc[split:]
    model = RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=3,
                                  n_jobs=-1, random_state=42)
    model.fit(train[FEATURES], train["y"])
    pred, base = model.predict(test[FEATURES]), test["pm25_lag0"]

    model_mae = float(mean_absolute_error(test["y"], pred))
    base_mae = float(mean_absolute_error(test["y"], base))
    metrics = {
        "model_mae": round(model_mae, 2),
        "baseline_mae": round(base_mae, 2),
        "model_rmse": round(float(np.sqrt(mean_squared_error(test["y"], pred))), 2),
        "baseline_rmse": round(float(np.sqrt(mean_squared_error(test["y"], base))), 2),
        "improvement_pct": round((base_mae - model_mae) / base_mae * 100, 1) if base_mae else 0.0,
        "train_rows": len(train), "test_rows": len(test), "days": TRAIN_DAYS,
    }
    model.fit(data[FEATURES], data["y"])  # refit on everything for serving
    return {"model": model, "metrics": metrics, "at": time.time()}


def predict(geo, key):
    try:
        with _lock:  # one training at a time keeps small servers responsive
            bundle = _cache.get(key)
            if not bundle or time.time() - bundle["at"] > CACHE_TTL:
                bundle = _train(geo, key)
                if "error" in bundle:
                    return bundle
                _cache[key] = bundle

        end = int(time.time())
        rows = aqi_api.history(geo["lat"], geo["lon"], end - 4 * 86400, end)
        df = to_hourly(_records(rows))
        if len(df) < 30 or "pm2_5" not in df:
            return {"error": "Not enough recent readings to predict yet."}
        row = make_frame(df).iloc[[-1]]
        if row.isna().any().any():
            return {"error": "Recent data has gaps; try again shortly."}

        m = bundle["metrics"]
        current = float(df["pm2_5"].iloc[-1])
        use_model = m["model_mae"] < m["baseline_mae"]
        value = float(bundle["model"].predict(row[FEATURES])[0]) if use_model else current
        value = max(0.0, value)
        name, color, _ = aqi_calc.category(aqi_calc.sub_index("pm2_5", value))
        last = df.index[-1]
        recent = df["pm2_5"].dropna().tail(24)
        return {
            "horizon_hours": HORIZON,
            "predicted_pm2_5": round(value, 1),
            "current_pm2_5": round(current, 1),
            "predicted_category": name, "color": color,
            "method": "model" if use_model else "baseline",
            "based_on": last.isoformat() + "Z",
            "target_time": (last + timedelta(hours=HORIZON)).isoformat() + "Z",
            "recent": [{"ts": t.isoformat() + "Z", "pm2_5": round(float(v), 1)} for t, v in recent.items()],
            "metrics": m,
        }
    except aqi_api.AQIError as e:
        return {"error": str(e)}