"""Train the PM2.5 forecaster from MongoDB history.

Usage:
    python -m ml.train --city Hyderabad --days 90
Backfills history from the API into MongoDB, then trains and evaluates
against a naive "same as now" baseline using a time-based split.
"""
import argparse
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from services import aqi_api, db
from ml.features import HORIZON, FEATURES, to_hourly, make_frame

MODEL_PATH = Path(__file__).with_name("pm25_model.joblib")


def backfill(geo, key, days):
    end = int(time.time())
    start = end - days * 86400
    chunk = 30 * 86400
    saved = 0
    for s in range(start, end, chunk):
        saved += db.save_readings(key, geo, aqi_api.history(geo["lat"], geo["lon"], s, min(s + chunk, end)))
    print(f"Backfilled {saved} readings")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--days", type=int, default=90)
    args = ap.parse_args()

    if db.get_db() is None:
        raise SystemExit("MONGO_URI is not set.")
    geo = aqi_api.geocode(args.city)
    key = db.city_key(geo)
    backfill(geo, key, args.days)

    df = to_hourly(db.get_history(key, hours=args.days * 24))
    X = make_frame(df)
    data = X.join(df["pm2_5"].shift(-HORIZON).rename("y")).dropna()
    if len(data) < 200:
        raise SystemExit(f"Only {len(data)} usable rows; need more history.")

    split = int(len(data) * 0.8)  # chronological split, no shuffling
    train, test = data.iloc[:split], data.iloc[split:]
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42)
    model.fit(train[FEATURES], train["y"])

    pred, base = model.predict(test[FEATURES]), test["pm25_lag0"]
    rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
    metrics = {
        "model_mae": round(float(mean_absolute_error(test["y"], pred)), 2),
        "model_rmse": round(rmse(test["y"], pred), 2),
        "baseline_mae": round(float(mean_absolute_error(test["y"], base)), 2),
        "baseline_rmse": round(rmse(test["y"], base), 2),
        "train_rows": len(train), "test_rows": len(test), "city": geo["name"],
    }
    print(metrics)

    model.fit(data[FEATURES], data["y"])  # refit on everything for deployment
    joblib.dump({"model": model, "metrics": metrics}, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()