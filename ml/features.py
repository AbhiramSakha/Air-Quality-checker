import numpy as np
import pandas as pd

HORIZON = 6  # predict PM2.5 six hours ahead
LAGS = (0, 1, 2, 3, 6, 12, 24)
FEATURES = [f"pm25_lag{l}" for l in LAGS] + ["pm25_roll6", "pm10", "no2", "hsin", "hcos"]


def to_hourly(records):
    """records: [{'ts': datetime, 'components': {...}}] -> hourly DataFrame."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame([{"ts": r["ts"], **r["components"]} for r in records]).set_index("ts")
    df = df.sort_index().resample("h").mean().interpolate(limit=3)
    for col in ("pm10", "no2"):  # some locations lack a pollutant: fall back safely
        if col not in df or df[col].isna().all():
            df[col] = 0.0
        df[col] = df[col].fillna(df[col].mean())
    return df


def make_frame(df):
    X = pd.DataFrame(index=df.index)
    for l in LAGS:
        X[f"pm25_lag{l}"] = df["pm2_5"].shift(l)
    X["pm25_roll6"] = df["pm2_5"].rolling(6).mean()
    X["pm10"], X["no2"] = df["pm10"], df["no2"]
    X["hsin"] = np.sin(2 * np.pi * df.index.hour / 24)
    X["hcos"] = np.cos(2 * np.pi * df.index.hour / 24)
    return X[FEATURES]