# 🌬️ AirView — Air Quality Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask)
![MongoDB](https://img.shields.io/badge/MongoDB-optional-47A248?logo=mongodb&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Chart.js](https://img.shields.io/badge/Chart.js-4-FF6384?logo=chartdotjs&logoColor=white)

A real-time air quality dashboard. Search any city to see its live **AQI**, pollutant breakdown, a 3-day forecast, historical trends on an interactive map-based dashboard, and a **machine-learning prediction** of PM2.5 six hours ahead. No API key is required.

<!-- Add a screenshot: save it as docs/dashboard.png and uncomment the line below -->
<!-- ![AirView dashboard](docs/dashboard.png) -->

---

## ✨ Features

| | Feature | Details |
|---|---|---|
| 📡 | **Live AQI** | Auto-refreshes every 60 seconds, with countdown and "refreshed Xs ago" indicators |
| 🧮 | **India CPCB AQI** | Calculated from PM2.5, PM10, NO₂, O₃, SO₂ and CO using official NAQI breakpoints, unit-tested |
| 🧪 | **Pollutant tiles** | Concentration, sub-index and category for each pollutant, with the dominant one highlighted |
| 🗺️ | **Interactive map** | Leaflet + OpenStreetMap with Map/Satellite toggle. Searched cities become AQI-coloured pins |
| 📈 | **AQI history** | 24 hours to 30 days, with zoom and pan |
| 🔮 | **3-day forecast** | Hourly forecast converted to AQI |
| 🤖 | **AI prediction** | Per-city Random Forest forecasts PM2.5 six hours ahead, evaluated against a naive baseline |
| 🔐 | **Accounts** | Signup/login with hashed passwords (Flask-Login + MongoDB) |

---

## 🧠 How the ML works

Current AQI is a deterministic calculation. It is not predicted by a model. Machine learning is used only where it adds value: **forecasting**.

1. The first time a city is searched, the app downloads its **last 60 days** of hourly data.
2. It builds features: current and lagged PM2.5 (1, 2, 3, 6, 12, 24 h), a 6-hour rolling mean, PM10, NO₂, and the hour of day (sine/cosine encoded).
3. It trains a `RandomForestRegressor` to predict PM2.5 **6 hours ahead**.
4. It evaluates on a **chronological 80/20 split** (no shuffling, so there is no future leakage) and compares **MAE and RMSE** with a naive "same as now" baseline.
5. If the model does **not** beat the baseline, the app serves the baseline and says so.
6. The trained model is cached for 6 hours, so repeat searches are instant.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    B[Browser<br/>Chart.js + Leaflet] -->|fetch /api/*| F[Flask app]
    F --> A[services/aqi_api.py<br/>Open-Meteo client]
    F --> C[services/aqi_calc.py<br/>CPCB AQI]
    F --> M[(MongoDB<br/>optional)]
    F --> ML[ml/forecast.py<br/>Random Forest]
    A --> O[Open-Meteo<br/>Air Quality + Geocoding]
    ML --> A
```

---

## 📁 Project structure

```
Air-Quality-checker/
├── app.py                  # Flask routes and JSON API
├── config.py               # Settings loaded from .env
├── requirements.txt
├── .env.example
├── services/
│   ├── aqi_api.py          # Open-Meteo client (geocoding, current, forecast, history)
│   ├── aqi_calc.py         # CPCB AQI breakpoints and categories
│   └── db.py               # MongoDB access (degrades gracefully if unavailable)
├── ml/
│   ├── features.py         # Feature engineering
│   ├── forecast.py         # On-demand training and prediction
│   └── train.py            # Optional offline training script
├── templates/              # index.html, login.html, signup.html
├── static/                 # dashboard.css, style.css
└── tests/
    └── test_aqi_calc.py    # Unit tests for the AQI calculation
```

---

## 🚀 Getting started

### Prerequisites
- Python 3.10+
- MongoDB (optional): needed only for login/signup and stored history

### Installation

```bash
git clone https://github.com/AbhiramSakha/Air-Quality-checker.git
cd Air-Quality-checker

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cp .env.example .env           # Windows: copy .env.example .env
```

### Configuration

Edit `.env`:

| Variable | Required | Description |
|---|---|---|
| `MONGO_URI` | No | e.g. `mongodb://localhost:27017/`. Leave empty to run without a database |
| `MONGO_DB` | No | Database name (default `air_quality`) |
| `SECRET_KEY` | Recommended | Long random string for sessions. Generate: `python -c "import secrets; print(secrets.token_hex(32))"` |
| `FLASK_DEBUG` | No | `1` for development only. Keep `0` in production |

### Run

```bash
python app.py
```

Open **http://127.0.0.1:5000** and search for a city, for example `Kakinada` or `Hyderabad`.

### Test

```bash
pytest
```

---

## 🔌 API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/aqi?city=` | Current AQI, category, pollutants, coordinates |
| GET | `/api/forecast?city=` | AQI forecast for the next ~3 days |
| GET | `/api/history?city=&hours=` | AQI history (1–720 hours) |
| GET | `/api/ml-forecast?city=` | PM2.5 prediction six hours ahead, with model metrics |
| GET/POST | `/signup`, `/login`, `/logout` | Authentication |

---

## ⚠️ Limitations

- **The AQI shown is an instantaneous estimate.** Official NAQI uses 24-hour averages (8-hour for CO and O₃), so values can differ from government station readings.
- **The data is modelled, not measured.** Open-Meteo provides atmospheric-model data, not readings from ground sensors. It's good for trends and comparisons, but not a replacement for official monitoring stations.
- NH₃ is not available for India from this data source.
- The ML model is trained on recent history for each city, so its accuracy varies by location. The dashboard always shows its error next to the baseline.

---

## 🛣️ Roadmap

- [ ] Rolling 24-hour average AQI for closer agreement with CPCB methodology
- [ ] "Use my location" button
- [ ] Ground-station data source (e.g. WAQI) for measured values
- [ ] Docker setup and CI with GitHub Actions
- [ ] Email alerts when AQI crosses a threshold

---

## 🚢 Deployment

```bash
gunicorn app:app
```

Set `SECRET_KEY` and `MONGO_URI` (for example a MongoDB Atlas connection string) as environment variables on your host, keep `FLASK_DEBUG=0`, and never commit `.env`.

---

## 🙏 Data and credits

- Air quality and geocoding data: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Maps: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, imagery © Esri
- Charts: [Chart.js](https://www.chartjs.org/) · Map library: [Leaflet](https://leafletjs.com/)
- AQI scale: India Central Pollution Control Board (CPCB) National AQI

---

## 👤 Author

**Abhiram Sakha** — [GitHub](https://github.com/AbhiramSakha)