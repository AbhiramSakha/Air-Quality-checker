from datetime import datetime, timezone
from flask import Flask, render_template, request, jsonify, redirect, url_for
import time
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import config
from services import aqi_api, aqi_calc, db
from ml import forecast as ml_forecast

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
login_manager = LoginManager(app)
login_manager.login_view = "login"


class User(UserMixin):
    def __init__(self, doc):
        self.id, self.username = str(doc["_id"]), doc["username"]


@login_manager.user_loader
def load_user(uid):
    doc = db.get_user_by_id(uid)
    return User(doc) if doc else None


@app.errorhandler(aqi_api.AQIError)
def handle_api_error(err):
    return jsonify(error=str(err)), err.status


def _locate():
    city = request.args.get("city", "").strip()
    if not city or len(city) > 80:
        raise aqi_api.AQIError("Enter a valid city name.", 400)
    geo = aqi_api.geocode(city)
    return geo, db.city_key(geo)


def _iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/aqi")
def api_aqi():
    geo, key = _locate()
    reading = aqi_api.current(geo["lat"], geo["lon"])
    db.save_readings(key, geo, [reading])  # builds our own history over time
    result = aqi_calc.compute(reading["components"])
    return jsonify(city=geo["name"], state=geo.get("state", ""), country=geo["country"],
                   lat=geo["lat"], lon=geo["lon"], updated=_iso(reading["ts"]),
                   components=reading["components"], **result)


@app.route("/api/forecast")
def api_forecast():
    geo, _ = _locate()
    points = aqi_api.forecast(geo["lat"], geo["lon"])[::3][:24]  # 3-hourly, ~3 days
    return jsonify(points=[{"ts": _iso(p["ts"]), "aqi": aqi_calc.compute(p["components"])["aqi"]}
                           for p in points])


@app.route("/api/history")
def api_history():
    geo, key = _locate()
    hours = min(max(request.args.get("hours", 72, type=int), 1), 720)
    rows = db.get_history(key, hours)
    if len(rows) < min(hours, 24):  # MongoDB empty or unavailable: pull from the API instead
        end = int(time.time())
        api_rows = aqi_api.history(geo["lat"], geo["lon"], end - hours * 3600, end)
        db.save_readings(key, geo, api_rows)
        points = [{"ts": _iso(r["ts"]), "pm2_5": r["components"].get("pm2_5"),
                   "aqi": aqi_calc.compute(r["components"])["aqi"]} for r in api_rows]
    else:
        points = [{"ts": r["ts"].isoformat() + "Z", "pm2_5": r["components"].get("pm2_5"),
                   "aqi": aqi_calc.compute(r["components"])["aqi"]} for r in rows]
    return jsonify(points=points)


@app.route("/api/ml-forecast")
def api_ml_forecast():
    geo, key = _locate()
    return jsonify(ml_forecast.predict(geo, key))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    message = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if db.get_db() is None:
            message = "Database not configured."
        elif len(username) < 3 or len(password) < 8:
            message = "Username needs 3+ characters and password 8+."
        elif db.create_user(username, generate_password_hash(password)):
            return redirect(url_for("login"))
        else:
            message = "Username already taken."
    return render_template("signup.html", message=message)


@app.route("/login", methods=["GET", "POST"])
def login():
    message = None
    if request.method == "POST":
        doc = db.get_user(request.form.get("username", "").strip())
        if doc and check_password_hash(doc["password_hash"], request.form.get("password", "")):
            login_user(User(doc))
            return redirect(url_for("index"))
        message = "Invalid username or password."
    return render_template("login.html", message=message)


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=config.DEBUG)