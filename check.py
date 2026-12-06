import requests
import config

print("Key loaded:", bool(config.OWM_API_KEY), "| length:", len(config.OWM_API_KEY), "(should be 32)")

r = requests.get("https://api.openweathermap.org/data/2.5/air_pollution",
                 params={"lat": 17.38, "lon": 78.48, "appid": config.OWM_API_KEY}, timeout=10)
print("OpenWeatherMap air pollution:", r.status_code, r.text[:120])

if config.MONGO_URI:
    try:
        from pymongo import MongoClient
        MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=2000).admin.command("ping")
        print("MongoDB: OK")
    except Exception as e:
        print("MongoDB: FAILED ->", type(e).__name__)
else:
    print("MongoDB: not configured (fine for now)")