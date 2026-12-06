"""MongoDB access. Every function degrades gracefully if MONGO_URI is unset."""
from datetime import datetime, timedelta, timezone
from bson import ObjectId
from pymongo import MongoClient, UpdateOne, ASCENDING
from pymongo.errors import PyMongoError
import config

_db = None


def get_db():
    global _db
    if _db is None and config.MONGO_URI:
        client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=4000)
        _db = client[config.MONGO_DB]
        _db.readings.create_index([("city_key", ASCENDING), ("ts", ASCENDING)], unique=True)
        _db.users.create_index("username", unique=True)
    return _db


def city_key(geo):
    return f"{geo['name']},{geo['country']}".lower()


def _to_dt(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)


def save_readings(key, geo, readings):
    db = get_db()
    if db is None or not readings:
        return 0
    ops = [UpdateOne({"city_key": key, "ts": _to_dt(r["ts"])},
                     {"$set": {"city": geo["name"], "lat": geo["lat"], "lon": geo["lon"],
                               "components": r["components"]}}, upsert=True)
           for r in readings]
    try:
        db.readings.bulk_write(ops, ordered=False)
    except PyMongoError:
        return 0
    return len(ops)


def get_history(key, hours=72):
    db = get_db()
    if db is None:
        return []
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=hours)
    try:
        cur = db.readings.find({"city_key": key, "ts": {"$gte": since}}).sort("ts", ASCENDING)
        return [{"ts": d["ts"], "components": d["components"]} for d in cur]
    except PyMongoError:
        return []


def create_user(username, password_hash):
    db = get_db()
    if db is None:
        return False
    try:
        db.users.insert_one({"username": username, "password_hash": password_hash,
                             "created": datetime.utcnow()})
        return True
    except PyMongoError:
        return False


def get_user(username):
    db = get_db()
    return db.users.find_one({"username": username}) if db is not None else None


def get_user_by_id(uid):
    db = get_db()
    try:
        return db.users.find_one({"_id": ObjectId(uid)}) if db is not None else None
    except Exception:
        return None