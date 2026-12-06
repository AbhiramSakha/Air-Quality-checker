import os
import secrets
from dotenv import load_dotenv

load_dotenv()

OWM_API_KEY = os.environ.get("OWM_API_KEY", "")
MONGO_URI = os.environ.get("MONGO_URI", "")
MONGO_DB = os.environ.get("MONGO_DB", "air_quality")
# Without a fixed SECRET_KEY, logins reset on every restart.
SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"