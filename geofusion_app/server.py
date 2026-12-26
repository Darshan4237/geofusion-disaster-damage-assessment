"""GeoFusion demo web server: account handling, uploads, CLAHE, and inference."""

from __future__ import annotations

import json
import hashlib
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

from flask import Flask, g, jsonify, request, send_file, session
from PIL import Image, UnidentifiedImageError
from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

from model_runtime import (
    CLASS_NAMES,
    ModelUnavailable,
    checkpoint_status,
    enhance_image,
    predict,
)


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
INSTANCE_DIR = BASE_DIR / "instance"
UPLOAD_DIR = INSTANCE_DIR / "uploads"
DATABASE_PATH = INSTANCE_DIR / "geofusion.sqlite3"
MAX_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}

INSTANCE_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config.update(
    SECRET_KEY=os.environ.get("GEOFUSION_SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=32 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("GEOFUSION_HTTPS", "0") == "1",
    PERMANENT_SESSION_LIFETIME=60 * 60 * 8,
)


def db() -> sqlite3.Connection:
    if "db" not in g:
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        g.db = connection
    return g.db


@app.teardown_appcontext
def close_db(_error=None) -> None:
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()


def init_db() -> None:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            predicted_class_id INTEGER NOT NULL,
            confidence REAL NOT NULL,
            probabilities_json TEXT NOT NULL,
            weights_json TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            street_original TEXT NOT NULL,
            satellite_original TEXT NOT NULL,
            street_enhanced TEXT NOT NULL,
            satellite_enhanced TEXT NOT NULL,
            street_gradcam TEXT,
            satellite_gradcam TEXT,
            actual_class_id INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_predictions_user_date
            ON predictions(user_id, created_at DESC);
        """
    )
    existing_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
    }
    for column, sql_type in (
        ("street_gradcam", "TEXT"),
        ("satellite_gradcam", "TEXT"),
        ("actual_class_id", "INTEGER"),
    ):
        if column not in existing_columns:
            connection.execute(f"ALTER TABLE predictions ADD COLUMN {column} {sql_type}")
    connection.commit()
    connection.close()


def csrf_token() -> str:
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


@app.before_request
def check_csrf() -> tuple | None:
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        expected = session.get("csrf_token", "")
        supplied = request.headers.get("X-CSRF-Token", "")
        if not expected or not secrets.compare_digest(expected, supplied):
            return jsonify(error="Your session token expired. Reload and try again."), 400
    return None


def current_user():
    user_id = session.get("user_id")
    if user_id is None:
        return None
    return db().execute(
        "SELECT id, email, created_at FROM users WHERE id = ?", (user_id,)
    ).fetchone()


def require_user():
    user = current_user()
    if user is None:
        return None, (jsonify(error="Please sign in to continue."), 401)
    return user, None


def validate_image_upload(field: str):
    uploaded = request.files.get(field)
    if uploaded is None or not uploaded.filename:
        raise ValueError(f"Choose a {field.replace('_', ' ')} image.")
    raw = uploaded.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Each image must be 15 MB or smaller.")
    if uploaded.mimetype not in ALLOWED_MIME:
        raise ValueError("Upload a JPG, PNG, or WebP image.")
    try:
        image = Image.open(__import__("io").BytesIO(raw))
        if image.width * image.height > 40_000_000:
            raise ValueError("Images must be 40 megapixels or smaller.")
        image.verify()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("One of the selected files is not a valid image.") from exc
    # Re-open through the model preprocessing path and normalize to RGB.
    return raw


def parse_coordinates() -> tuple[float | None, float | None]:
    latitude_text = request.form.get("latitude", "").strip()
    longitude_text = request.form.get("longitude", "").strip()
    if not latitude_text and not longitude_text:
        return None, None
    if not latitude_text or not longitude_text:
        raise ValueError("Enter both latitude and longitude, or leave both blank.")
    try:
        latitude, longitude = float(latitude_text), float(longitude_text)
    except ValueError as exc:
        raise ValueError("Latitude and longitude must be numbers.") from exc
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Coordinates are outside valid latitude/longitude ranges.")
    return latitude, longitude


def prediction_json(row: sqlite3.Row, include_media: bool = True) -> dict:
    predicted_id = int(row["predicted_class_id"])
    result = {
        "id": row["id"],
        "created_at": row["created_at"],
        "predicted_class_id": predicted_id,
        "predicted_class": CLASS_NAMES[predicted_id],
        "confidence": float(row["confidence"]),
        "probabilities": json.loads(row["probabilities_json"]),
        "weights": json.loads(row["weights_json"]),
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "actual_class_id": row["actual_class_id"],
    }
    if include_media:
        media = {
            key: f"/api/media/{row['id']}/{key}"
            for key in ("street_original", "satellite_original", "street_enhanced", "satellite_enhanced")
        }
        for key in ("street_gradcam", "satellite_gradcam"):
            if row[key]:
                media[key] = f"/api/media/{row['id']}/{key}"
        result["media"] = media
    return result


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/bootstrap")
def bootstrap():
    user = current_user()
    status = checkpoint_status()
    if user is None:
        account = None
    else:
        count = db().execute(
            "SELECT COUNT(*) AS n FROM predictions WHERE user_id = ?", (user["id"],)
        ).fetchone()["n"]
        account = {"email": user["email"], "created_at": user["created_at"], "prediction_count": count}
    return jsonify(csrf_token=csrf_token(), account=account, model=status)


@app.post("/api/register")
def register():
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
        return jsonify(error="Enter a valid email address."), 400
    if len(password) < 10 or len(password) > 128:
        return jsonify(error="Use a password between 10 and 128 characters."), 400
    now = datetime.now(timezone.utc).isoformat()
    try:
        cursor = db().execute(
            "INSERT INTO users(email, password_hash, created_at) VALUES (?, ?, ?)",
            (email, generate_password_hash(password, method="scrypt"), now),
        )
        db().commit()
    except sqlite3.IntegrityError:
        return jsonify(error="An account with this email already exists."), 409
    session.clear()
    session["user_id"] = cursor.lastrowid
    csrf_token()
    return jsonify(ok=True), 201


@app.post("/api/login")
def login():
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))
    user = db().execute(
        "SELECT id, password_hash FROM users WHERE email = ?", (email,)
    ).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        return jsonify(error="Email or password was not recognized."), 401
    session.clear()
    session["user_id"] = user["id"]
    csrf_token()
    return jsonify(ok=True)


def password_reset_email_settings() -> tuple[str, str, str, int, str, str] | None:
    host = os.environ.get("GEOFUSION_SMTP_HOST", "").strip()
    sender = os.environ.get("GEOFUSION_SMTP_FROM", "").strip()
    if not host or not sender:
        return None
    try:
        port = int(os.environ.get("GEOFUSION_SMTP_PORT", "587"))
    except ValueError:
        return None
    username = os.environ.get("GEOFUSION_SMTP_USER", "").strip()
    password = os.environ.get("GEOFUSION_SMTP_PASSWORD", "")
    public_url = os.environ.get("GEOFUSION_PUBLIC_URL", request.host_url.rstrip("/"))
    return host, sender, public_url.rstrip("/"), port, username, password


def send_password_reset_email(recipient: str, reset_url: str, settings: tuple) -> None:
    host, sender, _public_url, port, username, password = settings
    message = EmailMessage()
    message["Subject"] = "Reset your GeoFusion password"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        "A password reset was requested for your GeoFusion account.\n\n"
        f"Use this one-time link within 30 minutes:\n{reset_url}\n\n"
        "If you did not request this, you can ignore this email."
    )
    context = ssl.create_default_context()
    with smtplib.SMTP(host, port, timeout=15) as smtp:
        smtp.starttls(context=context)
        if username:
            smtp.login(username, password)
        smtp.send_message(message)


@app.post("/api/password-reset/request")
def request_password_reset():
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
        return jsonify(error="Enter a valid email address."), 400
    settings = password_reset_email_settings()
    if settings is None:
        return jsonify(error="Password reset email is not configured. Add SMTP settings to the project .env file."), 503

    user = db().execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if user is not None:
        raw_token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expiry = now.replace(microsecond=0) + timedelta(minutes=30)
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        db().execute("DELETE FROM password_reset_tokens WHERE user_id = ?", (user["id"],))
        db().execute(
            "INSERT INTO password_reset_tokens(token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (token_hash, user["id"], expiry.isoformat(), now.isoformat()),
        )
        db().commit()
        reset_url = f"{settings[2]}/?reset_token={raw_token}#auth-card"
        try:
            send_password_reset_email(email, reset_url, settings)
        except (OSError, smtplib.SMTPException) as exc:
            db().execute("DELETE FROM password_reset_tokens WHERE token_hash = ?", (token_hash,))
            db().commit()
            app.logger.error("Password reset email delivery failed: %s", exc)
            return jsonify(error="Could not send the reset email. Check the SMTP settings in .env and try again."), 503
    return jsonify(ok=True, message="If an account matches that address, a password reset link has been sent.")


@app.post("/api/password-reset/confirm")
def confirm_password_reset():
    payload = request.get_json(silent=True) or {}
    raw_token = str(payload.get("token", ""))
    password = str(payload.get("password", ""))
    if len(password) < 10 or len(password) > 128:
        return jsonify(error="Use a password between 10 and 128 characters."), 400
    if not raw_token or len(raw_token) > 200:
        return jsonify(error="This reset link is invalid or expired. Request a new one."), 400
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    token_row = db().execute(
        "SELECT user_id, expires_at FROM password_reset_tokens WHERE token_hash = ?", (token_hash,)
    ).fetchone()
    now = datetime.now(timezone.utc)
    if token_row is None or datetime.fromisoformat(token_row["expires_at"]) <= now:
        if token_row is not None:
            db().execute("DELETE FROM password_reset_tokens WHERE token_hash = ?", (token_hash,))
            db().commit()
        return jsonify(error="This reset link is invalid or expired. Request a new one."), 400
    db().execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (generate_password_hash(password, method="scrypt"), token_row["user_id"]),
    )
    db().execute("DELETE FROM password_reset_tokens WHERE user_id = ?", (token_row["user_id"],))
    db().commit()
    session.clear()
    return jsonify(ok=True, message="Password updated. You can now log in with your new password.")


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(ok=True)


@app.get("/api/account")
def account():
    user, error = require_user()
    if error:
        return error
    total = db().execute(
        "SELECT COUNT(*) AS n FROM predictions WHERE user_id = ?", (user["id"],)
    ).fetchone()["n"]
    return jsonify(email=user["email"], created_at=user["created_at"], prediction_count=total)


@app.get("/api/history")
def history():
    user, error = require_user()
    if error:
        return error
    rows = db().execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 100",
        (user["id"],),
    ).fetchall()
    return jsonify(predictions=[prediction_json(row) for row in rows])


@app.get("/api/spatial-history")
def spatial_history():
    user, error = require_user()
    if error:
        return error
    rows = db().execute(
        """SELECT id, created_at, predicted_class_id, confidence, latitude, longitude,
                  actual_class_id
           FROM predictions WHERE user_id = ? AND latitude IS NOT NULL AND longitude IS NOT NULL
           ORDER BY created_at ASC LIMIT 5000""",
        (user["id"],),
    ).fetchall()
    points = []
    for row in rows:
        point = dict(row)
        class_id = int(point["predicted_class_id"])
        point["predicted_class"] = CLASS_NAMES[class_id]
        points.append(point)
    return jsonify(points=points)


@app.get("/api/analytics-history")
def analytics_history():
    user, error = require_user()
    if error:
        return error
    rows = db().execute(
        """SELECT id, created_at, predicted_class_id, confidence, latitude, longitude,
                  actual_class_id
           FROM predictions WHERE user_id = ? ORDER BY created_at ASC LIMIT 5000""",
        (user["id"],),
    ).fetchall()
    return jsonify(predictions=[dict(row) for row in rows])


@app.post("/api/predictions/<prediction_id>/label")
def label_prediction(prediction_id: str):
    user, error = require_user()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    try:
        actual_class_id = int(payload.get("actual_class_id"))
    except (TypeError, ValueError):
        return jsonify(error="Choose an actual damage class."), 400
    if actual_class_id not in range(len(CLASS_NAMES)):
        return jsonify(error="Choose one of the three damage classes."), 400
    cursor = db().execute(
        "UPDATE predictions SET actual_class_id = ? WHERE id = ? AND user_id = ?",
        (actual_class_id, prediction_id, user["id"]),
    )
    db().commit()
    if cursor.rowcount == 0:
        return jsonify(error="Saved prediction not found."), 404
    row = db().execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    return jsonify(prediction=prediction_json(row))


@app.post("/api/predict")
def live_predict():
    user, error = require_user()
    if error:
        return error
    try:
        street_raw = validate_image_upload("street_image")
        satellite_raw = validate_image_upload("satellite_image")
        latitude, longitude = parse_coordinates()
        street_enhanced, street_png = enhance_image(street_raw)
        satellite_enhanced, satellite_png = enhance_image(satellite_raw)
        result = predict(street_enhanced, satellite_enhanced)
    except ModelUnavailable as exc:
        return jsonify(error=str(exc), model=checkpoint_status()), 503
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Live model prediction failed")
        return jsonify(error="Prediction failed. Check that the Swin-Tiny checkpoints match the notebook."), 500

    prediction_id = uuid.uuid4().hex
    user_folder = UPLOAD_DIR / str(user["id"])
    user_folder.mkdir(parents=True, exist_ok=True)
    names = {
        "street_original": "street.png",
        "satellite_original": "satellite.png",
        "street_enhanced": "street_clahe.png",
        "satellite_enhanced": "satellite_clahe.png",
        "street_gradcam": "street_gradcam.png",
        "satellite_gradcam": "satellite_gradcam.png",
    }
    paths = {key: f"{user['id']}/{prediction_id}/{name}" for key, name in names.items()}
    prediction_folder = UPLOAD_DIR / str(user["id"]) / prediction_id
    prediction_folder.mkdir(parents=True, exist_ok=True)
    try:
        # Store normalized, verified images under this account's private folder.
        Image.open(__import__("io").BytesIO(street_raw)).convert("RGB").save(prediction_folder / names["street_original"], format="PNG")
        Image.open(__import__("io").BytesIO(satellite_raw)).convert("RGB").save(prediction_folder / names["satellite_original"], format="PNG")
        (prediction_folder / names["street_enhanced"]).write_bytes(street_png)
        (prediction_folder / names["satellite_enhanced"]).write_bytes(satellite_png)
        (prediction_folder / names["street_gradcam"]).write_bytes(result["street_gradcam_png"])
        (prediction_folder / names["satellite_gradcam"]).write_bytes(result["satellite_gradcam_png"])
        now = datetime.now(timezone.utc).isoformat()
        db().execute(
            """INSERT INTO predictions(
                id, user_id, created_at, predicted_class_id, confidence,
                probabilities_json, weights_json, latitude, longitude,
                street_original, satellite_original, street_enhanced, satellite_enhanced,
                street_gradcam, satellite_gradcam
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                prediction_id, user["id"], now, result["predicted_class_id"],
                result["confidence"], json.dumps(result["probabilities"]),
                json.dumps(result["weights"]), latitude, longitude,
                paths["street_original"], paths["satellite_original"],
                paths["street_enhanced"], paths["satellite_enhanced"],
                paths["street_gradcam"], paths["satellite_gradcam"],
            ),
        )
        db().commit()
    except Exception:
        db().rollback()
        for file in prediction_folder.glob("*"):
            file.unlink(missing_ok=True)
        prediction_folder.rmdir()
        app.logger.exception("Could not save prediction files")
        return jsonify(error="Prediction completed but the result could not be saved."), 500

    row = db().execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    return jsonify(prediction=prediction_json(row), device=result["device"]), 201


@app.get("/api/media/<prediction_id>/<kind>")
def media(prediction_id: str, kind: str):
    user, error = require_user()
    if error:
        return error
    if kind not in {"street_original", "satellite_original", "street_enhanced", "satellite_enhanced", "street_gradcam", "satellite_gradcam"}:
        return jsonify(error="Media item not found."), 404
    row = db().execute(
        f"SELECT {kind} FROM predictions WHERE id = ? AND user_id = ?",
        (prediction_id, user["id"]),
    ).fetchone()
    if row is None:
        return jsonify(error="Media item not found."), 404
    path = (UPLOAD_DIR / row[kind]).resolve()
    if UPLOAD_DIR.resolve() not in path.parents or not path.is_file():
        return jsonify(error="Media item not found."), 404
    return send_file(path, mimetype="image/png", conditional=True)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="The upload is too large. Keep the combined files under 32 MB."), 413


init_db()

if __name__ == "__main__":
    # Local demonstration server. Use a production WSGI server and HTTPS for deployment.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
