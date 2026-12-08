
import os
import json
import secrets
import urllib.parse
import urllib.request
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect, session, url_for
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from transformers import pipeline
from PIL import Image, UnidentifiedImageError


app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))

UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "static/uploads")
DATABASE = os.environ.get("DATABASE_PATH", "crop_history.db")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # Maximum 8 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
CONFIDENCE_THRESHOLD = 70
MIN_IMAGE_DIMENSION = 100


# -------------------- FILE VALIDATION --------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def validate_leaf_image(image_path):
    """
    Checks image integrity, format and minimum dimensions.

    Important:
    These checks do NOT prove that an image contains a crop leaf.
    A dedicated leaf/non-leaf detection model is needed for stronger
    image-content validation.
    """
    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            width, height = img.size
            image_format = img.format

            if image_format not in {"JPEG", "PNG"}:
                return False, "Please upload a JPG, JPEG or PNG image."

            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                return False, (
                    "Image is too small. Please upload a clearer "
                    "crop-leaf photo."
                )

            # Normalize unusual image modes before AI analysis.
            normalized = img.convert("RGB")
            normalized.save(
                image_path,
                format="JPEG",
                quality=92,
                optimize=True
            )

        return True, None

    except (UnidentifiedImageError, OSError, ValueError):
        return False, (
            "This file is not a valid image. Please upload a clear "
            "JPG or PNG photo."
        )


# -------------------- DATABASE --------------------

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease TEXT,
            health_score INTEGER,
            severity TEXT,
            recommendation TEXT,
            image_file TEXT,
            created_at TEXT,
            user_id INTEGER
        )
    """)

    columns = [
        row["name"]
        for row in cursor.execute(
            "PRAGMA table_info(history)"
        ).fetchall()
    ]

    # Upgrade old databases without deleting previous reports.
    if "user_id" not in columns:
        cursor.execute(
            "ALTER TABLE history ADD COLUMN user_id INTEGER"
        )

    if "ai_confidence" not in columns:
        cursor.execute(
            "ALTER TABLE history ADD COLUMN ai_confidence INTEGER"
        )

        # Old health_score values were actually AI confidence values.
        cursor.execute("""
            UPDATE history
            SET ai_confidence = health_score,
                health_score = NULL
            WHERE ai_confidence IS NULL
        """)

    conn.commit()
    conn.close()


init_db()


# -------------------- LOGIN PROTECTION --------------------

def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))

        return view(*args, **kwargs)

    return wrapped_view


# -------------------- AI MODEL --------------------

# The model may need an internet connection on its first run.
classifier = pipeline(
    "image-classification",
    model="kimcomehome/plantvillage-vit-leaf-disease"
)

# Separate content check: the disease classifier alone always chooses a
# plant-disease label, even for unrelated photos. CLIP checks whether the
# uploaded photo actually appears to be a close-up of a plant leaf.
leaf_content_checker = pipeline(
    "zero-shot-image-classification",
    model="openai/clip-vit-base-patch32"
)

LEAF_CONTENT_LABELS = [
    "a close-up photograph of a single crop plant leaf",
    "a photograph of an animal",
    "a photograph of a person",
    "a photograph of a vehicle",
    "a photograph of a building",
    "a photograph of food",
    "a landscape photograph",
    "a photograph of an everyday object",
    "a photograph of a whole garden or farm",
]

def is_leaf_photo(image_path):
    """Return whether the image content plausibly shows a close-up leaf."""
    results = leaf_content_checker(image_path, candidate_labels=LEAF_CONTENT_LABELS)
    if not results:
        return False, 0.0
    best = results[0]
    is_leaf = (
        best.get("label") == LEAF_CONTENT_LABELS[0]
        and float(best.get("score", 0.0)) >= 0.35
    )
    return is_leaf, float(best.get("score", 0.0))


# -------------------- WEATHER --------------------

def get_weather(city):
    """Fetch current weather for the entered city or village."""

    if not city or not city.strip():
        return None, "Enter a city or village to include weather information."

    try:
        encoded_city = urllib.parse.quote(city.strip())

        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + encoded_city
            + "&count=5&language=en&format=json"
        )

        with urllib.request.urlopen(geo_url, timeout=10) as response:
            geo_data = json.loads(response.read().decode("utf-8"))

        if not geo_data.get("results"):
            return None, (
                "Location not found. Please enter a valid city or village."
            )

        location = geo_data["results"][0]
        latitude = location["latitude"]
        longitude = location["longitude"]

        weather_url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={latitude}&longitude={longitude}"
            "&current=temperature_2m,relative_humidity_2m,weather_code"
        )

        with urllib.request.urlopen(weather_url, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        current = data["current"]
        code = current["weather_code"]

        if code == 0:
            condition = "Clear Sky"
        elif code in [1, 2, 3]:
            condition = "Cloudy"
        elif code in [45, 48]:
            condition = "Foggy"
        elif code in [51, 53, 55, 61, 63, 65, 66, 67]:
            condition = "Rainy"
        elif code in [80, 81, 82]:
            condition = "Rain Showers"
        elif code in [95, 96, 99]:
            condition = "Thunderstorm"
        else:
            condition = "Normal Weather"

        result = {
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "condition": condition,
            "location": location.get("name", city.strip())
        }

        return result, None

    except Exception as exc:
        print("WEATHER ERROR:", exc)
        return None, (
            "Unable to fetch weather right now. "
            "Check your internet connection."
        )


# -------------------- PREDICTION INTERPRETATION --------------------

def get_prediction_result(raw_label, confidence):
    """
    Interpret predictions cautiously.
    Confidence is not the same as crop health.
    """

    label = raw_label.lower()
    disease = raw_label.replace("___", " - ").replace("_", " ").strip()

    if confidence < CONFIDENCE_THRESHOLD:
        return disease, "Uncertain Result", (
            f"AI confidence is {confidence}%, below the "
            f"{CONFIDENCE_THRESHOLD}% review threshold. "
            "The result should not be treated as a reliable diagnosis. "
            "Upload a sharp, well-lit photo showing one crop leaf. "
            "Consult an agriculture expert if symptoms persist."
        )

    if "healthy" in label:
        return disease, "Possible Healthy", (
            "The AI classifies this image as possibly healthy. "
            "This does not guarantee that the plant is disease-free. "
            "Continue monitoring the crop and follow normal crop-care "
            "practices."
        )

    disease_advice = [
        (
            ("early_blight", "early blight"),
            "Possible Early Blight pattern detected. Inspect affected "
            "leaves, maintain good airflow, and seek agricultural "
            "guidance before treatment."
        ),
        (
            ("late_blight", "late blight"),
            "Possible Late Blight pattern detected. Monitor nearby "
            "plants and seek local agricultural guidance promptly."
        ),
        (
            ("leaf_spot", "leaf spot"),
            "Possible Leaf Spot pattern detected. Inspect the plant "
            "and nearby leaves and seek agricultural guidance "
            "before treatment."
        ),
        (
            ("rust",),
            "Possible Rust pattern detected. Inspect nearby plants "
            "and seek local agricultural guidance before treatment."
        ),
        (
            ("mildew",),
            "Possible Mildew pattern detected. Improve airflow "
            "where appropriate and seek agricultural guidance if "
            "symptoms continue."
        )
    ]

    for terms, advice in disease_advice:
        if any(term in label for term in terms):
            return disease, "Needs Review", (
                advice + " This AI result is an estimate, not a "
                "confirmed diagnosis."
            )

    return disease, "Needs Review", (
        "The model suggests a possible disease class, but the result "
        "is not confirmed. Monitor the plant and consult an agriculture "
        "expert before treatment."
    )


# -------------------- HOME --------------------

@app.route("/")
def home():
    if "user_id" in session:
        return render_template("index.html")

    return redirect(url_for("login"))


# -------------------- REGISTER --------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    error = None

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            error = "Please fill in all fields."

        elif len(password) < 8:
            error = "Password must be at least 8 characters."

        elif password != confirm_password:
            error = "Passwords do not match."

        else:
            conn = get_db()

            try:
                conn.execute(
                    """
                    INSERT INTO users
                        (username, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        username,
                        email,
                        generate_password_hash(password),
                        datetime.now().strftime("%d-%m-%Y %H:%M")
                    )
                )

                conn.commit()

                user = conn.execute(
                    "SELECT id, username FROM users WHERE email = ?",
                    (email,)
                ).fetchone()

                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]

                return redirect(url_for("dashboard"))

            except sqlite3.IntegrityError:
                error = "This email is already registered. Please log in."

            finally:
                conn.close()

    return render_template("register.html", error=error)


# -------------------- LOGIN --------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()

        try:
            user = conn.execute(
                """
                SELECT id, username, email, password_hash
                FROM users
                WHERE email = ?
                """,
                (email,)
            ).fetchone()
        finally:
            conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]

            return redirect(url_for("dashboard"))

        error = "Incorrect email or password."

    return render_template("login.html", error=error)


# -------------------- LOGOUT --------------------

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# -------------------- CROP ANALYSIS --------------------

@app.route("/crop-analysis", methods=["GET", "POST"])
@login_required
def crop_analysis():

    if request.method != "POST":
        return render_template("crop_analysis.html")

    image = request.files.get("crop_image")
    city = request.form.get("city", "").strip()

    if not image or not image.filename:
        return render_template(
            "crop_analysis.html",
            message="Please select a crop image first."
        )

    if not allowed_file(image.filename):
        return render_template(
            "crop_analysis.html",
            message="Please upload only JPG, JPEG or PNG images."
        )

    safe_name = secure_filename(image.filename)

    if not safe_name:
        return render_template(
            "crop_analysis.html",
            message="Invalid filename. Please rename the image and try again."
        )

    filename = f"{secrets.token_hex(8)}_{safe_name}"
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    try:
        image.save(image_path)

        valid, validation_message = validate_leaf_image(image_path)

        if not valid:
            if os.path.exists(image_path):
                os.remove(image_path)

            return render_template(
                "crop_analysis.html",
                message=validation_message
            )

        try:
            leaf_ok, leaf_score = is_leaf_photo(image_path)
            if not leaf_ok:
                if os.path.exists(image_path):
                    os.remove(image_path)
                return render_template(
                    "crop_analysis.html",
                    message=(
                        "Invalid image. Please upload a clear, close-up photo "
                        "of a crop leaf only. Other photos cannot be analyzed."
                    )
                )

            predictions = classifier(image_path, top_k=5)

        except Exception as exc:
            print("AI ERROR:", exc)

            if os.path.exists(image_path):
                os.remove(image_path)

            return render_template(
                "crop_analysis.html",
                message=(
                    "Unable to analyze this image. Please check your "
                    "internet/model setup and try a clear leaf photo."
                )
            )

        if not predictions:
            if os.path.exists(image_path):
                os.remove(image_path)

            return render_template(
                "crop_analysis.html",
                message="No prediction returned. Please try another image."
            )

        best_result = max(
            predictions,
            key=lambda item: item.get("score", 0)
        )

        raw_label = str(best_result.get("label", "Unknown"))
        confidence = int(round(float(best_result.get("score", 0)) * 100))
        confidence = max(0, min(confidence, 100))

        disease, severity, recommendation = get_prediction_result(
            raw_label,
            confidence
        )

        # A confidence percentage is NOT a crop health score.
        health_score = None

        weather_data, weather_error = (
            get_weather(city) if city else (None, None)
        )

        conn = get_db()

        try:
            conn.execute(
                """
                INSERT INTO history
                    (disease, health_score, ai_confidence, severity,
                     recommendation, image_file, created_at, user_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    disease,
                    health_score,
                    confidence,
                    severity,
                    recommendation,
                    filename,
                    datetime.now().strftime("%d-%m-%Y %H:%M"),
                    session["user_id"]
                )
            )

            conn.commit()

        finally:
            conn.close()

        return render_template(
            "result.html",
            disease=disease,
            health_score=None,
            ai_confidence=confidence,
            severity=severity,
            recommendation=recommendation,
            image_file=filename,
            weather=weather_data,
            weather_error=weather_error,
            city=city
        )

    except OSError as exc:
        print("UPLOAD ERROR:", exc)

        if os.path.exists(image_path):
            try:
                os.remove(image_path)
            except OSError:
                pass

        return render_template(
            "crop_analysis.html",
            message="Unable to process this file. Please try another image."
        )


# -------------------- HISTORY --------------------

@app.route("/history")
@login_required
def history():
    conn = get_db()

    try:
        history_data = conn.execute(
            """
            SELECT * FROM history
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (session["user_id"],)
        ).fetchall()

    finally:
        conn.close()

    return render_template("history.html", history=history_data)


# -------------------- DELETE HISTORY --------------------

@app.route("/delete-history/<int:history_id>", methods=["POST"])
@login_required
def delete_history(history_id):
    conn = get_db()

    try:
        report = conn.execute(
            """
            SELECT image_file FROM history
            WHERE id = ? AND user_id = ?
            """,
            (history_id, session["user_id"])
        ).fetchone()

        conn.execute(
            """
            DELETE FROM history
            WHERE id = ? AND user_id = ?
            """,
            (history_id, session["user_id"])
        )

        conn.commit()

    finally:
        conn.close()

    # Remove the uploaded image belonging to this deleted report.
    if report and report["image_file"]:
        image_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            os.path.basename(report["image_file"])
        )

        if os.path.isfile(image_path):
            try:
                os.remove(image_path)
            except OSError:
                pass

    return redirect(url_for("history"))


# -------------------- DASHBOARD --------------------

@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_db()
    uid = session["user_id"]

    try:
        total_analysis = conn.execute(
            "SELECT COUNT(*) FROM history WHERE user_id = ?",
            (uid,)
        ).fetchone()[0]

        healthy_count = conn.execute(
            """
            SELECT COUNT(*) FROM history
            WHERE user_id = ? AND severity = 'Possible Healthy'
            """,
            (uid,)
        ).fetchone()[0]

        disease_count = conn.execute(
            """
            SELECT COUNT(*) FROM history
            WHERE user_id = ? AND severity = 'Needs Review'
            """,
            (uid,)
        ).fetchone()[0]

        uncertain_count = conn.execute(
            """
            SELECT COUNT(*) FROM history
            WHERE user_id = ? AND severity = 'Uncertain Result'
            """,
            (uid,)
        ).fetchone()[0]

        latest_report = conn.execute(
            """
            SELECT * FROM history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (uid,)
        ).fetchone()

    finally:
        conn.close()

    return render_template(
        "dashboard.html",
        total_analysis=total_analysis,
        healthy_count=healthy_count,
        disease_count=disease_count,
        uncertain_count=uncertain_count,
        latest_report=latest_report
    )


# -------------------- WEATHER PAGE --------------------

@app.route("/weather", methods=["GET", "POST"])
@login_required
def weather():
    weather_data = None
    city = None
    error = None

    if request.method == "POST":
        city = request.form.get("city", "").strip()
        weather_data, error = get_weather(city)

    return render_template(
        "weather.html",
        weather=weather_data,
        city=city,
        error=error
    )


# -------------------- UPLOAD SIZE ERROR --------------------

@app.errorhandler(413)
def request_entity_too_large(_error):
    return render_template(
        "crop_analysis.html",
        message="Image is too large. Please upload an image smaller than 8 MB."
    ), 413


if __name__ == "__main__":
    app.run(debug=True)
