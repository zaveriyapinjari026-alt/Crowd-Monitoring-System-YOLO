from flask import Flask, render_template, request, redirect, url_for, flash, Response, jsonify, send_file, session
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from pathlib import Path
from datetime import datetime
import cv2
import sqlite3
import os
import uuid
import csv
import io

from utils.detector import CrowdDetector
from utils.live_camera import LiveCamera
from utils.video_processor import process_video
from utils.database import init_db, add_analysis, get_history, get_stats
from utils.report_generator import generate_pdf_report

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
PROCESSED_FOLDER = BASE_DIR / "static" / "processed"
REPORT_FOLDER = BASE_DIR / "reports"

for folder in [UPLOAD_FOLDER, PROCESSED_FOLDER, REPORT_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "crowd-monitoring-project-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

ALLOWED_IMAGE = {"png", "jpg", "jpeg", "webp"}
ALLOWED_VIDEO = {"mp4", "avi", "mov", "mkv", "webm"}

detector = CrowdDetector()
live = LiveCamera()

init_db()

@app.context_processor
def inject_user():
    return {"current_user_name": session.get("user_name", "")}

# User accounts are stored separately from crowd-analysis history.
USER_DB = BASE_DIR / "database" / "users.db"
USER_DB.parent.mkdir(parents=True, exist_ok=True)

def get_user_connection():
    conn = sqlite3.connect(USER_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please log in to continue.", "danger")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    wrapped.__name__ = view.__name__
    return wrapped

@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("index"))
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        if not name or not email or not password:
            flash("Please fill in all fields.", "danger")
        elif len(password) < 6:
            flash("Password must contain at least 6 characters.", "danger")
        elif password != confirm_password:
            flash("Passwords do not match.", "danger")
        else:
            conn = get_user_connection()
            try:
                conn.execute(
                    "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (name, email, generate_password_hash(password), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                )
                conn.commit()
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("An account with this email already exists.", "danger")
            finally:
                conn.close()
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("index"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        conn = get_user_connection()
        try:
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        finally:
            conn.close()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["user_email"] = user["email"]
            return redirect(url_for("index"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))

def allowed(filename, extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in extensions

@app.route("/")
@login_required
def index():
    stats = get_stats()
    return render_template("dashboard.html", stats=stats)

@app.route("/image", methods=["GET", "POST"])
@login_required
def image_detection():
    result = None
    if request.method == "POST":
        file = request.files.get("file")
        threshold = int(request.form.get("threshold", 10))
        if not file or file.filename == "":
            flash("Please select an image.", "danger")
            return redirect(url_for("image_detection"))
        if not allowed(file.filename, ALLOWED_IMAGE):
            flash("Unsupported image format.", "danger")
            return redirect(url_for("image_detection"))

        ext = file.filename.rsplit(".", 1)[1].lower()
        safe = secure_filename(file.filename)
        unique = f"{uuid.uuid4().hex}_{safe}"
        input_path = UPLOAD_FOLDER / unique
        file.save(input_path)

        img = cv2.imread(str(input_path))
        if img is None:
            flash("Could not read the image.", "danger")
            return redirect(url_for("image_detection"))

        output = detector.detect_image(img, threshold)
        output_name = f"processed_{unique.rsplit('.',1)[0]}.jpg"
        output_path = PROCESSED_FOLDER / output_name
        cv2.imwrite(str(output_path), output["frame"])

        status = "ALERT" if output["count"] >= threshold else "NORMAL"
        add_analysis(safe, "Image", output["count"], threshold, status)

        result = {
            "image": url_for("static", filename=f"processed/{output_name}"),
            "count": output["count"],
            "threshold": threshold,
            "status": status
        }
    return render_template("image_detection.html", result=result)

@app.route("/video", methods=["GET", "POST"])
@login_required
def video_detection():
    result = None
    if request.method == "POST":
        file = request.files.get("file")
        threshold = int(request.form.get("threshold", 10))
        if not file or file.filename == "":
            flash("Please select a video.", "danger")
            return redirect(url_for("video_detection"))
        if not allowed(file.filename, ALLOWED_VIDEO):
            flash("Unsupported video format.", "danger")
            return redirect(url_for("video_detection"))

        safe = secure_filename(file.filename)
        unique = f"{uuid.uuid4().hex}_{safe}"
        input_path = UPLOAD_FOLDER / unique
        file.save(input_path)

        output_name = f"processed_{unique.rsplit('.',1)[0]}.mp4"
        output_path = PROCESSED_FOLDER / output_name
        try:
            result_data = process_video(str(input_path), str(output_path), detector, threshold)
        except Exception as e:
            flash(f"Video processing failed: {e}", "danger")
            return redirect(url_for("video_detection"))

        status = "ALERT" if result_data["max_count"] >= threshold else "NORMAL"
        add_analysis(safe, "Video", result_data["max_count"], threshold, status)

        result = {
            "video": url_for("static", filename=f"processed/{output_name}"),
            "count": result_data["max_count"],
            "average": result_data["average_count"],
            "threshold": threshold,
            "status": status,
            "frames": result_data["frames"]
        }
    return render_template("video_detection.html", result=result)

@app.route("/live")
@login_required
def live_monitoring():
    return render_template("live_monitoring.html")

@app.route("/video_feed")
@login_required
def video_feed():
    sid = live.start(int(request.args.get("threshold", 10)))
    return Response(live.stream(sid), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/live_stats")
@login_required
def live_stats():
    live.threshold = max(1, int(request.args.get("threshold", live.threshold)))
    return jsonify(live.stats())

@app.route("/stop_camera")
@login_required
def stop_camera():
    stats = live.stats()
    live.stop()
    # Store one summary record for each manually stopped live session so
    # dashboard source analytics and history include webcam monitoring too.
    if stats.get("peak", 0) > 0 or stats.get("alerts", 0) > 0:
        add_analysis(
            "Laptop Webcam Session",
            "Live",
            stats.get("peak", 0),
            live.threshold,
            "ALERT" if stats.get("alerts", 0) > 0 else "NORMAL"
        )
    return jsonify({"status": "stopped"})

@app.route("/history")
@login_required
def history():
    source = request.args.get("source", "all")
    status = request.args.get("status", "all")
    search = request.args.get("search", "").strip()
    return render_template(
        "history.html",
        rows=get_history(source, status, search),
        source=source, status=status, search=search
    )

@app.route("/history/export")
@login_required
def export_history():
    rows = get_history(
        request.args.get("source", "all"),
        request.args.get("status", "all"),
        request.args.get("search", "").strip()
    )
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Date", "File/Session", "Type", "People", "Threshold", "Risk", "Status"])
    for r in rows:
        writer.writerow([r["created_at"], r["filename"], r["analysis_type"],
                         r["people_count"], r["threshold"], r["risk"], r["status"]])
    response = Response(output.getvalue(), mimetype="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=crowd_monitoring_history.csv"
    return response

@app.route("/reports")
@login_required
def reports():
    return render_template("reports.html", rows=get_history())

@app.route("/report/<int:analysis_id>")
@login_required
def report(analysis_id):
    rows = [r for r in get_history() if r["id"] == analysis_id]
    if not rows:
        flash("Report record not found.", "danger")
        return redirect(url_for("reports"))
    row = rows[0]
    path = generate_pdf_report(row, REPORT_FOLDER)
    return send_file(path, as_attachment=True)

@app.route("/api/stats")
@login_required
def api_stats():
    return jsonify(get_stats())

@app.route("/about")
@login_required
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False, threaded=True)
