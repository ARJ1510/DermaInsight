"""Utility functions for DermaInsight."""

import os
import uuid
from functools import wraps

from flask import redirect, url_for, flash
from flask_login import current_user
from werkzeug.utils import secure_filename

from config import Config


def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def save_upload(file, upload_folder):
    """Save an uploaded file with a unique name. Returns the saved filename."""
    original = secure_filename(file.filename)
    ext = original.rsplit(".", 1)[1].lower() if "." in original else "jpg"
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(upload_folder, unique_name)
    file.save(filepath)
    return unique_name


def patient_required(f):
    """Decorator that restricts a route to logged-in patients only."""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash("Please log in to access this page.", "info")
            return redirect(url_for("auth.login"))
        if current_user.role != "patient":
            flash("Access denied. This page is for patients only.", "warning")
            return redirect(url_for("doctor.dashboard"))
        return f(*args, **kwargs)

    return decorated_function


def doctor_required(f):
    """Decorator that restricts a route to logged-in doctors only."""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash("Please log in to access this page.", "info")
            return redirect(url_for("auth.login"))
        if current_user.role != "doctor":
            flash("Access denied. This page is for doctors only.", "warning")
            return redirect(url_for("patient.dashboard"))
        return f(*args, **kwargs)

    return decorated_function


def get_risk_class(risk_level):
    """Return CSS class for a risk level."""
    return {
        "low": "risk-low",
        "moderate": "risk-moderate",
        "high": "risk-high",
        "critical": "risk-critical",
    }.get(risk_level, "risk-low")
