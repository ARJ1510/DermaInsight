"""Authentication blueprint for DermaInsight."""

from flask import Blueprint, current_app, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash

from src.db import get_db
from src import User

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login."""
    if current_user.is_authenticated:
        if current_user.role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("patient.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please fill in all fields.", "error")
            return render_template("auth/login.html")

        db = get_db()
        user_row = db.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

        if user_row is None or not check_password_hash(user_row["password_hash"], password):
            flash("Invalid username or password.", "error")
            return render_template("auth/login.html")

        user = User(
            id=user_row["id"],
            username=user_row["username"],
            email=user_row["email"],
            role=user_row["role"],
            full_name=user_row["full_name"],
        )
        login_user(user)
        flash(f"Welcome back, {user.full_name}!", "success")

        if user.role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("patient.dashboard"))

    return render_template("auth/login.html")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Handle user registration."""
    if current_user.is_authenticated:
        if current_user.role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("patient.dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        role = request.form.get("role", "patient")
        doctor_code = request.form.get("doctor_code", "").strip()

        # Validation
        errors = []
        if not all([full_name, username, email, password, confirm_password]):
            errors.append("All fields are required.")
        if password != confirm_password:
            errors.append("Passwords do not match.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if role not in ("patient", "doctor"):
            errors.append("Invalid role selected.")
        if role == "doctor":
            expected_code = current_app.config.get("DOCTOR_REGISTRATION_CODE", "")
            if not expected_code:
                errors.append("Doctor registration is currently disabled. Please contact the administrator.")
            elif doctor_code != expected_code:
                errors.append("Invalid doctor registration code.")

        if errors:
            for err in errors:
                flash(err, "error")
            return render_template("auth/register.html")

        db = get_db()

        # Check for existing user
        existing = db.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?", (username, email)
        ).fetchone()
        if existing:
            flash("Username or email already registered.", "error")
            return render_template("auth/register.html")

        # Create user
        password_hash = generate_password_hash(password)
        cursor = db.execute(
            "INSERT INTO users (username, email, password_hash, role, full_name) VALUES (?, ?, ?, ?, ?)",
            (username, email, password_hash, role, full_name),
        )
        db.commit()

        # Auto-login
        user = User(
            id=cursor.lastrowid,
            username=username,
            email=email,
            role=role,
            full_name=full_name,
        )
        login_user(user)
        flash(f"Account created successfully! Welcome, {full_name}.", "success")

        if role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("patient.dashboard"))

    return render_template("auth/register.html")


@auth_bp.route("/logout")
@login_required
def logout():
    """Log out the current user."""
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/delete_account", methods=["POST"])
@login_required
def delete_account():
    """Delete the current user's account, all their reports, and uploaded images."""
    import os

    db = get_db()
    user_id = current_user.id

    # Find all reports for this user to delete associated images
    reports = db.execute(
        "SELECT image_path FROM reports WHERE patient_id = ?", (user_id,)
    ).fetchall()

    # Delete uploaded image files safely
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    for report in reports:
        image_file = os.path.join(upload_folder, report["image_path"])
        try:
            if os.path.exists(image_file):
                os.remove(image_file)
        except OSError as e:
            current_app.logger.warning(f"Could not delete image {image_file}: {e}")

    # Delete all reports for this user
    db.execute("DELETE FROM reports WHERE patient_id = ?", (user_id,))

    # Delete the user account
    db.execute("DELETE FROM users WHERE id = ?", (user_id,))
    db.commit()

    # Log out the user
    logout_user()

    flash("Your account and all associated data have been permanently deleted.", "info")
    return redirect(url_for("auth.login"))

