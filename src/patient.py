"""Patient blueprint for DermaInsight."""

import os
import json

from flask import Blueprint, abort, render_template, redirect, url_for, flash, request, current_app, send_from_directory, make_response
from flask_login import login_required, current_user

from config import Config
from src.db import get_db
from src.ml_model import predict, is_demo_mode, generate_gradcam
from src.ai_assistant import generate_patient_explanation
from src.pdf_generator import generate_report_pdf
from src.utils import patient_required, allowed_file, save_upload
from src.analytics import get_patient_analytics, get_patient_history

patient_bp = Blueprint("patient", __name__, url_prefix="/patient")


@patient_bp.route("/dashboard")
@login_required
@patient_required
def dashboard():
    """Show the patient's dashboard with reports, analytics, and progress chart."""
    db = get_db()
    reports = db.execute(
        "SELECT * FROM reports WHERE patient_id = ? ORDER BY created_at DESC",
        (current_user.id,),
    ).fetchall()

    # Compute analytics for dashboard charts and cards
    analytics = get_patient_analytics(current_user.id)

    return render_template(
        "patient/dashboard.html",
        reports=reports,
        analytics=analytics,
        analytics_json=json.dumps(analytics, default=str),
        class_risk=Config.CLASS_RISK,
        demo_mode=is_demo_mode(),
    )


@patient_bp.route("/upload", methods=["GET", "POST"])
@login_required
@patient_required
def upload():
    """Handle skin image upload and prediction."""
    if request.method == "POST":
        if "image" not in request.files:
            flash("No image file uploaded.", "error")
            return redirect(request.url)

        file = request.files["image"]

        if file.filename == "":
            flash("No file selected.", "error")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Invalid file type. Please upload a PNG, JPG, JPEG, BMP, or WEBP image.", "error")
            return redirect(request.url)

        # Save the uploaded file
        filename = save_upload(file, current_app.config["UPLOAD_FOLDER"])
        image_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)

        # Run prediction
        try:
            result = predict(image_path)
        except Exception as e:
            current_app.logger.error(f"Prediction failed: {e}")
            flash("An error occurred during analysis. Please try again.", "error")
            return redirect(request.url)

        # Generate Grad-CAM heatmap (only works with real model)
        gradcam_filename = ""
        if not is_demo_mode():
            gradcam_name = f"gradcam_{filename}"
            gradcam_path = os.path.join(current_app.config["UPLOAD_FOLDER"], gradcam_name)
            if generate_gradcam(image_path, gradcam_path):
                gradcam_filename = gradcam_name

        # Compute risk level for storage
        risk_level = Config.CLASS_RISK.get(result["prediction"], "low")

        # Save report to database (including risk_level)
        db = get_db()
        cursor = db.execute(
            """INSERT INTO reports (patient_id, image_path, prediction, confidence, all_predictions, status, gradcam_path, risk_level)
               VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)""",
            (
                current_user.id,
                filename,
                result["prediction"],
                result["confidence"],
                json.dumps(result["all_predictions"]),
                gradcam_filename,
                risk_level,
            ),
        )
        db.commit()
        report_id = cursor.lastrowid

        flash("Image analyzed successfully!", "success")
        return redirect(url_for("patient.report", report_id=report_id))

    return render_template("patient/upload.html", demo_mode=is_demo_mode())


@patient_bp.route("/report/<int:report_id>")
@login_required
@patient_required
def report(report_id):
    """View a specific report with context-aware AI analysis."""
    db = get_db()
    report_row = db.execute(
        "SELECT * FROM reports WHERE id = ? AND patient_id = ?",
        (report_id, current_user.id),
    ).fetchone()

    if report_row is None:
        flash("Report not found.", "error")
        return redirect(url_for("patient.dashboard"))

    all_predictions = json.loads(report_row["all_predictions"])

    # Get patient history for context-aware AI analysis
    history = get_patient_history(current_user.id, exclude_report_id=report_id)

    # Generate detailed AI analysis report with history context
    ai_explanation = generate_patient_explanation(
        report_row["prediction"], report_row["confidence"], history=history
    )

    # Cache the AI report JSON in the database if not already stored
    try:
        existing_json = report_row["ai_report_json"]
    except (KeyError, IndexError):
        existing_json = ""
    if not existing_json and ai_explanation:
        try:
            care_advice_json = json.dumps({
                "care_types": ai_explanation.get("care_types", []),
                "lifestyle_advice": ai_explanation.get("lifestyle_advice", []),
                "care_disclaimer": ai_explanation.get("care_disclaimer", "")
            })
            medication_guidance = ai_explanation.get("medication_guidance", "")
            db.execute(
                "UPDATE reports SET ai_report_json = ?, care_advice = ?, medication_guidance = ? WHERE id = ?",
                (json.dumps(ai_explanation, default=str), care_advice_json, medication_guidance, report_id),
            )
            db.commit()
        except Exception:
            pass  # Non-critical

    # Check if Grad-CAM image exists
    gradcam_path = ""
    try:
        gradcam_path = report_row["gradcam_path"] or ""
    except (KeyError, IndexError):
        pass

    # Extract care guidance for template
    care_guidance = None
    if ai_explanation:
        care_guidance = {
            "care_types": ai_explanation.get("care_types", []),
            "lifestyle_advice": ai_explanation.get("lifestyle_advice", []),
            "care_disclaimer": ai_explanation.get("care_disclaimer", ""),
            "medication_guidance": ai_explanation.get("medication_guidance", ""),
        }
    else:
        try:
            if report_row.get("care_advice"):
                care_advice_dict = json.loads(report_row["care_advice"])
                care_guidance = {
                    "care_types": care_advice_dict.get("care_types", []),
                    "lifestyle_advice": care_advice_dict.get("lifestyle_advice", []),
                    "care_disclaimer": care_advice_dict.get("care_disclaimer", ""),
                    "medication_guidance": report_row.get("medication_guidance", "")
                }
        except Exception:
            pass

    return render_template(
        "patient/report.html",
        report=report_row,
        all_predictions=all_predictions,
        class_descriptions=Config.CLASS_DESCRIPTIONS,
        class_risk=Config.CLASS_RISK,
        ai_explanation=ai_explanation,
        care_guidance=care_guidance,
        gradcam_path=gradcam_path,
        history=history,
        demo_mode=is_demo_mode(),
    )


@patient_bp.route("/compare")
@login_required
@patient_required
def compare():
    """Compare multiple reports side-by-side."""
    report_ids = request.args.getlist("ids", type=int)
    if len(report_ids) < 2:
        flash("Please select at least 2 reports to compare.", "warning")
        return redirect(url_for("patient.dashboard"))

    # Limit to 4 comparisons
    report_ids = report_ids[:4]

    db = get_db()
    reports = []
    for rid in report_ids:
        row = db.execute(
            "SELECT * FROM reports WHERE id = ? AND patient_id = ?",
            (rid, current_user.id),
        ).fetchone()
        if row:
            reports.append({
                "id": row["id"],
                "image_path": row["image_path"],
                "prediction": row["prediction"],
                "confidence": row["confidence"],
                "risk_level": row["risk_level"] or Config.CLASS_RISK.get(row["prediction"], "low"),
                "created_at": str(row["created_at"]),
                "gradcam_path": row["gradcam_path"] or "",
                "status": row["status"],
            })

    if len(reports) < 2:
        flash("Could not find enough valid reports to compare.", "error")
        return redirect(url_for("patient.dashboard"))

    return render_template(
        "patient/compare.html",
        reports=reports,
        class_risk=Config.CLASS_RISK,
        demo_mode=is_demo_mode(),
    )


@patient_bp.route("/report/<int:report_id>/download")
@login_required
def download_report(report_id):
    """Download a PDF report. Patients can download their own; doctors can download any."""
    db = get_db()

    if current_user.role == "doctor":
        report_row = db.execute(
            """SELECT r.*, u.full_name as patient_name
               FROM reports r JOIN users u ON r.patient_id = u.id
               WHERE r.id = ?""",
            (report_id,),
        ).fetchone()
    else:
        report_row = db.execute(
            """SELECT r.*, u.full_name as patient_name
               FROM reports r JOIN users u ON r.patient_id = u.id
               WHERE r.id = ? AND r.patient_id = ?""",
            (report_id, current_user.id),
        ).fetchone()

    if report_row is None:
        flash("Report not found.", "error")
        if current_user.role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("patient.dashboard"))

    # Get patient history for context
    history = get_patient_history(report_row["patient_id"], exclude_report_id=report_id)

    # Generate AI explanation for inclusion in PDF
    ai_explanation = generate_patient_explanation(
        report_row["prediction"], report_row["confidence"], history=history
    )

    # Build image paths for PDF inclusion
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    image_full_path = os.path.join(upload_folder, report_row["image_path"])
    gradcam_full_path = ""
    try:
        gp = report_row["gradcam_path"]
        if gp:
            gradcam_full_path = os.path.join(upload_folder, gp)
    except (KeyError, IndexError):
        pass

    # Generate the PDF
    pdf_bytes = generate_report_pdf(
        report_data=report_row,
        patient_name=report_row["patient_name"],
        ai_explanation=ai_explanation,
        image_path=image_full_path,
        gradcam_path=gradcam_full_path,
        history=history,
    )

    # Return as downloadable file
    response = make_response(pdf_bytes)
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = f"attachment; filename=DermaInsight_Report_{report_id}.pdf"
    return response


@patient_bp.route("/report/<int:report_id>/delete", methods=["POST"])
@login_required
def delete_report(report_id):
    """Delete a report. Patients can delete their own; doctors can delete any."""
    db = get_db()

    if current_user.role == "doctor":
        report_row = db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    else:
        report_row = db.execute(
            "SELECT * FROM reports WHERE id = ? AND patient_id = ?",
            (report_id, current_user.id),
        ).fetchone()

    if report_row is None:
        flash("Report not found.", "error")
        if current_user.role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("patient.dashboard"))

    upload_folder = current_app.config["UPLOAD_FOLDER"]

    # Delete the uploaded image file
    image_path = os.path.join(upload_folder, report_row["image_path"])
    try:
        if os.path.exists(image_path):
            os.remove(image_path)
    except OSError as e:
        current_app.logger.warning(f"Could not delete image {image_path}: {e}")

    # Delete the Grad-CAM image file
    try:
        gradcam = report_row["gradcam_path"]
        if gradcam:
            gradcam_full = os.path.join(upload_folder, gradcam)
            if os.path.exists(gradcam_full):
                os.remove(gradcam_full)
    except (KeyError, IndexError, OSError) as e:
        current_app.logger.warning(f"Could not delete gradcam: {e}")

    # Delete from database
    db.execute("DELETE FROM reports WHERE id = ?", (report_id,))
    db.commit()

    flash("Report deleted successfully.", "success")
    if current_user.role == "doctor":
        return redirect(url_for("doctor.dashboard"))
    return redirect(url_for("patient.dashboard"))


@patient_bp.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):
    """Serve uploaded images (including Grad-CAM) to the owning patient or any doctor."""
    if filename != os.path.basename(filename):
        abort(404)

    # For gradcam images, check the original report ownership
    check_filename = filename
    if filename.startswith("gradcam_"):
        check_filename = filename[len("gradcam_"):]

    db = get_db()
    report_row = db.execute(
        "SELECT patient_id FROM reports WHERE image_path = ? OR gradcam_path = ?",
        (check_filename, filename),
    ).fetchone()

    if report_row is None:
        abort(404)

    if current_user.role != "doctor" and int(report_row["patient_id"]) != int(current_user.id):
        abort(403)

    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)
