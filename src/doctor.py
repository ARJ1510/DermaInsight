import json

from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_required, current_user

from config import Config
from src.db import get_db
from src.ml_model import is_demo_mode
from src.ai_assistant import generate_doctor_summary, generate_care_recommendations
from src.utils import doctor_required
from src.analytics import get_doctor_analytics, get_patient_analytics, get_patient_history

doctor_bp = Blueprint("doctor", __name__, url_prefix="/doctor")


@doctor_bp.route("/dashboard")
@login_required
@doctor_required
def dashboard():
    """Show the doctor dashboard with analytics, priority-sorted reports, and charts."""
    db = get_db()

    # Search / filter / sort
    search_query = request.args.get("search", "").strip()
    status_filter = request.args.get("status", "all")
    risk_filter = request.args.get("risk", "all")
    sort_by = request.args.get("sort", "risk")  # 'risk', 'date', 'confidence'

    # Get all patients with report counts
    patients = db.execute(
        """SELECT u.id, u.full_name, u.username, u.email, u.created_at,
                  COUNT(r.id) as report_count,
                  SUM(CASE WHEN r.status = 'pending' THEN 1 ELSE 0 END) as pending_count
           FROM users u
           LEFT JOIN reports r ON u.id = r.patient_id
           WHERE u.role = 'patient'
           GROUP BY u.id
           ORDER BY pending_count DESC, u.full_name ASC"""
    ).fetchall()

    # Build filtered report query
    query = """
        SELECT r.*, u.full_name as patient_name, u.username as patient_username
        FROM reports r
        JOIN users u ON r.patient_id = u.id
        WHERE 1=1
    """
    params = []

    if search_query:
        query += " AND (u.full_name LIKE ? OR u.username LIKE ? OR r.prediction LIKE ?)"
        like = f"%{search_query}%"
        params.extend([like, like, like])

    if status_filter in ("pending", "reviewed"):
        query += " AND r.status = ?"
        params.append(status_filter)

    if risk_filter in ("low", "moderate", "high", "critical"):
        query += " AND r.risk_level = ?"
        params.append(risk_filter)

    # Sort order — priority: risk desc (critical first), then date desc
    if sort_by == "confidence":
        query += " ORDER BY r.confidence DESC"
    elif sort_by == "date":
        query += " ORDER BY r.created_at DESC"
    else:
        # Risk priority: critical > high > moderate > low, then by date
        query += """ ORDER BY
            CASE r.risk_level
                WHEN 'critical' THEN 0
                WHEN 'high' THEN 1
                WHEN 'moderate' THEN 2
                WHEN 'low' THEN 3
                ELSE 4
            END ASC,
            r.created_at DESC"""

    query += " LIMIT 50"
    reports = db.execute(query, params).fetchall()

    # Compute analytics using the analytics module
    analytics = get_doctor_analytics()

    return render_template(
        "doctor/dashboard.html",
        patients=patients,
        reports=reports,
        analytics=analytics,
        analytics_json=json.dumps(analytics, default=str),
        total_reports=analytics["total_reports"],
        pending_reports=analytics["pending_reports"],
        total_patients=analytics["total_patients"],
        high_risk_count=analytics["high_risk_count"],
        search_query=search_query,
        status_filter=status_filter,
        risk_filter=risk_filter,
        sort_by=sort_by,
        class_risk=Config.CLASS_RISK,
        demo_mode=is_demo_mode(),
    )


@doctor_bp.route("/patient/<int:patient_id>")
@login_required
@doctor_required
def patient_detail(patient_id):
    """View a specific patient's report history with analytics."""
    db = get_db()

    patient = db.execute(
        "SELECT * FROM users WHERE id = ? AND role = 'patient'", (patient_id,)
    ).fetchone()

    if patient is None:
        flash("Patient not found.", "error")
        return redirect(url_for("doctor.dashboard"))

    reports = db.execute(
        "SELECT * FROM reports WHERE patient_id = ? ORDER BY created_at DESC",
        (patient_id,),
    ).fetchall()

    # Patient-specific analytics for progress chart
    patient_analytics = get_patient_analytics(patient_id)

    return render_template(
        "doctor/patient_detail.html",
        patient=patient,
        reports=reports,
        patient_analytics=patient_analytics,
        analytics_json=json.dumps(patient_analytics, default=str),
        class_risk=Config.CLASS_RISK,
        demo_mode=is_demo_mode(),
    )


@doctor_bp.route("/report/<int:report_id>")
@login_required
@doctor_required
def report(report_id):
    """View a detailed report with context-aware AI summary."""
    db = get_db()

    report_row = db.execute(
        """SELECT r.*, u.full_name as patient_name, u.username as patient_username, u.email as patient_email
           FROM reports r
           JOIN users u ON r.patient_id = u.id
           WHERE r.id = ?""",
        (report_id,),
    ).fetchone()

    if report_row is None:
        flash("Report not found.", "error")
        return redirect(url_for("doctor.dashboard"))

    all_predictions = json.loads(report_row["all_predictions"])

    # Get patient history for context-aware AI analysis
    history = get_patient_history(report_row["patient_id"], exclude_report_id=report_id)

    # Generate AI assistant summary for the doctor with history context
    ai_summary = generate_doctor_summary(
        report_row["prediction"],
        report_row["confidence"],
        patient_name=report_row["patient_name"],
        history=history,
    )

    # Check if Grad-CAM image exists
    gradcam_path = ""
    try:
        gradcam_path = report_row["gradcam_path"] or ""
    except (KeyError, IndexError):
        pass

    # Load care guidance
    care_guidance = None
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
    
    if not care_guidance:
        risk_level = Config.CLASS_RISK.get(report_row["prediction"], "low")
        care_guidance = generate_care_recommendations(report_row["prediction"], report_row["confidence"], risk_level)

    return render_template(
        "doctor/report.html",
        report=report_row,
        all_predictions=all_predictions,
        class_descriptions=Config.CLASS_DESCRIPTIONS,
        class_risk=Config.CLASS_RISK,
        ai_summary=ai_summary,
        care_guidance=care_guidance,
        gradcam_path=gradcam_path,
        history=history,
        demo_mode=is_demo_mode(),
    )


@doctor_bp.route("/report/<int:report_id>/notes", methods=["POST"])
@login_required
@doctor_required
def add_notes(report_id):
    """Add doctor notes to a report and mark as reviewed."""
    db = get_db()

    report_row = db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    if report_row is None:
        flash("Report not found.", "error")
        return redirect(url_for("doctor.dashboard"))

    notes = request.form.get("doctor_notes", "").strip()
    care_override = request.form.get("doctor_care_override", "").strip()

    db.execute(
        "UPDATE reports SET doctor_notes = ?, doctor_care_override = ?, status = 'reviewed' WHERE id = ?",
        (notes, care_override, report_id),
    )
    db.commit()

    flash("Notes saved and report marked as reviewed.", "success")
    return redirect(url_for("doctor.report", report_id=report_id))
