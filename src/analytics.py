"""Analytics helpers for DermaInsight dashboards.

Provides pre-computed analytics data for patient and doctor dashboards,
including risk distributions, progress data, and trend analysis.
"""

import json
from collections import Counter, defaultdict

from config import Config
from src.db import get_db


# ── Risk numeric mapping for chart Y-axis ──
RISK_NUM = Config.RISK_NUMERIC  # {"low": 1, "moderate": 2, "high": 3, "critical": 4}
RISK_LABELS = {v: k for k, v in RISK_NUM.items()}  # reverse lookup


def get_patient_analytics(patient_id):
    """Compute analytics for a specific patient.

    Returns dict with:
        total_reports, reviewed_count, pending_count,
        average_confidence, average_risk_numeric,
        risk_distribution (dict), progress_data (list for Chart.js),
        trend (str: 'improving', 'stable', 'worsening', or 'insufficient')
    """
    db = get_db()
    reports = db.execute(
        """SELECT id, prediction, confidence, risk_level, status, created_at
           FROM reports WHERE patient_id = ? ORDER BY created_at ASC""",
        (patient_id,),
    ).fetchall()

    total = len(reports)
    if total == 0:
        return {
            "total_reports": 0,
            "reviewed_count": 0,
            "pending_count": 0,
            "average_confidence": 0,
            "average_risk_numeric": 0,
            "average_risk_label": "low",
            "risk_distribution": {"low": 0, "moderate": 0, "high": 0, "critical": 0},
            "progress_data": [],
            "trend": "insufficient",
        }

    reviewed = sum(1 for r in reports if r["status"] == "reviewed")
    pending = total - reviewed

    confidences = [r["confidence"] for r in reports]
    avg_confidence = sum(confidences) / total

    risk_levels = [r["risk_level"] or Config.CLASS_RISK.get(r["prediction"], "low") for r in reports]
    risk_nums = [RISK_NUM.get(rl, 1) for rl in risk_levels]
    avg_risk_num = sum(risk_nums) / total

    # Risk distribution
    risk_dist = Counter(risk_levels)
    risk_distribution = {
        "low": risk_dist.get("low", 0),
        "moderate": risk_dist.get("moderate", 0),
        "high": risk_dist.get("high", 0),
        "critical": risk_dist.get("critical", 0),
    }

    # Progress data for Chart.js (chronological order)
    progress_data = []
    for r in reports:
        rl = r["risk_level"] or Config.CLASS_RISK.get(r["prediction"], "low")
        progress_data.append({
            "id": r["id"],
            "date": str(r["created_at"]),
            "prediction": r["prediction"],
            "confidence": round(r["confidence"] * 100, 1),
            "risk_level": rl,
            "risk_numeric": RISK_NUM.get(rl, 1),
        })

    # Trend analysis (compare last 3 vs first 3 or overall direction)
    trend = _compute_trend(risk_nums)

    # Friendly label for average risk
    avg_risk_rounded = round(avg_risk_num)
    avg_risk_label = RISK_LABELS.get(avg_risk_rounded, "low")

    return {
        "total_reports": total,
        "reviewed_count": reviewed,
        "pending_count": pending,
        "average_confidence": round(avg_confidence * 100, 1),
        "average_risk_numeric": round(avg_risk_num, 2),
        "average_risk_label": avg_risk_label,
        "risk_distribution": risk_distribution,
        "progress_data": progress_data,
        "trend": trend,
    }


def get_doctor_analytics():
    """Compute analytics for the doctor dashboard.

    Returns dict with:
        total_patients, total_reports, pending_reports, reviewed_reports,
        high_risk_count, risk_distribution (dict),
        reports_by_day (list for Chart.js bar chart),
        condition_distribution (dict)
    """
    db = get_db()

    total_patients = db.execute("SELECT COUNT(*) FROM users WHERE role = 'patient'").fetchone()[0]
    total_reports = db.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    pending_reports = db.execute("SELECT COUNT(*) FROM reports WHERE status = 'pending'").fetchone()[0]
    reviewed_reports = total_reports - pending_reports

    # High-risk count (high + critical)
    high_risk_count = db.execute(
        "SELECT COUNT(*) FROM reports WHERE risk_level IN ('high', 'critical')"
    ).fetchone()[0]

    # Risk distribution across all reports
    risk_rows = db.execute(
        "SELECT risk_level, COUNT(*) as cnt FROM reports GROUP BY risk_level"
    ).fetchall()
    risk_distribution = {"low": 0, "moderate": 0, "high": 0, "critical": 0}
    for row in risk_rows:
        rl = row["risk_level"] or "low"
        if rl in risk_distribution:
            risk_distribution[rl] = row["cnt"]

    # Reports by day (last 30 days) for bar chart
    reports_by_day = db.execute(
        """SELECT DATE(created_at) as day, COUNT(*) as cnt
           FROM reports
           WHERE created_at >= DATE('now', '-30 days')
           GROUP BY DATE(created_at)
           ORDER BY day ASC"""
    ).fetchall()
    reports_by_day_data = [{"date": row["day"], "count": row["cnt"]} for row in reports_by_day]

    # Condition distribution (top predictions)
    condition_rows = db.execute(
        "SELECT prediction, COUNT(*) as cnt FROM reports GROUP BY prediction ORDER BY cnt DESC"
    ).fetchall()
    condition_distribution = {row["prediction"]: row["cnt"] for row in condition_rows}

    return {
        "total_patients": total_patients,
        "total_reports": total_reports,
        "pending_reports": pending_reports,
        "reviewed_reports": reviewed_reports,
        "high_risk_count": high_risk_count,
        "risk_distribution": risk_distribution,
        "reports_by_day": reports_by_day_data,
        "condition_distribution": condition_distribution,
    }


def get_patient_history(patient_id, exclude_report_id=None, limit=5):
    """Get recent report history for a patient (for AI context).

    Returns a list of dicts with: prediction, confidence, risk_level, created_at.
    Excludes the specified report_id if provided (to avoid self-reference).
    """
    db = get_db()
    if exclude_report_id:
        rows = db.execute(
            """SELECT prediction, confidence, risk_level, created_at
               FROM reports WHERE patient_id = ? AND id != ?
               ORDER BY created_at DESC LIMIT ?""",
            (patient_id, exclude_report_id, limit),
        ).fetchall()
    else:
        rows = db.execute(
            """SELECT prediction, confidence, risk_level, created_at
               FROM reports WHERE patient_id = ?
               ORDER BY created_at DESC LIMIT ?""",
            (patient_id, limit),
        ).fetchall()

    return [
        {
            "prediction": r["prediction"],
            "confidence": round(r["confidence"] * 100, 1),
            "risk_level": r["risk_level"] or Config.CLASS_RISK.get(r["prediction"], "low"),
            "date": str(r["created_at"]),
        }
        for r in rows
    ]


def _compute_trend(risk_nums):
    """Determine trend direction from a list of numeric risk values.

    Compares the average of the last third vs the first third.
    Returns: 'improving', 'stable', 'worsening', or 'insufficient'.
    """
    if len(risk_nums) < 2:
        return "insufficient"

    n = len(risk_nums)
    split = max(1, n // 3)
    early_avg = sum(risk_nums[:split]) / split
    recent_avg = sum(risk_nums[-split:]) / split

    diff = recent_avg - early_avg
    if diff < -0.3:
        return "improving"
    elif diff > 0.3:
        return "worsening"
    return "stable"
