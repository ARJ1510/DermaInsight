"""PDF report generator for DermaInsight.

Generates professionally styled medical reports using reportlab,
including embedded images, Grad-CAM heatmaps, and trend analysis.
"""

import io
import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    Image as RLImage,
)

from config import Config


# ── Custom Colors ──
BRAND_TEAL = colors.HexColor("#00d4aa")
BRAND_DARK = colors.HexColor("#0f1923")
HEADER_BG = colors.HexColor("#1a2734")
LIGHT_BG = colors.HexColor("#f0f4f8")
MUTED_TEXT = colors.HexColor("#5a6f80")

RISK_COLORS = {
    "low": colors.HexColor("#00d4aa"),
    "moderate": colors.HexColor("#ffaa33"),
    "high": colors.HexColor("#ff6644"),
    "critical": colors.HexColor("#ff4d6a"),
}


def _build_styles():
    """Create custom paragraph styles for the PDF."""
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=BRAND_DARK,
        spaceAfter=4 * mm,
        alignment=1,
        fontName="Helvetica-Bold",
    ))

    styles.add(ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=BRAND_DARK,
        spaceBefore=6 * mm,
        spaceAfter=3 * mm,
        fontName="Helvetica-Bold",
        borderPadding=(0, 0, 2, 0),
    ))

    styles.add(ParagraphStyle(
        "SubSection",
        parent=styles["Heading3"],
        fontSize=10,
        textColor=colors.HexColor("#2a4054"),
        spaceBefore=3 * mm,
        spaceAfter=2 * mm,
        fontName="Helvetica-Bold",
    ))

    styles.add(ParagraphStyle(
        "FieldLabel",
        parent=styles["Normal"],
        fontSize=9,
        textColor=MUTED_TEXT,
        fontName="Helvetica-Bold",
        spaceAfter=1 * mm,
    ))

    styles.add(ParagraphStyle(
        "FieldValue",
        parent=styles["Normal"],
        fontSize=11,
        textColor=BRAND_DARK,
        spaceAfter=4 * mm,
        fontName="Helvetica",
        leading=15,
    ))

    styles.add(ParagraphStyle(
        "BodyText2",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#334455"),
        spaceAfter=3 * mm,
        fontName="Helvetica",
        leading=14,
    ))

    styles.add(ParagraphStyle(
        "BulletText",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#334455"),
        fontName="Helvetica",
        leading=14,
        leftIndent=12,
        spaceAfter=2 * mm,
    ))

    styles.add(ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=MUTED_TEXT,
        fontName="Helvetica-Oblique",
        alignment=1,
        spaceBefore=6 * mm,
        leading=11,
    ))

    styles.add(ParagraphStyle(
        "SubtitleCenter",
        parent=styles["Normal"],
        fontSize=9,
        textColor=MUTED_TEXT,
        alignment=1,
        spaceAfter=6 * mm,
        fontName="Helvetica",
    ))

    styles.add(ParagraphStyle(
        "TrendText",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#2a4054"),
        fontName="Helvetica",
        leading=13,
        spaceAfter=3 * mm,
    ))

    return styles


def generate_report_pdf(report_data, patient_name, ai_explanation=None,
                        image_path=None, gradcam_path=None, history=None):
    """Generate a premium PDF report and return the bytes.

    Parameters
    ----------
    report_data : dict-like (sqlite3.Row)
    patient_name : str
    ai_explanation : dict or None
    image_path : str or None — absolute path to the uploaded image
    gradcam_path : str or None — absolute path to the Grad-CAM heatmap
    history : list[dict] or None — previous reports for trend section

    Returns
    -------
    bytes
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
    )

    styles = _build_styles()
    elements = []
    page_width = A4[0] - 40 * mm  # usable width

    # ── Header with branding ──
    elements.append(Paragraph("🔬 DermaInsight", styles["ReportTitle"]))
    elements.append(Paragraph(
        "AI-Powered Skin Disease Detection &amp; Analysis Report",
        styles["SubtitleCenter"],
    ))
    elements.append(HRFlowable(
        width="100%", thickness=2, color=BRAND_TEAL,
        spaceAfter=4 * mm, spaceBefore=2 * mm,
    ))

    # ── Report Info Table ──
    report_id = report_data["id"]
    created_at = report_data["created_at"]
    if isinstance(created_at, datetime):
        created_at = created_at.strftime("%B %d, %Y at %I:%M %p")

    info_data = [
        ["Report ID", f"#{report_id}"],
        ["Patient Name", patient_name],
        ["Date", str(created_at)],
        ["Status", report_data["status"].upper()],
    ]

    info_table = Table(info_data, colWidths=[45 * mm, 120 * mm])
    info_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), MUTED_TEXT),
        ("TEXTCOLOR", (1, 0), (1, -1), BRAND_DARK),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 4 * mm))

    # ── Embedded Images Section ──
    _add_images_section(elements, styles, image_path, gradcam_path, page_width)

    # ── Prediction Section with color-coded risk banner ──
    elements.append(HRFlowable(
        width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
        spaceAfter=2 * mm, spaceBefore=2 * mm,
    ))
    elements.append(Paragraph("AI Prediction Results", styles["SectionHeader"]))

    prediction = report_data["prediction"]
    confidence = report_data["confidence"]
    confidence_pct = f"{confidence * 100:.1f}%"
    risk_level = Config.CLASS_RISK.get(prediction, "low")
    risk_color = RISK_COLORS.get(risk_level, BRAND_TEAL)
    description = Config.CLASS_DESCRIPTIONS.get(prediction, "")

    pred_data = [
        ["Predicted Condition", prediction],
        ["Confidence Score", confidence_pct],
        ["Risk Level", risk_level.upper()],
    ]
    if description:
        pred_data.append(["Description", description])

    pred_table = Table(pred_data, colWidths=[45 * mm, 120 * mm])
    pred_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), MUTED_TEXT),
        ("TEXTCOLOR", (1, 0), (1, -1), BRAND_DARK),
        ("TEXTCOLOR", (1, 2), (1, 2), risk_color),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    elements.append(pred_table)

    # ── Risk Banner ──
    risk_bg = {
        "low": colors.HexColor("#e6f9f4"),
        "moderate": colors.HexColor("#fef3e0"),
        "high": colors.HexColor("#fde8e8"),
        "critical": colors.HexColor("#fde2e8"),
    }
    banner_data = [[f"⚠ RISK LEVEL: {risk_level.upper()}"]]
    banner = Table(banner_data, colWidths=[page_width])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), risk_bg.get(risk_level, LIGHT_BG)),
        ("TEXTCOLOR", (0, 0), (-1, -1), risk_color),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
    ]))
    elements.append(Spacer(1, 3 * mm))
    elements.append(banner)

    # ── Detailed AI Analysis Section ──
    if ai_explanation:
        _add_ai_analysis_section(elements, styles, ai_explanation, risk_color)
        _add_care_section(elements, styles, ai_explanation)

    # ── Trend Analysis Section ──
    trend_text = ""
    if ai_explanation and isinstance(ai_explanation, dict):
        trend_text = ai_explanation.get("trend_analysis", "")
    if trend_text:
        elements.append(Spacer(1, 4 * mm))
        elements.append(HRFlowable(
            width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
            spaceAfter=2 * mm, spaceBefore=2 * mm,
        ))
        elements.append(Paragraph("📈 Trend Analysis", styles["SectionHeader"]))
        elements.append(Paragraph(trend_text, styles["TrendText"]))

    # ── Patient History Summary ──
    if history:
        _add_history_section(elements, styles, history)

    # ── Doctor Notes Section ──
    try:
        doctor_notes = report_data["doctor_notes"]
        doctor_care_override = report_data.get("doctor_care_override", "")
    except (KeyError, IndexError):
        doctor_notes = ""
        doctor_care_override = ""
        
    if doctor_notes or doctor_care_override:
        elements.append(Spacer(1, 4 * mm))
        elements.append(HRFlowable(
            width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
            spaceAfter=2 * mm, spaceBefore=2 * mm,
        ))
        elements.append(Paragraph("Doctor's Notes & Recommendations", styles["SectionHeader"]))
        if doctor_notes:
            elements.append(Paragraph("<b>Clinical Notes:</b>", styles["SubSection"]))
            elements.append(Paragraph(doctor_notes, styles["FieldValue"]))
        if doctor_care_override:
            elements.append(Paragraph("<b>Care & Treatment Override:</b>", styles["SubSection"]))
            elements.append(Paragraph(doctor_care_override, styles["FieldValue"]))

    # ── Disclaimer ──
    elements.append(Spacer(1, 10 * mm))
    elements.append(HRFlowable(
        width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
        spaceAfter=4 * mm,
    ))

    # Use the AI disclaimer if available, otherwise default
    if isinstance(ai_explanation, dict) and ai_explanation.get("disclaimer"):
        disclaimer_text = ai_explanation["disclaimer"]
    else:
        disclaimer_text = (
            "DISCLAIMER: This report is generated by an AI-assisted system and is NOT a medical diagnosis. "
            "The predictions are based on machine learning models trained on dermatological images and should "
            "be used for informational purposes only. Always consult a qualified dermatologist or healthcare "
            "professional for proper diagnosis and treatment."
        )
    elements.append(Paragraph(disclaimer_text, styles["Disclaimer"]))

    # ── Footer ──
    footer_text = f"Generated by DermaInsight v3.0 — {datetime.now().strftime('%B %d, %Y at %I:%M %p')}"
    elements.append(Spacer(1, 4 * mm))
    elements.append(Paragraph(footer_text, styles["Disclaimer"]))

    # Build PDF
    doc.build(elements)
    return buf.getvalue()


def _add_images_section(elements, styles, image_path, gradcam_path, page_width):
    """Add uploaded image and Grad-CAM heatmap to the PDF."""
    has_image = image_path and os.path.exists(image_path)
    has_gradcam = gradcam_path and os.path.exists(gradcam_path)

    if not has_image and not has_gradcam:
        return

    elements.append(HRFlowable(
        width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
        spaceAfter=2 * mm, spaceBefore=2 * mm,
    ))
    elements.append(Paragraph("📷 Clinical Images", styles["SectionHeader"]))

    img_width = 70 * mm
    img_height = 70 * mm

    try:
        if has_image and has_gradcam:
            # Side-by-side: original + Grad-CAM
            img_orig = RLImage(image_path, width=img_width, height=img_height, kind="proportional")
            img_gcam = RLImage(gradcam_path, width=img_width, height=img_height, kind="proportional")
            img_table = Table(
                [[img_orig, img_gcam], ["Original Image", "AI Focus Area (Grad-CAM)"]],
                colWidths=[page_width / 2, page_width / 2],
            )
            img_table.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, 1), 8),
                ("TEXTCOLOR", (0, 1), (-1, 1), MUTED_TEXT),
                ("TOPPADDING", (0, 1), (-1, 1), 4),
            ]))
            elements.append(img_table)
        elif has_image:
            img_orig = RLImage(image_path, width=img_width, height=img_height, kind="proportional")
            elements.append(img_orig)
            elements.append(Paragraph("Uploaded Image", styles["BodyText2"]))
    except Exception:
        # If image embedding fails, skip silently
        pass

    elements.append(Spacer(1, 4 * mm))


def _add_ai_analysis_section(elements, styles, ai_explanation, risk_color):
    """Add the structured AI analysis to the PDF."""
    if not isinstance(ai_explanation, dict):
        return

    elements.append(Spacer(1, 4 * mm))
    elements.append(HRFlowable(
        width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
        spaceAfter=2 * mm, spaceBefore=2 * mm,
    ))
    title = ai_explanation.get("title", "AI Skin Analysis Report")
    elements.append(Paragraph(title, styles["SectionHeader"]))

    # 1. Observation
    obs = ai_explanation.get("observation", "")
    if obs:
        elements.append(Paragraph("Observation &amp; Possible Condition", styles["SubSection"]))
        elements.append(Paragraph(obs, styles["BodyText2"]))

    # 2. Visual Indicators
    vis = ai_explanation.get("visual_indicators", {})
    if vis:
        elements.append(Paragraph("Key Visual Indicators", styles["SubSection"]))
        for label, key in [("Color", "color"), ("Texture", "texture"), ("Shape", "shape"), ("Size", "size")]:
            value = vis.get(key, "")
            if value:
                elements.append(Paragraph(f"<b>{label}:</b> {value}", styles["BulletText"]))

    # 3. Risk Assessment
    risk = ai_explanation.get("risk_level", "")
    risk_reason = ai_explanation.get("risk_reasoning", "")
    if risk or risk_reason:
        elements.append(Paragraph("Risk Assessment", styles["SubSection"]))
        if risk:
            r_color = RISK_COLORS.get(risk, MUTED_TEXT)
            elements.append(Paragraph(
                f"<b>Risk Level:</b> <font color='{r_color.hexval()}'>{risk.upper()}</font>",
                styles["BulletText"],
            ))
        if risk_reason:
            elements.append(Paragraph(risk_reason, styles["BodyText2"]))

    # 4. Recommendations
    recs = ai_explanation.get("recommendations", [])
    if recs:
        elements.append(Paragraph("General Recommendations", styles["SubSection"]))
        for i, rec in enumerate(recs, 1):
            elements.append(Paragraph(f"{i}. {rec}", styles["BulletText"]))

    # 5. Preventive Measures
    prevs = ai_explanation.get("preventive_measures", [])
    if prevs:
        elements.append(Paragraph("Preventive Measures", styles["SubSection"]))
        for i, prev in enumerate(prevs, 1):
            elements.append(Paragraph(f"{i}. {prev}", styles["BulletText"]))


def _add_history_section(elements, styles, history):
    """Add patient report history summary to the PDF."""
    if not history:
        return

    elements.append(Spacer(1, 4 * mm))
    elements.append(HRFlowable(
        width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
        spaceAfter=2 * mm, spaceBefore=2 * mm,
    ))
    elements.append(Paragraph("📋 Previous Report History", styles["SectionHeader"]))

    # Build history table
    table_data = [["Date", "Prediction", "Confidence", "Risk"]]
    for h in history[:5]:
        risk_color = RISK_COLORS.get(h.get("risk_level", "low"), MUTED_TEXT)
        table_data.append([
            h.get("date", ""),
            h.get("prediction", ""),
            f"{h.get('confidence', 0)}%",
            h.get("risk_level", "low").upper(),
        ])

    hist_table = Table(table_data, colWidths=[45 * mm, 55 * mm, 30 * mm, 30 * mm])
    hist_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), MUTED_TEXT),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#334455")),
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
    ]))
    elements.append(hist_table)


def _add_care_section(elements, styles, ai_explanation):
    """Add care recommendations to the PDF."""
    if not isinstance(ai_explanation, dict):
        return

    elements.append(Spacer(1, 4 * mm))
    elements.append(HRFlowable(
        width="100%", thickness=0.5, color=colors.HexColor("#dde3ea"),
        spaceAfter=2 * mm, spaceBefore=2 * mm,
    ))
    elements.append(Paragraph("Care &amp; Treatment Guidance", styles["SectionHeader"]))

    care_types = ai_explanation.get("care_types", [])
    if care_types:
        elements.append(Paragraph("<b>Suggested Care Types:</b>", styles["SubSection"]))
        elements.append(Paragraph(", ".join(care_types), styles["BodyText2"]))

    lifestyle_advice = ai_explanation.get("lifestyle_advice", [])
    if lifestyle_advice:
        elements.append(Paragraph("<b>Lifestyle Advice:</b>", styles["SubSection"]))
        for i, tip in enumerate(lifestyle_advice, 1):
            elements.append(Paragraph(f"{i}. {tip}", styles["BulletText"]))

    medication_guidance = ai_explanation.get("medication_guidance", "")
    if medication_guidance:
        elements.append(Paragraph("<b>Medication Guidance:</b>", styles["SubSection"]))
        elements.append(Paragraph(medication_guidance, styles["BodyText2"]))

    care_disclaimer = ai_explanation.get("care_disclaimer", "This is not medical advice. Consult a dermatologist before using any medication.")
    elements.append(Spacer(1, 2 * mm))
    elements.append(Paragraph(f"<i><b>Important:</b> {care_disclaimer}</i>", styles["BodyText2"]))
