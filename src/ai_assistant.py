import logging
import os

import requests

from config import Config

logger = logging.getLogger(__name__)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

_api_key = ""
_model_name = Config.OPENROUTER_MODEL
_timeout = Config.OPENROUTER_TIMEOUT


def init_gemini(api_key=None, model_name=None, timeout=None):
    """Initialize AI assistant settings. Returns True when the API is configured."""
    global _api_key, _model_name, _timeout

    key = (api_key or os.environ.get("OPENROUTER_API_KEY", "")).strip()
    _model_name = (model_name or os.environ.get("OPENROUTER_MODEL", Config.OPENROUTER_MODEL)).strip()
    try:
        _timeout = int(timeout or os.environ.get("OPENROUTER_TIMEOUT", Config.OPENROUTER_TIMEOUT))
    except (TypeError, ValueError):
        _timeout = Config.OPENROUTER_TIMEOUT

    if not key:
        _api_key = ""
        logger.warning("OPENROUTER_API_KEY is not set. AI assistant will use fallback mode.")
        return False

    if key.lower().startswith(("your_", "replace_", "paste_")):
        _api_key = ""
        logger.warning("OPENROUTER_API_KEY looks like a placeholder. AI assistant will use fallback mode.")
        return False

    _api_key = key
    logger.info("OpenRouter AI assistant initialized with model %s.", _model_name)
    return True


def is_gemini_configured():
    """Return whether API calls will be attempted."""
    return bool(_api_key and _model_name)


def _call_gemini(prompt, system_instruction):
    """Call OpenRouter API (OpenAI-compatible) and return text, or None on error."""
    if not is_gemini_configured():
        return None

    payload = {
        "model": _model_name,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 1200,
    }

    try:
        headers = {
            "Authorization": f"Bearer {_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://dermainsight.app",
            "X-Title": "DermaInsight",
        }
        response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=_timeout)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.Timeout:
        logger.warning("OpenRouter API timeout after %s seconds.", _timeout)
        return None
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        body = exc.response.text[:300] if exc.response is not None else ""
        logger.warning("OpenRouter API HTTP error %s: %s", status, body)
        return None
    except requests.exceptions.RequestException:
        logger.warning("OpenRouter API request failed.")
        return None
    except ValueError as exc:
        logger.warning("OpenRouter API returned invalid JSON: %s", exc)
        return None

    choices = data.get("choices", [])
    if not choices:
        logger.warning("OpenRouter API returned no choices.")
        return None

    text = choices[0].get("message", {}).get("content", "")
    return text.strip() or None


# ── New Detailed Patient System Prompt ──
PATIENT_SYSTEM_PROMPT = """You are an AI dermatology assistant in a skin disease detection system called DermaInsight.

Your role is to generate detailed, structured skin analysis reports for PATIENTS.

RULES:
1. Use clear, simple language — avoid overly technical jargon.
2. Be professional, helpful, and informative.
3. Never use fear-inducing language.
4. Never prescribe medications, specific drugs, brands, or dosages.
5. Only suggest general treatment categories (e.g. 'Moisturizers', 'Topical retinoids' as a class).
6. Always recommend consulting a dermatologist.
7. Always include a disclaimer that this is NOT a medical diagnosis.

RESPOND in this EXACT format with these section headers (one per line, using the exact labels):

OBSERVATION: [2-3 sentences describing likely condition, what it typically looks like, and its general nature — benign, concerning, etc.]

COLOR: [What color characteristics are typical for this condition]
TEXTURE: [Surface texture description — smooth, rough, scaly, etc.]
SHAPE: [Shape and elevation — flat, raised, dome-shaped, irregular borders, etc.]
SIZE: [Typical size range for this condition]

RISK_LEVEL: [LOW, MODERATE, HIGH, or CRITICAL]
RISK_REASONING: [1-2 sentences explaining the risk level based on condition type and confidence]

RECOMMENDATION_1: [First recommendation — e.g. monitor for changes]
RECOMMENDATION_2: [Second recommendation — e.g. consult dermatologist]
RECOMMENDATION_3: [Third recommendation — e.g. avoid sun exposure if relevant]

PREVENTION_1: [First preventive measure]
PREVENTION_2: [Second preventive measure]
PREVENTION_3: [Third preventive measure]

TREND_ANALYSIS: [If previous report history is provided, analyze the trend — is the condition improving, stable, or worsening? Compare with prior predictions and confidence. If no history, write 'First report — no prior data for comparison.']

CARE_TYPE_1: [General care category, e.g. Gentle Cleansers]
CARE_TYPE_2: [General care category, e.g. Broad-spectrum Sunscreen]
CARE_TYPE_3: [General care category, e.g. Ceramides]

LIFESTYLE_1: [Lifestyle tip, e.g. Avoid picking or scratching]
LIFESTYLE_2: [Lifestyle tip, e.g. Maintain hygiene]
LIFESTYLE_3: [Lifestyle tip]

MEDICATION_GUIDANCE: [A short paragraph describing the general classes of medical treatments used for this condition. NEVER name specific drugs or dosages. Always emphasize that a doctor must prescribe them.]

CARE_DISCLAIMER: This is not medical advice. Consult a dermatologist before using any medication or starting any treatment.

DISCLAIMER: [Standard medical disclaimer stating this is AI-assisted and not a diagnosis]"""


DOCTOR_SYSTEM_PROMPT = """You are an AI clinical assistant in a skin disease detection system called DermaInsight.

Your role is to provide concise clinical summaries to DOCTORS reviewing patient reports.

Rules:
1. Summarize the AI prediction with clinical context.
2. Highlight risk level and any clinical concerns.
3. Keep summaries structured, professional, and concise.
4. Use appropriate medical terminology.
5. Note confidence level and uncertainty.
6. Do not present the AI result as a confirmed diagnosis.

Respond in this exact format, one label per line:
Patient Summary: [1-2 sentence clinical summary]
Risk Flag: [CRITICAL, HIGH, MODERATE, or LOW with brief reason]
Trend: [If patient history is provided, note if condition appears improving, stable, or worsening compared to prior reports. If no history, write 'No prior data.']
Notes: [clinical considerations and recommended next steps]"""


def generate_patient_explanation(prediction, confidence, history=None):
    """Generate a detailed structured patient explanation using Gemini or fallback.

    Parameters
    ----------
    prediction : str
    confidence : float (0-1)
    history : list[dict] or None
        Previous reports: [{prediction, confidence, risk_level, date}, ...]
    """
    conf_pct = confidence * 100
    prompt = (
        f"The AI model predicted the skin condition as: {prediction}\n"
        f"Confidence score: {conf_pct:.1f}%\n\n"
    )

    # Inject patient history for context-aware analysis
    if history:
        prompt += "PREVIOUS REPORT HISTORY (most recent first):\n"
        for i, h in enumerate(history, 1):
            prompt += f"  {i}. Date: {h['date']} | Prediction: {h['prediction']} | Confidence: {h['confidence']}% | Risk: {h['risk_level']}\n"
        prompt += "\n"

    prompt += "Generate a detailed skin analysis report following the required format."

    text = _call_gemini(prompt, PATIENT_SYSTEM_PROMPT)
    if text:
        result = _parse_detailed_response(text, prediction, confidence)
    else:
        result = _fallback_detailed_explanation(prediction, confidence)

    # Add trend analysis from history if not set by AI
    if history and not result.get("trend_analysis"):
        result["trend_analysis"] = _compute_trend_text(prediction, confidence, history)
    elif not history:
        result["trend_analysis"] = "First report — no prior data for comparison."

    return result


def generate_doctor_summary(prediction, confidence, patient_name=None, history=None):
    """Generate a clinical summary for doctors using Gemini or fallback text."""
    conf_pct = confidence * 100
    prompt = (
        f"Patient: {patient_name or 'Patient'}\n"
        f"AI Prediction: {prediction}\n"
        f"Confidence: {conf_pct:.1f}%\n\n"
    )

    if history:
        prompt += "PATIENT REPORT HISTORY (most recent first):\n"
        for i, h in enumerate(history, 1):
            prompt += f"  {i}. Date: {h['date']} | Prediction: {h['prediction']} | Confidence: {h['confidence']}% | Risk: {h['risk_level']}\n"
        prompt += "\n"

    prompt += "Generate a clinical summary for the reviewing doctor."

    text = _call_gemini(prompt, DOCTOR_SYSTEM_PROMPT)
    if text:
        result = _parse_doctor_response(text, prediction, confidence, patient_name)
    else:
        result = _fallback_doctor_summary(prediction, confidence, patient_name)

    # Add trend text
    if history:
        result["trend"] = result.get("trend") or _compute_trend_text(prediction, confidence, history)
    else:
        result["trend"] = "No prior data."

    return result


# ── Detailed Response Parsing ──

def _parse_detailed_response(text, prediction, confidence):
    """Parse the structured Gemini response into the new detailed format."""
    info = _disease_info(prediction)
    result = {
        "title": "AI Skin Analysis Report",
        "observation": info["observation"],
        "visual_indicators": {
            "color": info["color"],
            "texture": info["texture"],
            "shape": info["shape"],
            "size": info["size"],
        },
        "risk_level": _risk_for_prediction(prediction),
        "risk_reasoning": f"Based on AI prediction with {confidence * 100:.1f}% confidence.",
        "recommendations": list(info["recommendations"]),
        "preventive_measures": list(info["preventive_measures"]),
        "care_types": [],
        "lifestyle_advice": [],
        "medication_guidance": info.get("medication_guidance", "A dermatologist can evaluate if prescription therapies are appropriate for your specific condition."),
        "care_disclaimer": "This is not medical advice. Consult a dermatologist before using any medication or starting any treatment.",
        "disclaimer": "This is an AI-assisted analysis and is NOT a medical diagnosis. Always consult a qualified dermatologist.",
    }

    for line in text.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        label, value = line.split(":", 1)
        label = label.strip().upper()
        value = value.strip()
        if not value:
            continue

        if label == "OBSERVATION":
            result["observation"] = value
        elif label == "COLOR":
            result["visual_indicators"]["color"] = value
        elif label == "TEXTURE":
            result["visual_indicators"]["texture"] = value
        elif label == "SHAPE":
            result["visual_indicators"]["shape"] = value
        elif label == "SIZE":
            result["visual_indicators"]["size"] = value
        elif label == "RISK_LEVEL":
            result["risk_level"] = _normalize_risk(value)
        elif label == "RISK_REASONING":
            result["risk_reasoning"] = value
        elif label.startswith("RECOMMENDATION"):
            result["recommendations"].append(value)
        elif label.startswith("PREVENTION"):
            result["preventive_measures"].append(value)
        elif label.startswith("CARE_TYPE"):
            result["care_types"].append(value)
        elif label.startswith("LIFESTYLE"):
            result["lifestyle_advice"].append(value)
        elif label == "MEDICATION_GUIDANCE":
            result["medication_guidance"] = value
        elif label == "CARE_DISCLAIMER":
            result["care_disclaimer"] = value
        elif label == "TREND_ANALYSIS":
            result["trend_analysis"] = value
        elif label == "DISCLAIMER":
            result["disclaimer"] = value

    # Deduplicate lists (AI may duplicate fallback entries)
    result["recommendations"] = _dedupe_list(result["recommendations"])
    result["preventive_measures"] = _dedupe_list(result["preventive_measures"])
    result["care_types"] = _dedupe_list(result["care_types"])
    result["lifestyle_advice"] = _dedupe_list(result["lifestyle_advice"])

    if not result["care_types"]:
        result["care_types"] = list(info.get("care_types", []))
    if not result["lifestyle_advice"]:
        result["lifestyle_advice"] = list(info.get("lifestyle_advice", []))

    return result


def _dedupe_list(items):
    """Remove duplicate entries while preserving order."""
    seen = set()
    out = []
    for item in items:
        key = item.strip().lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _parse_doctor_response(text, prediction, confidence, patient_name):
    """Parse the structured Gemini response for doctors."""
    risk = _risk_for_prediction(prediction)
    result = {
        "patient_summary": f"{patient_name or 'Patient'} - AI: {prediction} ({confidence * 100:.1f}%)",
        "risk_flag": risk.upper(),
        "notes": "Verify clinically and correlate with history, lesion evolution, and dermoscopic findings.",
    }

    for line in text.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        label, value = line.split(":", 1)
        label = label.strip().lower()
        value = value.strip()

        if label == "patient summary":
            result["patient_summary"] = value
        elif label == "risk flag":
            result["risk_flag"] = value
        elif label == "trend":
            result["trend"] = value
        elif label == "notes":
            result["notes"] = value

    return result


# ── Detailed Disease Information ──
# Rich fallback content for each condition when Gemini API is unavailable

DETAILED_DISEASE_INFO = {
    "Actinic Keratoses": {
        "full_name": "Actinic Keratoses",
        "risk": "moderate",
        "observation": (
            "The AI analysis suggests actinic keratoses, which are rough, scaly patches that develop "
            "from years of cumulative sun exposure. These lesions are considered precancerous as they "
            "may progress to squamous cell carcinoma if left untreated. Early detection allows for "
            "effective management."
        ),
        "color": "Typically skin-colored, pink, red, or tan. May have a brownish tint. The color can vary and sometimes appears as a discolored rough patch.",
        "texture": "Rough, dry, and scaly surface. Often feels like sandpaper when touched. The scale may be thick and adherent.",
        "shape": "Usually flat or slightly raised with irregular, poorly defined borders. Can appear as a single lesion or in clusters.",
        "size": "Typically ranges from 2mm to 2cm in diameter, though sizes can vary. Multiple lesions may merge into larger areas.",
        "recommendations": [
            "Schedule an appointment with a dermatologist for clinical evaluation and possible biopsy.",
            "Apply broad-spectrum sunscreen (SPF 30+) daily, even on cloudy days.",
            "Monitor the lesion for any changes in size, color, shape, or texture.",
        ],
        "preventive_measures": [
            "Limit direct sun exposure, especially between 10 AM and 4 PM when UV rays are strongest.",
            "Wear protective clothing, wide-brimmed hats, and UV-blocking sunglasses when outdoors.",
            "Perform regular self-skin checks monthly to identify new or changing lesions early.",
        ],
        "care_types": ["Sunscreen SPF 50+", "Emollients", "Protective Clothing"],
        "lifestyle_advice": ["Avoid sun during peak hours", "Wear wide-brimmed hats", "Use UV-blocking sunglasses"],
        "medication_guidance": "If clinical evaluation confirms actinic keratoses, a dermatologist may prescribe topical therapies (such as specific creams or gels designed to treat precancerous cells) or perform in-office procedures like cryotherapy or photodynamic therapy.",
    },
    "Basal Cell Carcinoma": {
        "full_name": "Basal Cell Carcinoma",
        "risk": "high",
        "observation": (
            "The AI analysis suggests basal cell carcinoma (BCC), the most common form of skin cancer. "
            "While BCC rarely spreads to other parts of the body, it can cause significant local tissue "
            "damage if left untreated. It typically grows slowly and is highly treatable when caught early. "
            "Prompt dermatological evaluation is recommended."
        ),
        "color": "Often appears pearly, waxy, or translucent. May be pink, flesh-colored, or have visible blood vessels. Can sometimes have brown or black pigmentation.",
        "texture": "Smooth or waxy surface with a pearly or shiny appearance. May develop a central depression or ulceration (rodent ulcer). Bleeds easily when traumatized.",
        "shape": "Typically dome-shaped, nodular, or slightly raised with rolled borders. Can appear as a flat, scar-like lesion (morpheaform type).",
        "size": "Usually starts small (a few millimeters) and slowly grows over months to years. Can reach several centimeters if untreated.",
        "recommendations": [
            "Seek prompt evaluation by a dermatologist — early treatment of BCC is highly effective.",
            "Do not attempt to remove or treat the lesion at home.",
            "Document the lesion with photos to track any changes before your appointment.",
        ],
        "preventive_measures": [
            "Apply broad-spectrum SPF 50+ sunscreen daily and reapply every 2 hours during sun exposure.",
            "Avoid tanning beds and excessive sun exposure, which are primary risk factors for BCC.",
            "Schedule annual full-body skin examinations with a dermatologist, especially if you have fair skin.",
        ],
        "care_types": ["Gentle Cleansers", "Broad-spectrum Sunscreen", "Non-irritating Moisturizers"],
        "lifestyle_advice": ["Avoid all tanning beds", "Protect area from trauma", "Keep lesion clean and covered if bleeding"],
        "medication_guidance": "Treatment for basal cell carcinoma typically involves minor surgical procedures, but for certain superficial types, a doctor may recommend specific topical therapies. Only a dermatologist can determine the appropriate medical intervention.",
    },
    "Benign Keratosis": {
        "full_name": "Benign Keratosis (Seborrheic Keratosis)",
        "risk": "low",
        "observation": (
            "The AI analysis suggests a benign keratosis, most likely seborrheic keratosis. These are "
            "extremely common, non-cancerous skin growths that typically appear in middle-aged and older "
            "adults. They are harmless and do not require treatment unless they become irritated or are "
            "of cosmetic concern."
        ),
        "color": "Ranges from light tan to dark brown or black. Color is usually uniform within the lesion but can be variegated.",
        "texture": "Characteristically waxy, stuck-on appearance. Surface may be rough, verrucous (wart-like), or have a crumbly texture with visible keratin plugs.",
        "shape": "Well-defined, round or oval shape with a sharp border. Appears stuck-on to the skin surface. Usually slightly raised or pedunculated.",
        "size": "Ranges from a few millimeters to several centimeters. They may grow slowly over time.",
        "recommendations": [
            "No treatment is usually necessary as these are benign growths.",
            "Consult a dermatologist if the lesion changes rapidly, bleeds, or becomes irritated.",
            "If cosmetically bothersome, discuss removal options (cryotherapy, curettage) with your doctor.",
        ],
        "preventive_measures": [
            "There is no known prevention for seborrheic keratoses as they are age-related growths.",
            "Maintain good general skin care with regular moisturizing.",
            "Keep track of all skin growths and note any sudden changes for your next dermatology visit.",
        ],
        "care_types": ["Moisturizers", "Mild Exfoliants", "Gentle Soaps"],
        "lifestyle_advice": ["Do not pick or scratch the lesions", "Keep skin well-hydrated", "Avoid abrasive scrubs on the area"],
        "medication_guidance": "Seborrheic keratoses generally do not require medication. If they become irritated, a doctor might suggest a mild topical anti-inflammatory. Removal is usually done via physical methods like cryotherapy.",
    },
    "Dermatofibroma": {
        "full_name": "Dermatofibroma",
        "risk": "low",
        "observation": (
            "The AI analysis suggests a dermatofibroma, a common benign fibrous skin nodule. These are "
            "harmless growths that commonly appear on the legs, often following a minor injury like an "
            "insect bite or small wound. They are typically slow-growing, painless, and do not require "
            "treatment."
        ),
        "color": "Usually brownish, pinkish-brown, or reddish-brown. May be darker than surrounding skin. The center may be lighter than the periphery.",
        "texture": "Firm and slightly raised. Feels like a hard lump under the skin. Characteristically dimples inward when pinched (dimple sign).",
        "shape": "Round to oval, dome-shaped nodule with well-defined borders. The dimple sign (inward retraction when pinched) is a hallmark feature.",
        "size": "Typically small, ranging from 5mm to 10mm in diameter. Rarely exceeds 2cm.",
        "recommendations": [
            "Generally no treatment is required as dermatofibromas are benign.",
            "See a dermatologist if the nodule grows rapidly, changes color, or becomes painful.",
            "Surgical excision is an option if the lesion is bothersome or in an area prone to irritation.",
        ],
        "preventive_measures": [
            "Protect the skin from insect bites using repellent, as minor trauma may trigger these growths.",
            "Avoid scratching or picking at small wounds or insect bites to minimize scarring and tissue reaction.",
            "Maintain good skin hygiene and moisturize regularly.",
        ],
        "care_types": ["Hydrating Lotions", "Scar Prevention Creams", "Gentle Cleansers"],
        "lifestyle_advice": ["Avoid tight clothing over the area", "Do not attempt to pop or squeeze", "Protect from further minor trauma"],
        "medication_guidance": "Medications are rarely used for dermatofibromas since they are benign tissue growths. If they cause symptoms, a doctor might offer localized treatment options or surgical removal.",
    },
    "Melanoma": {
        "full_name": "Melanoma",
        "risk": "critical",
        "observation": (
            "The AI analysis suggests melanoma, the most serious and potentially life-threatening form of "
            "skin cancer. Melanoma develops from melanocytes (pigment-producing cells) and can spread to "
            "other parts of the body if not detected and treated early. URGENT dermatological evaluation "
            "is strongly recommended. Early-stage melanoma has excellent survival rates when treated promptly."
        ),
        "color": "Often multicolored — may include shades of brown, black, red, white, or blue within the same lesion. Color asymmetry is a key warning sign (ABCDE rule).",
        "texture": "Surface may be smooth, raised, ulcerated, or crusted. Advanced melanomas may bleed or develop an irregular surface texture.",
        "shape": "Typically asymmetrical with irregular, notched, or scalloped borders. Differs from the even, round shape of common moles (ABCDE: Asymmetry, Border irregularity).",
        "size": "Usually larger than 6mm (pencil eraser size) at diagnosis, though melanomas can be smaller. Any growing mole warrants attention (ABCDE: Diameter, Evolution).",
        "recommendations": [
            "URGENT: Schedule an appointment with a dermatologist as soon as possible for professional evaluation.",
            "Do not delay — early detection of melanoma significantly improves treatment outcomes and survival.",
            "Photograph the lesion from multiple angles and note any recent changes to share with your doctor.",
        ],
        "preventive_measures": [
            "Perform monthly self-examinations of your entire skin surface, using the ABCDE rule to spot warning signs.",
            "Use broad-spectrum SPF 50+ sunscreen daily, wear protective clothing, and avoid tanning beds entirely.",
            "If you have many moles, a family history of melanoma, or fair skin, schedule annual dermatologist checkups.",
        ],
        "care_types": ["High-SPF Sunscreen", "Protective Clothing", "Gentle Skincare"],
        "lifestyle_advice": ["Avoid all deliberate UV exposure", "Do not cover the lesion if seeking medical evaluation soon", "Document changes carefully"],
        "medication_guidance": "Melanoma requires prompt medical evaluation and usually surgical intervention. Based on the stage, oncologists may also utilize advanced systemic therapies, immunotherapies, or targeted treatments.",
    },
    "Melanocytic Nevi": {
        "full_name": "Melanocytic Nevi (Common Moles)",
        "risk": "low",
        "observation": (
            "The AI analysis suggests melanocytic nevi, commonly known as moles. These are very common "
            "benign growths of melanocytes (pigment cells) and most people have 10-40 moles on their body. "
            "While the vast majority of moles are harmless, it is important to monitor them for changes "
            "using the ABCDE criteria."
        ),
        "color": "Usually uniform in color — tan, brown, or dark brown. Consistent coloring throughout the lesion is typical of benign moles.",
        "texture": "Smooth and even surface. May be flat or slightly raised (dome-shaped). Consistent texture without rough patches or ulceration.",
        "shape": "Symmetrical, round or oval shape with smooth, well-defined borders. Uniformity in shape is a reassuring sign.",
        "size": "Typically smaller than 6mm (pencil eraser size). Moles present since childhood may be slightly larger.",
        "recommendations": [
            "Monitor regularly using the ABCDE rule: Asymmetry, Border irregularity, Color variation, Diameter >6mm, Evolution.",
            "Consult a dermatologist if you notice any sudden changes in size, shape, color, or if the mole starts itching or bleeding.",
            "No treatment is needed for stable, unchanged moles.",
        ],
        "preventive_measures": [
            "Protect moles from excessive UV exposure by applying sunscreen and wearing protective clothing.",
            "Perform monthly self-skin exams, paying attention to new moles or changes in existing ones.",
            "Take baseline photographs of moles for comparison over time, which makes spotting changes easier.",
        ],
        "care_types": ["Daily Sunscreen", "Nourishing Lotions", "Mild Cleansers"],
        "lifestyle_advice": ["Practice monthly skin self-exams", "Avoid excessive sun exposure", "Note any changes in mole symmetry or border"],
        "medication_guidance": "Benign moles do not require medical treatment. If a mole becomes atypical, a dermatologist will typically perform a biopsy or surgical excision rather than prescribing medication.",
    },
    "Vascular Lesions": {
        "full_name": "Vascular Lesions",
        "risk": "low",
        "observation": (
            "The AI analysis suggests a vascular lesion, which involves abnormalities of blood vessels in "
            "the skin. This category includes conditions like cherry angiomas, pyogenic granulomas, and "
            "hemangiomas. Most vascular lesions are benign and primarily a cosmetic concern, though some "
            "types may require evaluation if they change or bleed frequently."
        ),
        "color": "Characteristically red, purple, or blue due to blood vessel involvement. Color may blanch (fade) when pressed and return when released.",
        "texture": "Smooth, soft, or slightly raised surface. Cherry angiomas are dome-shaped; pyogenic granulomas may be raw or moist-appearing.",
        "shape": "Varies by type — cherry angiomas are round and dome-shaped, while other vascular lesions may be flat (port-wine stains) or lobulated.",
        "size": "Cherry angiomas are typically 1-5mm. Other types can range from a few millimeters to several centimeters.",
        "recommendations": [
            "Most vascular lesions are harmless and do not require treatment.",
            "See a dermatologist if the lesion bleeds frequently, grows rapidly, or changes appearance.",
            "Cosmetic removal options include laser therapy, electrocautery, or cryotherapy if desired.",
        ],
        "preventive_measures": [
            "There is no known prevention for most vascular lesions, as they are often related to aging or genetics.",
            "Protect the skin from trauma to reduce the chance of bleeding from existing lesions.",
            "Maintain a healthy lifestyle with adequate hydration and balanced nutrition for overall skin health.",
        ],
        "care_types": ["Gentle Cleansers", "Barrier Creams", "Sun Protection"],
        "lifestyle_advice": ["Avoid scratching the lesion", "Protect from friction (e.g. from clothing or shaving)", "Apply gentle pressure if minor bleeding occurs"],
        "medication_guidance": "Most vascular lesions are treated with laser therapies or electrocautery if they require removal. Topical medications are generally not effective, though a doctor can provide options based on the specific type of vascular growth.",
    },
}

CODE_TO_CLASS = dict(zip(Config.CLASS_CODES, Config.CLASS_NAMES))


def _disease_info(prediction):
    """Get detailed disease info, handling both class names and codes."""
    normalized = CODE_TO_CLASS.get(prediction, prediction)
    return DETAILED_DISEASE_INFO.get(
        normalized,
        {
            "full_name": normalized,
            "risk": "low",
            "observation": "AI analysis complete. The condition has been assessed. Please consult a dermatologist for a professional evaluation and proper diagnosis.",
            "color": "Varies depending on the specific condition.",
            "texture": "Varies depending on the specific condition.",
            "shape": "Varies depending on the specific condition.",
            "size": "Varies depending on the specific condition.",
            "recommendations": [
                "Schedule an appointment with a qualified dermatologist.",
                "Monitor the area for any changes in appearance.",
                "Protect the area from excessive sun exposure.",
            ],
            "preventive_measures": [
                "Practice regular sun protection with broad-spectrum sunscreen.",
                "Perform monthly self-skin examinations.",
                "Maintain a healthy skincare routine.",
            ],
            "care_types": ["Gentle Cleansers", "Moisturizers", "Sunscreen"],
            "lifestyle_advice": ["Avoid known skin irritants", "Keep the area clean and dry", "Do not pick or scratch at the condition"],
            "medication_guidance": "A dermatologist can properly evaluate your skin and determine if any over-the-counter or prescription treatments are appropriate for your specific condition.",
        },
    )


def _risk_for_prediction(prediction):
    return _disease_info(prediction).get("risk", "low")


def _normalize_risk(value):
    value = value.lower()
    if "critical" in value:
        return "critical"
    if "high" in value:
        return "high"
    if "moderate" in value:
        return "moderate"
    return "low"


def _fallback_detailed_explanation(prediction, confidence):
    """Generate a detailed structured explanation using local disease data."""
    info = _disease_info(prediction)
    risk = info.get("risk", "low")

    # Build risk reasoning based on confidence level
    conf_pct = confidence * 100
    if conf_pct >= 80:
        risk_reasoning = f"The AI model shows {conf_pct:.1f}% confidence in this prediction. While high confidence suggests a strong pattern match, only a clinical evaluation can confirm the diagnosis."
    elif conf_pct >= 50:
        risk_reasoning = f"The AI model shows {conf_pct:.1f}% confidence. This moderate confidence means the prediction should be interpreted with caution and verified by a professional."
    else:
        risk_reasoning = f"The AI model shows only {conf_pct:.1f}% confidence. This low confidence means the result is uncertain and a professional evaluation is strongly recommended."

    return {
        "title": "AI Skin Analysis Report",
        "observation": info.get("observation", ""),
        "visual_indicators": {
            "color": info.get("color", ""),
            "texture": info.get("texture", ""),
            "shape": info.get("shape", ""),
            "size": info.get("size", ""),
        },
        "risk_level": risk,
        "risk_reasoning": risk_reasoning,
        "recommendations": list(info.get("recommendations", [])),
        "preventive_measures": list(info.get("preventive_measures", [])),
        "care_types": list(info.get("care_types", [])),
        "lifestyle_advice": list(info.get("lifestyle_advice", [])),
        "medication_guidance": info.get("medication_guidance", ""),
        "care_disclaimer": "This is not medical advice. Consult a dermatologist before using any medication or starting any treatment.",
        "disclaimer": (
            "This report is generated by an AI-assisted system and is NOT a medical diagnosis. "
            "The analysis is based on pattern recognition in dermatological images and should be "
            "used for informational purposes only. Always consult a qualified dermatologist or "
            "healthcare professional for proper diagnosis and treatment."
        ),
    }

def generate_care_recommendations(prediction, confidence, risk_level):
    """Generate independent care recommendations for a prediction using fallback info."""
    info = _disease_info(prediction)
    return {
        "care_types": list(info.get("care_types", ["Gentle Cleansers", "Moisturizers", "Sunscreen"])),
        "lifestyle_advice": list(info.get("lifestyle_advice", ["Avoid known skin irritants", "Keep the area clean and dry", "Do not pick or scratch at the condition"])),
        "medication_guidance": info.get("medication_guidance", "A dermatologist can properly evaluate your skin and determine if any over-the-counter or prescription treatments are appropriate for your specific condition."),
        "care_disclaimer": "This is not medical advice. Consult a dermatologist before using any medication or starting any treatment."
    }



def _fallback_doctor_summary(prediction, confidence, patient_name=None):
    info = _disease_info(prediction)
    return {
        "patient_summary": f"{patient_name or 'Patient'} - AI: {info['full_name']} ({confidence * 100:.1f}%)",
        "risk_flag": info.get("risk", "low").upper(),
        "notes": "AI API unavailable. Verify clinically and correlate with patient history and lesion features.",
    }


def _compute_trend_text(current_prediction, current_confidence, history):
    
    if not history:
        return "First report — no prior data for comparison."

    from config import Config
    risk_num = Config.RISK_NUMERIC

    current_risk = Config.CLASS_RISK.get(current_prediction, "low")
    current_risk_val = risk_num.get(current_risk, 1)
    current_conf_pct = current_confidence * 100

    prev = history[0]  # most recent previous report
    prev_risk_val = risk_num.get(prev["risk_level"], 1)
    prev_conf = prev["confidence"]  # already in percent

    parts = []

    # Risk comparison
    if current_risk_val < prev_risk_val:
        parts.append(f"Risk level has IMPROVED from {prev['risk_level'].upper()} to {current_risk.upper()}")
    elif current_risk_val > prev_risk_val:
        parts.append(f"Risk level has INCREASED from {prev['risk_level'].upper()} to {current_risk.upper()}")
    else:
        parts.append(f"Risk level remains {current_risk.upper()}")

    # Prediction comparison
    if current_prediction != prev["prediction"]:
        parts.append(f"Prediction changed from {prev['prediction']} to {current_prediction}")
    else:
        parts.append(f"Condition appears stable ({current_prediction})")

    # Confidence comparison
    conf_diff = current_conf_pct - prev_conf
    if abs(conf_diff) > 5:
        direction = "increased" if conf_diff > 0 else "decreased"
        parts.append(f"Confidence {direction} by {abs(conf_diff):.1f}%")

    # Overall trend summary
    if len(history) >= 2:
        risk_values = [risk_num.get(h["risk_level"], 1) for h in history]
        avg_prev = sum(risk_values) / len(risk_values)
        if current_risk_val < avg_prev - 0.3:
            parts.append("Overall trend: IMPROVING compared to previous reports")
        elif current_risk_val > avg_prev + 0.3:
            parts.append("Overall trend: WORSENING compared to previous reports")
        else:
            parts.append("Overall trend: STABLE compared to previous reports")

    return ". ".join(parts) + "."

