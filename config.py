import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # The app can still boot in environments where python-dotenv is not installed.
    pass

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _get_int_env(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dermainsight-dev-secret-key-change-in-prod")
    DEBUG = os.environ.get("FLASK_DEBUG", "").lower() in {"1", "true", "yes", "on"}
    DATABASE = os.path.join(BASE_DIR, "database", "dermainsight.db")
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    MODEL_PATH = os.path.join(BASE_DIR, "saved_model", "derma_model.keras")
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload

    # AI Assistant (OpenRouter API)
    OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
    OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemini-2.0-flash-001").strip() or "google/gemini-2.0-flash-001"
    OPENROUTER_TIMEOUT = _get_int_env("OPENROUTER_TIMEOUT", 20)

    # Doctor accounts should not be self-created unless this code is shared.
    DOCTOR_REGISTRATION_CODE = os.environ.get("DOCTOR_REGISTRATION_CODE", "").strip()

    # Disease class labels (HAM10000)
    CLASS_NAMES = [
        "Actinic Keratoses",
        "Basal Cell Carcinoma",
        "Benign Keratosis",
        "Dermatofibroma",
        "Melanoma",
        "Melanocytic Nevi",
        "Vascular Lesions",
    ]

    CLASS_CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

    # Short descriptions for each class
    CLASS_DESCRIPTIONS = {
        "Actinic Keratoses": "Rough, scaly patches caused by years of sun exposure. May progress to squamous cell carcinoma if untreated.",
        "Basal Cell Carcinoma": "The most common form of skin cancer. Grows slowly and rarely spreads, but requires treatment.",
        "Benign Keratosis": "Non-cancerous skin growths including seborrheic keratoses and solar lentigines. Generally harmless.",
        "Dermatofibroma": "A common benign skin nodule, usually found on the legs. Firm to touch and typically painless.",
        "Melanoma": "The most serious type of skin cancer. Early detection is critical for successful treatment.",
        "Melanocytic Nevi": "Common moles. Usually benign but should be monitored for changes in size, shape, or color.",
        "Vascular Lesions": "Lesions involving blood vessels, including angiomas and pyogenic granulomas. Most are benign.",
    }

    # Risk levels
    CLASS_RISK = {
        "Actinic Keratoses": "moderate",
        "Basal Cell Carcinoma": "high",
        "Benign Keratosis": "low",
        "Dermatofibroma": "low",
        "Melanoma": "critical",
        "Melanocytic Nevi": "low",
        "Vascular Lesions": "low",
    }

    # Numeric risk values for chart Y-axis and analytics computations
    RISK_NUMERIC = {"low": 1, "moderate": 2, "high": 3, "critical": 4}
