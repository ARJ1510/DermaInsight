# DermaInsight 🔬

AI-powered skin disease detection and diagnostic reporting system built with Flask and TensorFlow.

## Features

- **AI Skin Analysis** — Upload skin lesion images for automated classification using a deep learning model trained on the HAM10000 dataset
- **7-Class Diagnosis** — Detects Actinic Keratoses, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanoma, Melanocytic Nevi, and Vascular Lesions
- **Grad-CAM Visualization** — Interpretable heatmaps highlighting the regions the AI focused on
- **AI-Generated Reports** — Structured dermatological reports powered by OpenRouter (Gemini)
- **PDF Export** — Professional downloadable PDF reports for clinical use
- **Doctor Dashboard** — Role-based access with patient tracking, analytics, and trend analysis
- **Patient Portal** — Upload images, view results, compare past scans, and track history

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Flask, Flask-Login |
| ML Model | TensorFlow / Keras (MobileNetV2) |
| AI Reports | OpenRouter API (Gemini 2.0 Flash) |
| Database | SQLite |
| Frontend | Jinja2 templates, vanilla CSS & JS, Chart.js |
| PDF | ReportLab |

## Project Structure

```
DermaInsight/
├── app.py                  # Entry point
├── config.py               # Configuration & disease class metadata
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── src/
│   ├── __init__.py         # Flask app factory
│   ├── auth.py             # Authentication (login/register)
│   ├── patient.py          # Patient routes (upload, reports)
│   ├── doctor.py           # Doctor dashboard & analytics
│   ├── ml_model.py         # TensorFlow model loading & prediction
│   ├── ai_assistant.py     # OpenRouter API integration
│   ├── pdf_generator.py    # PDF report generation
│   ├── db.py               # SQLite database helpers
│   ├── analytics.py        # Analytics computations
│   └── utils.py            # Shared utilities
├── templates/              # Jinja2 HTML templates
│   ├── base.html
│   ├── auth/               # Login & registration pages
│   ├── patient/            # Patient dashboard, upload, reports
│   └── doctor/             # Doctor dashboard & patient details
├── static/
│   ├── css/                # Stylesheets (variables, components)
│   └── js/                 # Client-side scripts (charts, main)
├── models/
│   └── train_model_csv.py  # Model training script
├── saved_model/            # Trained model weights (not in repo)
├── database/               # SQLite DB (not in repo)
├── uploads/                # User-uploaded images (not in repo)
└── data/                   # HAM10000 dataset files
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/DermaInsight.git
   cd DermaInsight
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate    # Linux/macOS
   venv\Scripts\activate       # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenRouter API key
   ```

5. **Obtain the trained model**
   - Place `derma_model.keras` in the `saved_model/` directory
   - To train from scratch, download the [HAM10000 dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) and run:
     ```bash
     python models/train_model_csv.py
     ```

6. **Run the application**
   ```bash
   python app.py
   ```
   The app will be available at `http://localhost:5000`

### Doctor Account Setup

Doctors must register with a special registration code. Set the `DOCTOR_REGISTRATION_CODE` in your `.env` file and share it only with authorized doctors.

## Dataset

This project uses the **HAM10000** ("Human Against Machine with 10000 training images") dataset for skin lesion classification. The dataset contains 10,015 dermatoscopic images across 7 diagnostic categories.

> **Citation:** Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci. Data* 5, 180161 (2018).

## License

This project is for academic and educational purposes.

---

> ⚠️ **Disclaimer**: DermaInsight is a research/educational tool and is **not** a substitute for professional medical diagnosis. Always consult a qualified dermatologist for clinical decisions.
