"""Database initialization and helpers for DermaInsight."""

import sqlite3

from flask import g, current_app

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('patient', 'doctor')),
    full_name TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    all_predictions TEXT NOT NULL,
    doctor_notes TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'reviewed')),
    gradcam_path TEXT DEFAULT '',
    risk_level TEXT DEFAULT 'low',
    ai_report_json TEXT DEFAULT '',
    care_advice TEXT DEFAULT '',
    medication_guidance TEXT DEFAULT '',
    doctor_care_override TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES users(id)
);
"""

# Columns to migrate for existing databases (column_name, sql_type, default)
_MIGRATION_COLUMNS = [
    ("gradcam_path", "TEXT", "''"),
    ("risk_level", "TEXT", "'low'"),
    ("ai_report_json", "TEXT", "''"),
    ("care_advice", "TEXT", "''"),
    ("medication_guidance", "TEXT", "''"),
    ("doctor_care_override", "TEXT", "''"),
]


def get_db():
    """Get the database connection for the current request context."""
    if "db" not in g:
        g.db = sqlite3.connect(
            current_app.config["DATABASE"],
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(e=None):
    """Close the database connection at the end of the request."""
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Initialize the database tables and run idempotent migrations."""
    db = get_db()
    db.executescript(SCHEMA_SQL)
    db.commit()

    # Idempotent column migrations for existing databases
    for col_name, col_type, col_default in _MIGRATION_COLUMNS:
        try:
            db.execute(f"SELECT {col_name} FROM reports LIMIT 1")
        except Exception:
            try:
                db.execute(
                    f"ALTER TABLE reports ADD COLUMN {col_name} {col_type} DEFAULT {col_default}"
                )
                db.commit()
            except Exception:
                pass  # Column already exists or table doesn't exist yet

    # Backfill risk_level for existing reports that have it empty
    _backfill_risk_levels(db)


def _backfill_risk_levels(db):
    """Set risk_level on existing reports where it is missing, based on prediction."""
    from config import Config

    try:
        rows = db.execute(
            "SELECT id, prediction FROM reports WHERE risk_level IS NULL OR risk_level = '' OR risk_level = 'low'"
        ).fetchall()
        for row in rows:
            risk = Config.CLASS_RISK.get(row["prediction"], "low")
            db.execute("UPDATE reports SET risk_level = ? WHERE id = ?", (risk, row["id"]))
        if rows:
            db.commit()
    except Exception:
        pass  # Non-critical — will be set properly on next insert


def init_app(app):
    """Register database hooks with the Flask app."""
    app.teardown_appcontext(close_db)

    with app.app_context():
        init_db()
