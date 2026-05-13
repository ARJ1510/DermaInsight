"""DermaInsight application factory."""

import os

from flask import Flask
from flask_login import LoginManager

from config import Config


login_manager = LoginManager()


class User:
    """Simple user class for Flask-Login."""

    def __init__(self, id, username, email, role, full_name):
        self.id = id
        self.username = username
        self.email = email
        self.role = role
        self.full_name = full_name

    @property
    def is_authenticated(self):
        return True

    @property
    def is_active(self):
        return True

    @property
    def is_anonymous(self):
        return False

    def get_id(self):
        return str(self.id)


def create_app():
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates"),
        static_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "static"),
    )
    app.config.from_object(Config)

    # Ensure required directories exist
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(os.path.dirname(app.config["DATABASE"]), exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_model"), exist_ok=True)

    # Initialize Flask-Login
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please log in to access this page."
    login_manager.login_message_category = "info"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        from src.db import get_db

        db = get_db()
        user_row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if user_row:
            return User(
                id=user_row["id"],
                username=user_row["username"],
                email=user_row["email"],
                role=user_row["role"],
                full_name=user_row["full_name"],
            )
        return None

    # Initialize database
    from src.db import init_app

    init_app(app)

    # Load ML model
    from src.ml_model import init_model

    init_model(app)

    # Initialize AI assistant (OpenRouter)
    from src.ai_assistant import init_gemini

    init_gemini(
        api_key=app.config.get("OPENROUTER_API_KEY"),
        model_name=app.config.get("OPENROUTER_MODEL"),
        timeout=app.config.get("OPENROUTER_TIMEOUT"),
    )

    # Register blueprints
    from src.auth import auth_bp
    from src.patient import patient_bp
    from src.doctor import doctor_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(patient_bp)
    app.register_blueprint(doctor_bp)

    # Root redirect
    @app.route("/")
    def index():
        from flask import redirect, url_for
        from flask_login import current_user

        if current_user.is_authenticated:
            if current_user.role == "doctor":
                return redirect(url_for("doctor.dashboard"))
            return redirect(url_for("patient.dashboard"))
        return redirect(url_for("auth.login"))

    return app
