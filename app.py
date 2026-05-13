"""DermaInsight - Skin Disease Detection System.

Entry point for the application.
"""

from src import create_app


app = create_app()


if __name__ == "__main__":
    app.run(debug=app.config.get("DEBUG", False), port=5000)
