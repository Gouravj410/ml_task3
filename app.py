"""Application entry point for the Interactive Anomaly Detection System."""

from __future__ import annotations

import os

from flask import Flask, jsonify
from werkzeug.exceptions import RequestEntityTooLarge

from backend.data_processor import get_max_upload_bytes
from backend.routes import main_bp


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder="frontend/templates",
        static_folder="frontend/static",
    )

    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-prod")
    app.config["MAX_CONTENT_LENGTH"] = get_max_upload_bytes()

    app.register_blueprint(main_bp)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_error):
        max_mb = get_max_upload_bytes() // (1024 * 1024)
        return jsonify({"error": f"Uploaded file exceeds the {max_mb} MB limit."}), 413

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "development") != "production"
    app.run(host="0.0.0.0", port=port, debug=debug)
