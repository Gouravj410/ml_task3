"""Flask API and dashboard routes for the Interactive Anomaly Detection System."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from flask import Blueprint, current_app, jsonify, render_template, request, send_file
from werkzeug.datastructures import FileStorage

from backend.anomaly_detector import ModelParameterError, run_isolation_forest
from backend.data_processor import (
    DataValidationError,
    get_latest_results_path,
    load_dataset,
    prepare_features_for_model,
    process_uploaded_csv,
    save_latest_results,
)

main_bp = Blueprint("main", __name__)

SAMPLE_DATASETS = {
    "synthetic": {
        "filename": "sample_anomaly_data.csv",
        "label": "Synthetic Anomaly Dataset",
    },
    "wine": {
        "filename": "wine_quality_red.csv",
        "label": "Wine Quality (Red) Dataset",
    },
}


@main_bp.route("/", methods=["GET"])
def index():
    """Serve the main interactive dashboard."""
    return render_template("index.html")


@main_bp.route("/api/health", methods=["GET"])
def health():
    """Return application health status for monitoring and Render health checks."""
    return jsonify(
        {
            "status": "healthy",
            "service": "Interactive Anomaly Detection System",
            "algorithm": "IsolationForest",
        }
    ), 200


@main_bp.route("/api/upload", methods=["POST"])
def upload_csv():
    """Accept and validate a CSV upload, returning dataset metadata and preview."""
    if "file" not in request.files:
        return jsonify({"error": "No file part in request. Please attach a CSV file."}), 400

    file_storage = request.files["file"]
    try:
        metadata = process_uploaded_csv(file_storage)
    except DataValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        current_app.logger.exception("Unexpected error during CSV upload.")
        return jsonify({"error": "An unexpected error occurred while processing the CSV file."}), 500

    return jsonify(metadata.to_dict()), 200


@main_bp.route("/api/sample/<sample_key>", methods=["POST"])
def load_sample_dataset(sample_key: str):
    """Load one of the built-in example datasets for immediate demonstration."""
    if sample_key not in SAMPLE_DATASETS:
        return jsonify({"error": "Requested sample dataset does not exist."}), 404

    sample_info = SAMPLE_DATASETS[sample_key]
    data_dir = Path(current_app.root_path) / "data"
    sample_path = data_dir / sample_info["filename"]

    if not sample_path.exists():
        return jsonify({"error": "Sample dataset file is missing on the server."}), 404

    try:
        raw_bytes = sample_path.read_bytes()
        file_storage = FileStorage(
            stream=BytesIO(raw_bytes),
            filename=sample_info["filename"],
            content_type="text/csv",
        )
        metadata = process_uploaded_csv(file_storage)
    except DataValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        current_app.logger.exception("Unexpected error loading sample dataset.")
        return jsonify({"error": "Failed to load sample dataset."}), 500

    return jsonify(metadata.to_dict()), 200


@main_bp.route("/api/detect", methods=["POST"])
def detect_anomalies():
    """Run Isolation Forest on selected features with user-configured parameters."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    dataset_id = data.get("dataset_id")
    selected_features = data.get("selected_features")
    contamination = data.get("contamination", 0.05)
    n_estimators = data.get("n_estimators", 100)
    random_state = data.get("random_state", 42)

    try:
        df, meta = load_dataset(dataset_id)
        feature_df, preprocessing_notes = prepare_features_for_model(df, selected_features)
        results_payload, export_df = run_isolation_forest(
            feature_df=feature_df,
            original_df=df,
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        save_latest_results(dataset_id, export_df)
    except (DataValidationError, ModelParameterError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        current_app.logger.exception("Unexpected error during anomaly detection.")
        return jsonify({"error": "An unexpected error occurred while running Isolation Forest."}), 500

    results_payload["dataset_id"] = meta["dataset_id"]
    results_payload["filename"] = meta["filename"]
    results_payload["preprocessing_notes"] = preprocessing_notes
    return jsonify(results_payload), 200


@main_bp.route("/api/results/download", methods=["GET"])
def download_results():
    """Download the latest (or specified) processed anomaly detection results CSV."""
    dataset_id = request.args.get("dataset_id")
    try:
        result_path, download_name = get_latest_results_path(dataset_id=dataset_id)
    except DataValidationError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception:
        current_app.logger.exception("Unexpected error preparing results download.")
        return jsonify({"error": "Failed to prepare results CSV download."}), 500

    return send_file(
        result_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=download_name,
    )
