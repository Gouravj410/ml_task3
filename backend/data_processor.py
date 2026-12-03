"""CSV upload validation, dataset profiling, preprocessing, and ephemeral storage."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"csv"}
DEFAULT_MAX_UPLOAD_MB = 10
DEFAULT_TTL_SECONDS = 3600
UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class DataValidationError(ValueError):
    """Raised when an uploaded file or dataset fails validation."""


@dataclass
class DatasetMetadata:
    """Metadata describing an uploaded dataset."""

    dataset_id: str
    filename: str
    rows: int
    columns: int
    numerical_columns: list[str]
    categorical_columns: list[str]
    missing_counts: dict[str, int]
    infinite_counts: dict[str, int]
    preview: list[dict[str, Any]]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "filename": self.filename,
            "rows": self.rows,
            "columns": self.columns,
            "numerical_columns": self.numerical_columns,
            "categorical_columns": self.categorical_columns,
            "missing_counts": self.missing_counts,
            "infinite_counts": self.infinite_counts,
            "preview": self.preview,
            "created_at": self.created_at,
        }


def get_storage_dir() -> Path:
    """Return a safe, ephemeral directory for temporary dataset storage."""
    base_dir = Path(os.environ.get("UPLOAD_TEMP_DIR") or tempfile.gettempdir()) / "iad_datasets"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def get_max_upload_bytes() -> int:
    """Return configured max upload size in bytes."""
    mb = int(os.environ.get("MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
    return mb * 1024 * 1024


def cleanup_expired_datasets(ttl_seconds: int = DEFAULT_TTL_SECONDS) -> int:
    """Remove temporary dataset files older than ttl_seconds."""
    storage_dir = get_storage_dir()
    now = time.time()
    removed = 0
    for path in storage_dir.iterdir():
        try:
            if path.is_file() and (now - path.stat().st_mtime) > ttl_seconds:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


def validate_dataset_id(dataset_id: str) -> str:
    """Validate that dataset_id is a canonical UUIDv4 string to prevent path traversal."""
    if not isinstance(dataset_id, str) or not UUID_PATTERN.match(dataset_id.strip()):
        raise DataValidationError("Invalid dataset identifier.")
    return dataset_id.strip()


def _is_allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _serialize_preview(df: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
    """Convert the first `limit` rows into JSON-safe Python dictionaries."""
    head = df.head(limit).copy()
    records: list[dict[str, Any]] = []
    for _, row in head.iterrows():
        record: dict[str, Any] = {}
        for col in head.columns:
            val = row[col]
            if pd.isna(val):
                record[str(col)] = None
            elif isinstance(val, (np.floating, float)):
                if np.isinf(val):
                    record[str(col)] = "Inf" if val > 0 else "-Inf"
                else:
                    record[str(col)] = round(float(val), 6)
            elif isinstance(val, (np.integer, int)):
                record[str(col)] = int(val)
            else:
                record[str(col)] = str(val)
        records.append(record)
    return records


def process_uploaded_csv(file_storage: FileStorage) -> DatasetMetadata:
    """Validate, parse, profile, and persist an uploaded CSV file."""
    cleanup_expired_datasets()

    if file_storage is None or not file_storage.filename:
        raise DataValidationError("No file was provided. Please select a CSV file.")

    safe_name = secure_filename(file_storage.filename)
    if not safe_name or not _is_allowed_filename(safe_name):
        raise DataValidationError("Unsupported file format. Please upload a valid .csv file.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise DataValidationError("The uploaded CSV file is empty.")

    max_bytes = get_max_upload_bytes()
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise DataValidationError(f"File size exceeds the {max_mb} MB limit.")

    # Decode with UTF-8 first, falling back to Latin-1 for common Excel CSV exports.
    text_stream = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text_stream = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text_stream is None:
        raise DataValidationError("Unable to decode CSV file. Please save it using UTF-8 encoding.")

    from io import StringIO

    try:
        df = pd.read_csv(StringIO(text_stream))
    except Exception as exc:
        raise DataValidationError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty or df.shape[0] == 0 or df.shape[1] == 0:
        raise DataValidationError("The uploaded CSV contains no data rows or columns.")

    if df.shape[0] < 5:
        raise DataValidationError(
            "Dataset must contain at least 5 rows for meaningful anomaly detection."
        )

    # Normalize column names to strings and strip outer whitespace.
    df.columns = [str(c).strip() for c in df.columns]

    numerical_cols: list[str] = []
    categorical_cols: list[str] = []
    missing_counts: dict[str, int] = {}
    infinite_counts: dict[str, int] = {}

    for col in df.columns:
        series = df[col]
        missing_counts[col] = int(series.isna().sum())
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numerical_cols.append(col)
            inf_count = int(np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).sum())
            infinite_counts[col] = inf_count
        else:
            categorical_cols.append(col)
            infinite_counts[col] = 0

    if not numerical_cols:
        raise DataValidationError(
            "No numerical columns were detected. Isolation Forest requires at least one numerical feature."
        )

    dataset_id = str(uuid.uuid4())
    storage_dir = get_storage_dir()
    df.to_pickle(storage_dir / f"{dataset_id}.pkl")

    metadata = DatasetMetadata(
        dataset_id=dataset_id,
        filename=safe_name,
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        numerical_columns=numerical_cols,
        categorical_columns=categorical_cols,
        missing_counts=missing_counts,
        infinite_counts=infinite_counts,
        preview=_serialize_preview(df, limit=5),
        created_at=time.time(),
    )

    with open(storage_dir / f"{dataset_id}.meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata.to_dict(), f)

    return metadata


def load_dataset(dataset_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a previously uploaded DataFrame and its metadata by validated dataset_id."""
    clean_id = validate_dataset_id(dataset_id)
    storage_dir = get_storage_dir()
    pkl_path = storage_dir / f"{clean_id}.pkl"
    meta_path = storage_dir / f"{clean_id}.meta.json"

    if not pkl_path.exists() or not meta_path.exists():
        raise DataValidationError(
            "Dataset session not found or has expired. Please re-upload your CSV file."
        )

    df = pd.read_pickle(pkl_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return df, meta


def prepare_features_for_model(
    df: pd.DataFrame, selected_features: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """
    Validate selected features and prepare a clean numeric feature matrix.

    - Converts infinite values (+/-inf) to NaN and logs the count.
    - Imputes missing values (NaN) with the column median so no records are silently dropped.
    """
    if not selected_features or not isinstance(selected_features, list):
        raise DataValidationError("Please select at least one numerical feature.")

    # Preserve order while deduplicating.
    unique_features = list(dict.fromkeys(str(f) for f in selected_features))

    missing_cols = [col for col in unique_features if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Selected features not found in dataset: {', '.join(missing_cols)}"
        )

    feature_df = df[unique_features].copy()
    preprocessing_notes: list[str] = []

    for col in unique_features:
        if not pd.api.types.is_numeric_dtype(feature_df[col]) or pd.api.types.is_bool_dtype(
            feature_df[col]
        ):
            raise DataValidationError(f"Feature '{col}' is not numerical.")

        numeric_series = pd.to_numeric(feature_df[col], errors="coerce").astype(float)
        inf_mask = np.isinf(numeric_series.to_numpy())
        inf_count = int(inf_mask.sum())
        if inf_count > 0:
            numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)
            preprocessing_notes.append(
                f"Replaced {inf_count} infinite value(s) in '{col}' with NaN prior to imputation."
            )

        nan_count = int(numeric_series.isna().sum())
        if nan_count == len(numeric_series):
            raise DataValidationError(
                f"Feature '{col}' contains only missing or infinite values and cannot be used."
            )

        if nan_count > 0:
            median_val = float(numeric_series.median())
            numeric_series = numeric_series.fillna(median_val)
            preprocessing_notes.append(
                f"Imputed {nan_count} missing value(s) in '{col}' using column median ({median_val:.4g}) to preserve all records."
            )

        feature_df[col] = numeric_series

    if not preprocessing_notes:
        preprocessing_notes.append(
            "All selected numerical features are complete with finite values; no imputation required."
        )

    return feature_df, preprocessing_notes


def save_latest_results(dataset_id: str, result_df: pd.DataFrame) -> Path:
    """Persist the latest processed results CSV for download."""
    clean_id = validate_dataset_id(dataset_id)
    storage_dir = get_storage_dir()
    out_path = storage_dir / f"{clean_id}.results.csv"
    result_df.to_csv(out_path, index=False)

    latest_marker = storage_dir / "latest_result_id.txt"
    latest_marker.write_text(clean_id, encoding="utf-8")
    return out_path


def get_latest_results_path(dataset_id: str | None = None) -> tuple[Path, str]:
    """Resolve the path to the requested or latest processed results CSV."""
    storage_dir = get_storage_dir()
    if dataset_id:
        clean_id = validate_dataset_id(dataset_id)
    else:
        marker = storage_dir / "latest_result_id.txt"
        if not marker.exists():
            raise DataValidationError("No anomaly detection results are available to download yet.")
        clean_id = validate_dataset_id(marker.read_text(encoding="utf-8").strip())

    result_path = storage_dir / f"{clean_id}.results.csv"
    meta_path = storage_dir / f"{clean_id}.meta.json"
    if not result_path.exists():
        raise DataValidationError("Requested results file was not found or has expired.")

    filename = "anomaly_detection_results.csv"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        orig_stem = Path(meta.get("filename", "dataset")).stem
        filename = f"{orig_stem}_anomaly_results.csv"

    return result_path, filename
