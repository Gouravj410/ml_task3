"""Isolation Forest anomaly detection model execution and parameter validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MIN_CONTAMINATION = 0.01
MAX_CONTAMINATION = 0.30
DEFAULT_CONTAMINATION = 0.05

MIN_ESTIMATORS = 50
MAX_ESTIMATORS = 500
DEFAULT_ESTIMATORS = 100

DEFAULT_RANDOM_STATE = 42


class ModelParameterError(ValueError):
    """Raised when Isolation Forest parameters are invalid."""


def validate_model_parameters(
    contamination: Any = DEFAULT_CONTAMINATION,
    n_estimators: Any = DEFAULT_ESTIMATORS,
    random_state: Any = DEFAULT_RANDOM_STATE,
) -> tuple[float, int, int]:
    """Validate and coerce Isolation Forest hyperparameters."""
    try:
        contam_val = float(contamination)
    except (TypeError, ValueError) as exc:
        raise ModelParameterError("Contamination must be a numeric value.") from exc

    if not np.isfinite(contam_val) or contam_val < MIN_CONTAMINATION or contam_val > MAX_CONTAMINATION:
        raise ModelParameterError(
            f"Contamination must be between {MIN_CONTAMINATION:.2f} and {MAX_CONTAMINATION:.2f}."
        )

    try:
        est_val = int(n_estimators)
    except (TypeError, ValueError) as exc:
        raise ModelParameterError("Number of estimators must be an integer.") from exc

    if est_val < MIN_ESTIMATORS or est_val > MAX_ESTIMATORS:
        raise ModelParameterError(
            f"Number of estimators must be between {MIN_ESTIMATORS} and {MAX_ESTIMATORS}."
        )

    try:
        rs_val = int(random_state)
    except (TypeError, ValueError) as exc:
        raise ModelParameterError("Random state must be an integer.") from exc

    if rs_val < 0:
        raise ModelParameterError("Random state must be a non-negative integer.")

    return round(contam_val, 4), est_val, rs_val


def run_isolation_forest(
    feature_df: pd.DataFrame,
    original_df: pd.DataFrame,
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = DEFAULT_ESTIMATORS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Fit Isolation Forest on `feature_df` and build structured results + export DataFrame.

    Returns:
        (payload_dict, export_df)
    """
    contam_val, est_val, rs_val = validate_model_parameters(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )

    if feature_df.empty:
        raise ModelParameterError("Feature matrix is empty; cannot fit Isolation Forest.")

    X = feature_df.to_numpy(dtype=float)

    model = IsolationForest(
        contamination=contam_val,
        n_estimators=est_val,
        random_state=rs_val,
        n_jobs=-1,
    )
    model.fit(X)

    raw_labels = model.predict(X)
    decision_scores = model.decision_function(X)
    # Higher anomaly_score indicates greater anomaly severity (not a calibrated probability).
    anomaly_scores = -decision_scores

    labels = [int(v) for v in raw_labels]
    decision_list = [round(float(s), 6) for s in decision_scores]
    anomaly_score_list = [round(float(s), 6) for s in anomaly_scores]
    statuses = ["Anomaly" if lbl == -1 else "Normal" for lbl in labels]

    total_count = len(labels)
    anomaly_count = sum(1 for lbl in labels if lbl == -1)
    normal_count = total_count - anomaly_count
    anomaly_percentage = round((anomaly_count / total_count) * 100.0, 2) if total_count > 0 else 0.0

    selected_features = list(feature_df.columns)

    records: list[dict[str, Any]] = []
    for idx in range(total_count):
        row_features = {
            col: round(float(feature_df.iloc[idx][col]), 6) for col in selected_features
        }
        records.append(
            {
                "row_index": int(original_df.index[idx]),
                "features": row_features,
                "prediction_label": labels[idx],
                "decision_score": decision_list[idx],
                "anomaly_score": anomaly_score_list[idx],
                "anomaly_status": statuses[idx],
            }
        )

    # Top anomalies sorted by descending anomaly_score (highest severity first).
    top_anomalies = sorted(
        [r for r in records if r["prediction_label"] == -1],
        key=lambda r: r["anomaly_score"],
        reverse=True,
    )[:10]

    export_df = original_df.copy()
    export_df["anomaly_label"] = labels
    export_df["decision_function_score"] = decision_list
    export_df["anomaly_score"] = anomaly_score_list
    export_df["anomaly_status"] = statuses

    payload = {
        "labels": labels,
        "decision_scores": decision_list,
        "anomaly_scores": anomaly_score_list,
        "statuses": statuses,
        "total_count": total_count,
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": anomaly_percentage,
        "selected_features": selected_features,
        "model_config": {
            "algorithm": "Isolation Forest",
            "contamination": contam_val,
            "n_estimators": est_val,
            "random_state": rs_val,
        },
        "top_anomalies": top_anomalies,
        "records": records,
    }
    return payload, export_df
