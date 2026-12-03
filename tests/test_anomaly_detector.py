"""Unit tests for Isolation Forest model execution and feature preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.anomaly_detector import (
    ModelParameterError,
    run_isolation_forest,
    validate_model_parameters,
)
from backend.data_processor import DataValidationError, prepare_features_for_model


def _make_sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    normal = rng.normal(loc=0.0, scale=1.0, size=(95, 3))
    outliers = rng.uniform(low=7.0, high=10.0, size=(5, 3))
    data = np.vstack([normal, outliers])
    return pd.DataFrame(data, columns=["f1", "f2", "f3"])


def test_validate_model_parameters_valid():
    contam, est, rs = validate_model_parameters(0.05, 100, 42)
    assert contam == 0.05
    assert est == 100
    assert rs == 42


@pytest.mark.parametrize("bad_contam", [0.0, 0.005, 0.31, -0.1, "abc", float("nan")])
def test_validate_model_parameters_invalid_contamination(bad_contam):
    with pytest.raises(ModelParameterError):
        validate_model_parameters(contamination=bad_contam)


@pytest.mark.parametrize("bad_est", [10, 49, 501, "invalid"])
def test_validate_model_parameters_invalid_estimators(bad_est):
    with pytest.raises(ModelParameterError):
        validate_model_parameters(n_estimators=bad_est)


def test_validate_model_parameters_invalid_random_state():
    with pytest.raises(ModelParameterError):
        validate_model_parameters(random_state=-1)


def test_run_isolation_forest_outputs_and_invariants():
    df = _make_sample_df()
    payload, export_df = run_isolation_forest(
        feature_df=df,
        original_df=df,
        contamination=0.05,
        n_estimators=100,
        random_state=42,
    )

    labels = payload["labels"]
    decision_scores = payload["decision_scores"]
    anomaly_scores = payload["anomaly_scores"]

    assert set(labels).issubset({-1, 1})
    assert all(np.isfinite(s) for s in decision_scores)
    assert all(np.isfinite(s) for s in anomaly_scores)
    assert np.allclose(anomaly_scores, [-s for s in decision_scores], atol=1e-5)

    expected_anomalies = sum(1 for lbl in labels if lbl == -1)
    expected_normals = sum(1 for lbl in labels if lbl == 1)
    assert payload["anomaly_count"] == expected_anomalies
    assert payload["normal_count"] == expected_normals
    assert payload["total_count"] == len(df)
    assert payload["anomaly_percentage"] == round((expected_anomalies / len(df)) * 100, 2)

    for col in ("anomaly_label", "decision_function_score", "anomaly_score", "anomaly_status"):
        assert col in export_df.columns


def test_different_contamination_produces_different_counts():
    df = _make_sample_df()
    low_payload, _ = run_isolation_forest(df, df, contamination=0.02, n_estimators=100, random_state=42)
    high_payload, _ = run_isolation_forest(df, df, contamination=0.20, n_estimators=100, random_state=42)
    assert high_payload["anomaly_count"] > low_payload["anomaly_count"]


def test_prepare_features_handles_missing_and_infinite_values():
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 5.0, np.inf],
            "b": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "cat": ["x", "y", "x", "y", "x", "y"],
        }
    )
    clean_df, notes = prepare_features_for_model(df, ["a", "b"])
    assert len(clean_df) == 6
    assert np.isfinite(clean_df.to_numpy()).all()
    assert any("infinite" in n.lower() for n in notes)
    assert any("imputed" in n.lower() for n in notes)

    with pytest.raises(DataValidationError):
        prepare_features_for_model(df, ["cat"])
